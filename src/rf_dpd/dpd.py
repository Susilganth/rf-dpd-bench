"""Memory Polynomial (MP) and Generalized Memory Polynomial (GMP) DPD via ILA."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .pa_model import GaNPAParams, apply_pa


@dataclass(frozen=True)
class DPDSpec:
    """Structure of a Volterra-subset predistorter."""

    name: str
    poly_order: int  # Maximum odd nonlinearity order K (1, 3, 5, 7)
    mem_depth: int  # Memory depth M (taps 0..M)
    cross_lag: int = 0  # GMP lagging/leading envelope shift L (0 => standard MP)
    ridge_lambda: float = 1e-6


@dataclass
class DPDModel:
    """Fitted Indirect-Learning-Architecture (ILA) predistorter."""

    spec: DPDSpec
    coeffs: np.ndarray  # Complex weight vector (n_coeffs,)
    linear_gain: complex  # Estimated scalar PA linear gain for normalization
    max_input_mag: float  # Safety peak clamp magnitude

    @property
    def n_coeffs(self) -> int:
        return int(self.coeffs.shape[0])


def _shifted(arr: np.ndarray, delay: int) -> np.ndarray:
    """Causal or slightly anti-causal zero-padded shift (delay > 0 delays sample)."""
    n = len(arr)
    out = np.zeros(n, dtype=arr.dtype)
    if delay == 0:
        return arr
    if delay > 0:
        if delay < n:
            out[delay:] = arr[: n - delay]
    else:
        lead = -delay
        if lead < n:
            out[: n - lead] = arr[lead:]
    return out


def build_basis_matrix(x: np.ndarray, spec: DPDSpec) -> np.ndarray:
    """Build regression matrix Phi for Memoryless, MP, or GMP DPD."""
    mag = np.abs(x)
    cols: list[np.ndarray] = []
    orders = list(range(1, spec.poly_order + 1, 2))

    # Aligned Memory Polynomial terms: x(n - m) * |x(n - m)|^(k - 1)
    for k in orders:
        p = k - 1
        for m in range(spec.mem_depth + 1):
            xm = _shifted(x, m)
            if p == 0:
                cols.append(xm)
            else:
                mm = _shifted(mag, m)
                cols.append(xm * (mm ** p))

    # GMP cross-terms (lagging & leading envelope): x(n - m) * |x(n - m - l)|^(k - 1)
    if spec.cross_lag > 0:
        for k in orders:
            if k == 1:
                continue  # Linear cross-terms duplicate aligned terms
            p = k - 1
            for m in range(spec.mem_depth + 1):
                xm = _shifted(x, m)
                for l in range(1, spec.cross_lag + 1):
                    # Lagging envelope
                    cols.append(xm * (_shifted(mag, m + l) ** p))
                    # Leading envelope
                    cols.append(xm * (_shifted(mag, m - l) ** p))

    return np.column_stack(cols)


def apply_dpd(x: np.ndarray, model: DPDModel, *, clamp_factor: float = 1.6) -> np.ndarray:
    """Apply fitted DPD predistorter with safety peak-clamp against extrapolation."""
    phi = build_basis_matrix(x, model.spec)
    u = phi @ model.coeffs
    limit = model.max_input_mag * clamp_factor
    if limit > 0.0:
        umag = np.abs(u)
        u = np.where(umag > limit, u * (limit / np.maximum(umag, 1e-18)), u)
    return u


def _solve_ridge(phi: np.ndarray, target: np.ndarray, ridge_lambda: float) -> np.ndarray:
    """Numerically stable ridge-regularized Least Squares solver."""
    # Scale regularization relative to average column energy for scale invariance
    gram = phi.conj().T @ phi
    diag_mean = float(np.mean(np.real(np.diag(gram))))
    reg = ridge_lambda * max(diag_mean, 1e-12)
    gram_reg = gram + reg * np.eye(gram.shape[0], dtype=np.complex128)
    rhs = phi.conj().T @ target
    return np.linalg.solve(gram_reg, rhs)


def fit_dpd_ila(
    x_train: np.ndarray,
    pa_params: GaNPAParams,
    spec: DPDSpec,
    *,
    n_iters: int = 2,
    edge_trim: int = 16,
) -> DPDModel:
    """Train a predistorter via Indirect Learning Architecture (ILA).

    Each iteration drives the PA with the current predistorted waveform ``u``,
    normalizes the captured PA output ``y`` by the linear complex gain ``g_lin``,
    and fits the post-distorter mapping ``y / g_lin -> u`` (copying weights to DPD).
    """
    u = x_train.copy()
    max_mag = float(np.max(np.abs(x_train)))
    g_lin = 1.0 + 0.0j
    coeffs = np.zeros(build_basis_matrix(x_train[:16], spec).shape[1], dtype=np.complex128)

    for _ in range(n_iters):
        y = apply_pa(u, pa_params)
        # Estimate scalar complex linear gain from PA input -> output
        denom = float(np.sum(np.abs(u[edge_trim:-edge_trim]) ** 2))
        g_lin = complex(np.sum(y[edge_trim:-edge_trim] * u[edge_trim:-edge_trim].conj()) / max(denom, 1e-18))
        y_norm = y / g_lin

        phi = build_basis_matrix(y_norm, spec)
        # Trim edges to exclude filter startup / shift padding transients
        sl = slice(edge_trim, len(x_train) - edge_trim)
        coeffs = _solve_ridge(phi[sl], u[sl], spec.ridge_lambda)
        model = DPDModel(spec=spec, coeffs=coeffs, linear_gain=g_lin, max_input_mag=max_mag)
        u = apply_dpd(x_train, model)

    return DPDModel(spec=spec, coeffs=coeffs, linear_gain=g_lin, max_input_mag=max_mag)


def quantize_dpd_coeffs(model: DPDModel, bits: int) -> DPDModel:
    """Simulate signed fixed-point VLSI DFE coefficient quantization (INTb I/Q)."""
    if bits < 2:
        raise ValueError(f"bits must be >= 2 for signed fixed-point, got {bits}")
    c = model.coeffs
    peak = float(np.max(np.maximum(np.abs(np.real(c)), np.abs(np.imag(c)))))
    if peak <= 0.0:
        return model
    q_max = float((1 << (bits - 1)) - 1)
    scale = q_max / peak
    re_q = np.clip(np.round(np.real(c) * scale), -q_max, q_max) / scale
    im_q = np.clip(np.round(np.imag(c) * scale), -q_max, q_max) / scale
    return DPDModel(
        spec=model.spec,
        coeffs=re_q + 1j * im_q,
        linear_gain=model.linear_gain,
        max_input_mag=model.max_input_mag,
    )
