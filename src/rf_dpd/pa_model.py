"""Physical wideband GaN Power Amplifier model with AM/AM, AM/PM, dispersion & thermal drift."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class GaNPAParams:
    """Device-under-test (DUT) parameters modeling a wideband GaN HEMT PA.

    Combines:
      1. Linear input/output matching-network dispersion (h_pre, h_post)
      2. Smooth Rapp AM/AM compression + rational GaN AM/PM phase rotation
      3. Nonlinear envelope memory (bias-line impedance / lagging envelope coupling)
    """

    gain: float = 1.0
    v_sat: float = 1.0
    rapp_p: float = 2.5  # Typical GaN HEMT knee sharpness
    ampm_alpha: float = 0.40  # AM/PM coefficient (rad)
    ampm_beta: float = 0.30
    h_pre: tuple[complex, ...] = (1.0 + 0.0j, 0.12 + 0.05j, -0.04 + 0.02j)
    h_post: tuple[complex, ...] = (1.0 + 0.0j, -0.08 + 0.03j, 0.025 - 0.01j)
    env_mem_lag: complex = -0.09 + 0.04j  # Dynamic bias-line lagging envelope distortion
    env_mem_lead: complex = 0.04 - 0.02j  # Slight group-delay leading cross-term


def nominal_gan_pa() -> GaNPAParams:
    return GaNPAParams()


def drifted_gan_pa(temp_delta_c: float = 40.0) -> GaNPAParams:
    """Simulate thermal/bias drift (e.g., PA warming by +40°C) for OOD robustness testing."""
    scale = temp_delta_c / 40.0
    return GaNPAParams(
        gain=1.0 - 0.035 * scale,
        v_sat=1.0 - 0.03 * scale,
        rapp_p=2.5,
        ampm_alpha=0.40 + 0.14 * scale,
        ampm_beta=0.30,
        h_pre=(1.0 + 0.0j, (0.12 + 0.05j) * (1.0 + 0.30 * scale), -0.04 + 0.02j),
        h_post=(1.0 + 0.0j, (-0.08 + 0.03j) * (1.0 + 0.30 * scale), 0.025 - 0.01j),
        env_mem_lag=(-0.09 + 0.04j) * (1.0 + 0.35 * scale),
        env_mem_lead=(0.04 - 0.02j) * (1.0 + 0.35 * scale),
    )


def apply_pa(x: np.ndarray, params: GaNPAParams) -> np.ndarray:
    """Pass complex baseband signal through the wideband GaN PA behavioral model."""
    h_pre = np.asarray(params.h_pre, dtype=np.complex128)
    h_post = np.asarray(params.h_post, dtype=np.complex128)

    # 1. Input matching-network dispersion
    u = lfilter(h_pre, [1.0], x)

    # 2. Memoryless GaN nonlinearity (Rapp AM/AM + AM/PM)
    mag = np.abs(u)
    p2 = 2.0 * params.rapp_p
    am_gain = params.gain / ((1.0 + (mag / params.v_sat) ** p2) ** (1.0 / p2))
    pm_phase = params.ampm_alpha * (mag ** 2) / (1.0 + params.ampm_beta * (mag ** 2))
    v = u * am_gain * np.exp(1j * pm_phase)

    # 3. Dynamic nonlinear cross-term memory (bias-line / gate-drain envelope coupling)
    if params.env_mem_lag != 0.0 or params.env_mem_lead != 0.0:
        env2 = mag ** 2
        env_lag = np.zeros_like(env2)
        env_lag[1:] = env2[:-1]
        env_lead = np.zeros_like(env2)
        env_lead[:-1] = env2[1:]
        v = v + params.gain * u * (params.env_mem_lag * env_lag + params.env_mem_lead * env_lead)

    # 4. Output matching-network dispersion
    y = lfilter(h_post, [1.0], v)
    return y
