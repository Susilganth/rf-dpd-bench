"""5G NR-like oversampled 64-QAM OFDM waveform generator and demodulator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OFDMConfig:
    """Oversampled 5G NR-style OFDM parameters (5x OSR resolves 5th-order regrowth)."""

    n_fft: int = 1024
    n_active: int = 180  # ~88% occupied BW inside 100 MHz channel (clean DUC guardband)
    n_cp: int = 72
    n_wola: int = 24  # Raised-cosine WOLA taper length (keeps inner n_fft window untouched)
    qam_order: int = 64
    fs_hz: float = 500.0e6  # 5x oversampling of 100 MHz 5G NR channel
    channel_bw_hz: float = 100.0e6
    apply_duc_filter: bool = True  # Raised-cosine TX channel filter (achieves < -100 dBc clean ACLR)

    @property
    def signal_bw_hz(self) -> float:
        return self.channel_bw_hz

    @property
    def occupied_bw_hz(self) -> float:
        return self.fs_hz * (self.n_active / self.n_fft)

    @property
    def osr(self) -> float:
        return self.fs_hz / self.channel_bw_hz


@dataclass
class OFDMWaveform:
    """Generated baseband waveform plus ground-truth subcarrier symbols."""

    samples: np.ndarray  # Complex baseband, RMS normalized to 1.0
    tx_symbols: np.ndarray  # (n_sym, n_active) unit-power QAM symbols
    active_bins: np.ndarray  # FFT bin indices in [0, n_fft)
    cfg: OFDMConfig


def _qam_constellation(order: int) -> np.ndarray:
    side = int(round(np.sqrt(order)))
    if side * side != order:
        raise ValueError(f"Unsupported square QAM order: {order}")
    levels = np.arange(-(side - 1), side, 2, dtype=np.float64)
    grid = np.array([re + 1j * im for re in levels for im in levels], dtype=np.complex128)
    grid /= np.sqrt(np.mean(np.abs(grid) ** 2))
    return grid


def _active_bin_indices(n_fft: int, n_active: int) -> np.ndarray:
    half = n_active // 2
    neg = np.arange(n_fft - half, n_fft)
    pos = np.arange(1, half + 1)
    return np.concatenate([neg, pos])


def generate_ofdm(cfg: OFDMConfig, n_symbols: int, rng: np.random.Generator) -> OFDMWaveform:
    """Generate unit-RMS complex baseband OFDM waveform with CP + WOLA windowing.

    Windowed Overlap-and-Add (WOLA) eliminates abrupt symbol-boundary clicks so
    the clean input spectrum achieves < -65 dBc ACLR while keeping the useful
    ``n_fft`` demodulation window mathematically exact (0% ideal EVM).
    """
    const = _qam_constellation(cfg.qam_order)
    bins = _active_bin_indices(cfg.n_fft, cfg.n_active)
    idx = rng.integers(0, len(const), size=(n_symbols, cfg.n_active))
    tx_sym = const[idx]

    sym_len = cfg.n_fft + cfg.n_cp
    nw = cfg.n_wola
    # Raised-cosine ramp for smooth overlap-add transitions
    if nw > 0:
        t = (np.arange(nw, dtype=np.float64) + 0.5) / nw
        win_up = 0.5 * (1.0 - np.cos(np.pi * t))
        win_down = 1.0 - win_up
    else:
        win_up = np.array([], dtype=np.float64)
        win_down = np.array([], dtype=np.float64)

    out = np.zeros(n_symbols * sym_len + nw, dtype=np.complex128)
    for s in range(n_symbols):
        freq = np.zeros(cfg.n_fft, dtype=np.complex128)
        freq[bins] = tx_sym[s]
        time_sym = np.fft.ifft(freq) * np.sqrt(cfg.n_fft)
        # Build [CP (n_cp) | useful FFT (n_fft) | post-extension (nw)]
        ext = np.concatenate([time_sym[-cfg.n_cp :], time_sym, time_sym[:nw]])
        if nw > 0:
            # Apply taper at start of CP and in post-extension only — FFT window stays untouched
            ext[:nw] *= win_up
            ext[-nw:] *= win_down
        start = s * sym_len
        out[start : start + sym_len + nw] += ext

    out = out[: n_symbols * sym_len]
    if cfg.apply_duc_filter:
        out = apply_rc_channel_filter(out, cfg.fs_hz, cfg.channel_bw_hz)
    rms = float(np.sqrt(np.mean(np.abs(out) ** 2)))
    out = out / max(rms, 1e-18)
    return OFDMWaveform(samples=out, tx_symbols=tx_sym, active_bins=bins, cfg=cfg)


def apply_rc_channel_filter(samples: np.ndarray, fs_hz: float, channel_bw_hz: float) -> np.ndarray:
    """Raised-cosine TX DUC channel filter suppressing out-of-band symbol-edge leakage."""
    n = len(samples)
    f = np.abs(np.fft.fftfreq(n, d=1.0 / fs_hz))
    f_pass = 0.44 * channel_bw_hz
    f_stop = 0.495 * channel_bw_hz
    h = np.zeros(n, dtype=np.float64)
    h[f <= f_pass] = 1.0
    trans = (f > f_pass) & (f < f_stop)
    h[trans] = 0.5 * (1.0 + np.cos(np.pi * (f[trans] - f_pass) / (f_stop - f_pass)))
    return np.fft.ifft(np.fft.fft(samples) * h)


def demodulate_ofdm(rx_samples: np.ndarray, wf: OFDMWaveform) -> np.ndarray:
    """Extract and single-tap LS-equalize received QAM symbols."""
    cfg = wf.cfg
    n_sym = wf.tx_symbols.shape[0]
    sym_len = cfg.n_fft + cfg.n_cp
    rx_sym = np.zeros_like(wf.tx_symbols)
    for s in range(n_sym):
        seg = rx_samples[s * sym_len + cfg.n_cp : (s + 1) * sym_len]
        freq = np.fft.fft(seg) / np.sqrt(cfg.n_fft)
        rx_sym[s] = freq[wf.active_bins]

    # Single complex scalar LS gain+phase equalization (removes linear PA gain/phase only)
    denom = float(np.sum(np.abs(rx_sym) ** 2))
    g_eq = complex(np.sum(wf.tx_symbols * rx_sym.conj()) / max(denom, 1e-18))
    return rx_sym * g_eq


def soft_clip_cfr(samples: np.ndarray, clip_ratio_db: float, cfg: OFDMConfig) -> np.ndarray:
    """Simple polar hard-limiter + brick-wall in-band filter Crest Factor Reduction (CFR)."""
    rms = float(np.sqrt(np.mean(np.abs(samples) ** 2)))
    thresh = rms * (10.0 ** (clip_ratio_db / 20.0))
    mag = np.abs(samples)
    clipped = np.where(mag > thresh, samples * (thresh / np.maximum(mag, 1e-18)), samples)
    # Remove out-of-band clipping splatter via FFT windowing (keeps in-band active tones)
    spec = np.fft.fft(clipped)
    freqs = np.fft.fftfreq(len(clipped), d=1.0 / cfg.fs_hz)
    mask = np.abs(freqs) <= (cfg.signal_bw_hz * 0.52)
    filtered = np.fft.ifft(spec * mask)
    new_rms = float(np.sqrt(np.mean(np.abs(filtered) ** 2)))
    return filtered * (rms / max(new_rms, 1e-18))


def scale_to_ibo(samples: np.ndarray, ibo_db: float, v_sat: float = 1.0) -> np.ndarray:
    """Scale a unit-RMS waveform so its RMS sits ``ibo_db`` below ``v_sat``."""
    rms = float(np.sqrt(np.mean(np.abs(samples) ** 2)))
    target_rms = v_sat * (10.0 ** (-ibo_db / 20.0))
    return samples * (target_rms / max(rms, 1e-18))
