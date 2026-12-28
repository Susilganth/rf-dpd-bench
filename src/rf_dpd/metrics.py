"""RF transceiver linearity metrics: ACLR (dBc), EVM (%), NMSE (dB), and PAPR (dB)."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .waveform import OFDMWaveform, demodulate_ofdm


def compute_psd(samples: np.ndarray, fs_hz: float, nperseg: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Return centered frequency axis (Hz) and linear Welch PSD (power/Hz).

    Uses a Blackman-Harris window (-92 dB sidelobe floor) to prevent window
    leakage from masking true adjacent-channel regrowth.
    """
    nper = min(nperseg, len(samples))
    freqs, psd = welch(
        samples,
        fs=fs_hz,
        window="blackmanharris",
        nperseg=nper,
        noverlap=nper // 2,
        return_onesided=False,
        scaling="density",
    )
    return np.fft.fftshift(freqs), np.fft.fftshift(psd)


def compute_aclr_db(samples: np.ndarray, fs_hz: float, channel_bw_hz: float, nperseg: int = 4096) -> dict[str, float]:
    """Compute Adjacent Channel Leakage Ratio (ACLR) in dBc (negative = better).

    Measures lower/upper adjacent (±1×B_ch) and alternate (±2×B_ch) channel power
    integrated over ``channel_bw_hz`` relative to main-channel power.
    3GPP TS 38.104 BS limit: <= -45 dBc.
    """
    freqs, psd = compute_psd(samples, fs_hz, nperseg=nperseg)
    df = float(freqs[1] - freqs[0])
    half = channel_bw_hz * 0.5

    def band_power(center_hz: float) -> float:
        mask = (freqs >= center_hz - half) & (freqs <= center_hz + half)
        return float(np.sum(psd[mask]) * df)

    p_main = max(band_power(0.0), 1e-24)
    p_adj_l = max(band_power(-channel_bw_hz), 1e-24)
    p_adj_u = max(band_power(+channel_bw_hz), 1e-24)
    p_alt_l = max(band_power(-2.0 * channel_bw_hz), 1e-24)
    p_alt_u = max(band_power(+2.0 * channel_bw_hz), 1e-24)

    aclr_l = 10.0 * np.log10(p_adj_l / p_main)
    aclr_u = 10.0 * np.log10(p_adj_u / p_main)
    alt_l = 10.0 * np.log10(p_alt_l / p_main)
    alt_u = 10.0 * np.log10(p_alt_u / p_main)
    return {
        "adj_lower_dbc": round(float(aclr_l), 2),
        "adj_upper_dbc": round(float(aclr_u), 2),
        "adj_worst_dbc": round(float(max(aclr_l, aclr_u)), 2),
        "alt_worst_dbc": round(float(max(alt_l, alt_u)), 2),
    }


def compute_evm_pct(rx_samples: np.ndarray, wf: OFDMWaveform) -> float:
    """Compute RMS Error Vector Magnitude (%) on equalized OFDM QAM subcarriers."""
    rx_eq = demodulate_ofdm(rx_samples, wf)
    err = rx_eq - wf.tx_symbols
    evm = np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(wf.tx_symbols) ** 2))
    return float(100.0 * evm)


def compute_nmse_db(ref: np.ndarray, test: np.ndarray, edge_trim: int = 32) -> float:
    """Complex time-domain NMSE (dB) after scalar complex gain alignment."""
    sl = slice(edge_trim, len(ref) - edge_trim)
    r = ref[sl]
    t = test[sl]
    g = complex(np.sum(r * t.conj()) / max(float(np.sum(np.abs(t) ** 2)), 1e-24))
    err = r - g * t
    return float(10.0 * np.log10(np.sum(np.abs(err) ** 2) / max(float(np.sum(np.abs(r) ** 2)), 1e-24)))


def compute_papr_db(samples: np.ndarray) -> float:
    """Peak-to-Average Power Ratio (dB)."""
    p = np.abs(samples) ** 2
    return float(10.0 * np.log10(np.max(p) / max(float(np.mean(p)), 1e-24)))
