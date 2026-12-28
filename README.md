# rf-dpd-bench

**5G NR wideband OFDM GaN Power Amplifier linearization benchmark: Memoryless, Memory Polynomial (MP), and Generalized Memory Polynomial (GMP) Digital Predistortion (DPD) via Indirect Learning Architecture (ILA).**

Models the core **RF transceiver Digital Front-End (DFE)** pipeline built into modern silicon such as **Analog Devices RadioVerse (ADRV9029 / ADRV9040)**, **AMD/Xilinx Zynq UltraScale+ RFSoC DFE**, and **Qualcomm QRU100 5G RAN**: linearizing a dispersive GaN PA to meet **3GPP TS 38.104** ACLR (`≤ -45 dBc`) and EVM (`≤ 8.0%` 64-QAM / `≤ 3.5%` 256-QAM) limits, quantifying **CFR + DPD efficiency**, **+40°C thermal-drift re-adaptation**, and **VLSI fixed-point coefficient precision (`INT8–INT16`)**.

---

## Transceiver DFE & ILA Architecture

```mermaid
flowchart LR
    TX["5G NR 100 MHz OFDM<br/>64-QAM, WOLA + DUC (5x OSR)"] --> CFR["Optional CFR<br/>(PAPR 9.61 → 8.45 dB)"]
    CFR --> DPD["DPD Predistorter<br/>MP / GMP (INTb DFE)"]
    DPD --> PA["Wideband GaN PA<br/>AM/AM + AM/PM + Memory"]
    PA --> OUT["RF Output<br/>ACLR / EVM / NMSE"]
    PA -.->|"Observation Rx (y / g_lin)"| ILA["ILA Ridge-LS Trainer<br/>Copy weights → DPD"]
    ILA -.->|"Adaptive refresh"| DPD
```

---

## Key Measured Results (Seed 42, Strictly Held-Out Validation)

Scenario: **100 MHz** 5G NR-like 64-QAM OFDM (`N_fft = 1024`, 180 active subcarriers, raised-cosine DUC filter + WOLA tapering), **500 MHz** capture rate (`5× OSR`), raw PAPR **`9.61 dB`**, **Blackman-Harris** Welch PSD (`-92 dB` window floor), disjoint train (40 symbols) / validation (24 symbols).

### 1. DPD Architecture Comparison (`IBO = 11.0 dB`)

| Architecture | Complex Coeffs (MAC/samp) | Worst Adj. ACLR (dBc) | Alt. ACLR (dBc) | RMS EVM (%) | NMSE (dB) | 3GPP `-45 dBc` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No DPD (raw PA)** | `0` | `-33.00` | `-66.88` | `5.11%` | `-24.56` | FAIL |
| **Memoryless (`K=5`)** | `3` | `-46.60` | `-66.51` | `3.17%` | `-29.87` | PASS (thin margin) |
| **MP (`K=5, M=2`)** | `9` | `-54.59` | `-65.75` | `0.57%` | `-46.69` | PASS |
| **GMP (`K=5, M=2, L=1`)** | `21` | `-55.91` | `-66.80` | `0.48%` | `-49.87` | PASS |
| **GMP (`K=7, M=3, L=1`)** | `40` | **`-59.60`** | **`-68.83`** | **`0.45%`** | **`-53.52`** | **PASS (+14.6 dB margin)** |

> **Result:** `GMP (K=7, M=3, L=1)` delivers **`+26.60 dB` ACLR improvement**, **`+28.96 dB` NMSE improvement**, and **`11.4×` lower EVM** (`5.11% → 0.45%`) over the uncompensated GaN PA, beating Memoryless by **`+13.00 dB`** ACLR and standard MP by **`+5.01 dB`** ACLR.

![5G NR 100 MHz OFDM PSD and ACLR Spectral Regrowth](docs/psd_aclr_spectrum.svg)

![DPD Architecture Comparison ACLR and EVM](docs/dpd_comparison_metrics.svg)

### 2. CFR + DPD Efficiency Gain (`IBO = 9.0 dB`, +2 dB Harder Drive)

Without CFR, driving the GaN PA at `IBO = 9.0 dB` pushes peaks (`PAPR = 9.61 dB`) above saturation (`v_sat`), capping standalone `GMP (7,3,1)` at **`-35.49 dBc`** (fails 3GPP `-45 dBc`). Adding **Crest Factor Reduction (`7.5 dB` clip)** trims PAPR from **`9.61 → 8.45 dB`** and restores full 3GPP compliance:

| Pipeline (`IBO = 9.0 dB`) | PAPR (dB) | Worst Adj. ACLR (dBc) | RMS EVM (%) | NMSE (dB) |
| --- | :---: | :---: | :---: | :---: |
| **GMP7 only (no CFR)** | `9.61` | `-35.49` | `—` | `—` |
| **CFR (`7.5 dB`) + GMP7** | **`8.45`** | **`-45.09`** | **`1.23%`** | **`-36.73`** |

![Worst-Case ACLR vs PA Input Backoff](docs/ibo_backoff_sweep.svg)

### 3. Thermal Drift (`+40°C` PA Warming) — Why Adaptive ILA Matters

| State (`IBO = 11.0 dB`) | Worst Adj. ACLR (dBc) | RMS EVM (%) | NMSE (dB) | 3GPP `-45 dBc` |
| --- | :---: | :---: | :---: | :---: |
| **No DPD (warm PA)** | `-29.75` | `6.94%` | `-21.75` | FAIL |
| **Static GMP7 (frozen coeffs)** | `-39.28` | `2.18%` | `-31.65` | FAIL (**+20.3 dB drift**) |
| **Adapted GMP7 (ILA refresh)** | **`-49.85`** | **`0.60%`** | **`-43.69`** | **PASS (+10.6 dB recovery)** |

### 4. VLSI DFE Fixed-Point Coefficient Precision (`GMP7`, 40 Complex Coeffs)

| Precision (Signed I/Q) | Worst Adj. ACLR (dBc) | RMS EVM (%) | Delta vs. FP64 |
| :---: | :---: | :---: | :---: |
| `INT8` | `-49.13` | `1.53%` | `+10.47 dB` |
| `INT10` | `-57.83` | `0.56%` | `+1.77 dB` |
| **`INT12`** | **`-59.56`** | **`0.46%`** | **`+0.04 dB` (silicon sweet spot)** |
| `INT14` | `-59.59` | `0.45%` | `+0.01 dB` |
| `INT16` | `-59.59` | `0.45%` | `+0.01 dB` |
| `FP64` | `-59.60` | `0.45%` | `0.00 dB` |

![VLSI DFE Fixed-Point Coefficient Precision vs ACLR](docs/fixed_point_vlsi_dpd.svg)

> **Silicon takeaway:** `INT12` signed I/Q DPD coefficient registers match double-precision `FP64` within **`0.04 dB` ACLR** and **`0.01%` EVM** — avoiding the area/power overhead of wider 16-bit multiplier arrays inside transceiver DFE silicon.

---

## Reproducibility

```powershell
# Clone and install (requires NumPy + SciPy)
git clone https://github.com/Susilganth/rf-dpd-bench.git
cd rf-dpd-bench
python -m pip install -e .

# Run unit tests (OFDM EVM/ACLR, CFR PAPR, MP/GMP out-of-sample ordering, drift, fixed-point)
python -m unittest discover -s tests -v

# Regenerate docs/results.json and all 4 SVG figures
python -m rf_dpd.run_benchmark --docs-dir docs
```

---

## References

1. D. R. Morgan, Z. Ma, J. Kim, M. G. Zierdt, and J. Pastalan, *"A Generalized Memory Polynomial Model for Digital Predistortion of RF Power Amplifiers,"* IEEE Trans. Signal Process., vol. 54, no. 10, pp. 3852–3860, Oct. 2006.
2. 3GPP TS 38.104, *NR Base Station (BS) radio transmission and reception* (ACLR ≤ -45 dBc; 64-QAM EVM ≤ 8.0%, 256-QAM EVM ≤ 3.5%).
3. Analog Devices RadioVerse (ADRV9029 / ADRV9040) & AMD Zynq UltraScale+ RFSoC DFE engineering notes on integrated CFR/DPD linearization.

## License

MIT License — see [LICENSE](LICENSE).
