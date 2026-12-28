"""End-to-end 5G NR GaN PA Digital Predistortion (DPD) benchmark runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dpd import DPDSpec, apply_dpd, fit_dpd_ila, quantize_dpd_coeffs
from .metrics import compute_aclr_db, compute_evm_pct, compute_nmse_db, compute_papr_db, compute_psd
from .pa_model import apply_pa, drifted_gan_pa, nominal_gan_pa
from .plotting import PALETTE, write_dual_bar_chart, write_line_chart
from .waveform import OFDMConfig, generate_ofdm, scale_to_ibo, soft_clip_cfr


SPECS = [
    DPDSpec(name="Memoryless (K=5)", poly_order=5, mem_depth=0, cross_lag=0, ridge_lambda=1e-7),
    DPDSpec(name="MP (K=5, M=2)", poly_order=5, mem_depth=2, cross_lag=0, ridge_lambda=1e-7),
    DPDSpec(name="GMP (K=5, M=2, L=1)", poly_order=5, mem_depth=2, cross_lag=1, ridge_lambda=1e-7),
    DPDSpec(name="GMP (K=7, M=3, L=1)", poly_order=7, mem_depth=3, cross_lag=1, ridge_lambda=1e-7),
]


def _eval_chain(x_val: np.ndarray, wf_val, y_pa: np.ndarray, cfg: OFDMConfig) -> dict:
    aclr = compute_aclr_db(y_pa, cfg.fs_hz, cfg.signal_bw_hz)
    evm = compute_evm_pct(y_pa, wf_val)
    nmse = compute_nmse_db(x_val, y_pa)
    return {
        **aclr,
        "evm_pct": round(evm, 2),
        "nmse_db": round(nmse, 2),
    }


def run_all(docs_dir: Path, *, seed: int = 42, nominal_ibo_db: float = 11.0) -> dict:
    rng = np.random.default_rng(seed)
    cfg = OFDMConfig()
    pa_nom = nominal_gan_pa()
    pa_drift = drifted_gan_pa(temp_delta_c=40.0)

    # Strictly disjoint train / held-out validation OFDM waveforms
    wf_train = generate_ofdm(cfg, n_symbols=40, rng=rng)
    wf_val = generate_ofdm(cfg, n_symbols=24, rng=rng)

    papr_raw = compute_papr_db(wf_val.samples)
    x_train = scale_to_ibo(wf_train.samples, nominal_ibo_db, pa_nom.v_sat)
    x_val = scale_to_ibo(wf_val.samples, nominal_ibo_db, pa_nom.v_sat)

    # 1. Main comparison at nominal IBO (strictly out-of-sample)
    main_results: dict[str, dict] = {}
    psd_traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    y_no_dpd = apply_pa(x_val, pa_nom)
    main_results["No DPD"] = {"n_coeffs": 0, **_eval_chain(x_val, wf_val, y_no_dpd, cfg)}

    f_axis, p_in = compute_psd(x_val, cfg.fs_hz, nperseg=4096)
    p_ref = float(np.max(p_in))
    psd_traces["Input OFDM"] = (f_axis / 1e6, 10.0 * np.log10(np.maximum(p_in / p_ref, 1e-10)))
    _, p_nd = compute_psd(y_no_dpd, cfg.fs_hz, nperseg=4096)
    psd_traces["No DPD"] = (f_axis / 1e6, 10.0 * np.log10(np.maximum(p_nd / p_ref, 1e-10)))

    fitted_models = {}
    for spec in SPECS:
        model = fit_dpd_ila(x_train, pa_nom, spec, n_iters=2)
        fitted_models[spec.name] = model
        u_val = apply_dpd(x_val, model)
        y_val = apply_pa(u_val, pa_nom)
        main_results[spec.name] = {
            "n_coeffs": model.n_coeffs,
            **_eval_chain(x_val, wf_val, y_val, cfg),
        }
        _, p_y = compute_psd(y_val, cfg.fs_hz, nperseg=4096)
        psd_traces[spec.name] = (f_axis / 1e6, 10.0 * np.log10(np.maximum(p_y / p_ref, 1e-10)))

    # 2. CFR (Crest Factor Reduction @ 7.5 dB clip) + GMP7 driven 2 dB harder (IBO = 9.0 dB)
    cfr_ibo = max(nominal_ibo_db - 2.0, 5.0)
    cfr_train = scale_to_ibo(soft_clip_cfr(wf_train.samples, 7.5, cfg), cfr_ibo, pa_nom.v_sat)
    cfr_val_base = soft_clip_cfr(wf_val.samples, 7.5, cfg)
    papr_cfr = compute_papr_db(cfr_val_base)
    cfr_val = scale_to_ibo(cfr_val_base, cfr_ibo, pa_nom.v_sat)
    x_val_cfr_ref = scale_to_ibo(wf_val.samples, cfr_ibo, pa_nom.v_sat)
    gmp7_cfr = fit_dpd_ila(cfr_train, pa_nom, SPECS[-1], n_iters=2)
    y_cfr_dpd = apply_pa(apply_dpd(cfr_val, gmp7_cfr), pa_nom)
    cfr_result = {
        "clip_db": 7.5,
        "ibo_db": cfr_ibo,
        "papr_before_db": round(papr_raw, 2),
        "papr_after_db": round(papr_cfr, 2),
        **_eval_chain(x_val_cfr_ref, wf_val, y_cfr_dpd, cfg),
    }

    # 3. Thermal drift OOD test (+40°C PA warming: static DPD vs re-adapted DPD)
    gmp7_static = fitted_models[SPECS[-1].name]
    y_drift_static = apply_pa(apply_dpd(x_val, gmp7_static), pa_drift)
    gmp7_adapted = fit_dpd_ila(x_train, pa_drift, SPECS[-1], n_iters=2)
    y_drift_adapted = apply_pa(apply_dpd(x_val, gmp7_adapted), pa_drift)
    drift_result = {
        "no_dpd_warm": _eval_chain(x_val, wf_val, apply_pa(x_val, pa_drift), cfg),
        "static_gmp7_warm": _eval_chain(x_val, wf_val, y_drift_static, cfg),
        "adapted_gmp7_warm": _eval_chain(x_val, wf_val, y_drift_adapted, cfg),
    }

    # 4. Input Backoff (IBO) sweep: 5..11 dB
    ibo_grid = [5, 6, 7, 8, 9, 10, 11]
    ibo_sweep: dict[str, list[float]] = {
        "ibo_db": ibo_grid,
        "No DPD": [],
        "Memoryless (K=5)": [],
        "MP (K=5, M=2)": [],
        "GMP (K=7, M=3, L=1)": [],
    }
    for ibo in ibo_grid:
        xt = scale_to_ibo(wf_train.samples, ibo, pa_nom.v_sat)
        xv = scale_to_ibo(wf_val.samples, ibo, pa_nom.v_sat)
        yn = apply_pa(xv, pa_nom)
        ibo_sweep["No DPD"].append(compute_aclr_db(yn, cfg.fs_hz, cfg.signal_bw_hz)["adj_worst_dbc"])
        for spec in (SPECS[0], SPECS[1], SPECS[3]):
            m = fit_dpd_ila(xt, pa_nom, spec, n_iters=2)
            yv = apply_pa(apply_dpd(xv, m), pa_nom)
            ibo_sweep[spec.name].append(compute_aclr_db(yv, cfg.fs_hz, cfg.signal_bw_hz)["adj_worst_dbc"])

    # 5. VLSI Fixed-Point Coefficient Quantization (INT8..INT16 vs FP64)
    bit_grid = [8, 10, 12, 14, 16]
    fx_aclr, fx_evm = [], []
    base_model = fitted_models[SPECS[-1].name]
    for bits in bit_grid:
        qm = quantize_dpd_coeffs(base_model, bits)
        yv = apply_pa(apply_dpd(x_val, qm), pa_nom)
        fx_aclr.append(compute_aclr_db(yv, cfg.fs_hz, cfg.signal_bw_hz)["adj_worst_dbc"])
        fx_evm.append(round(compute_evm_pct(yv, wf_val), 2))

    fp64_aclr = main_results[SPECS[-1].name]["adj_worst_dbc"]
    fp64_evm = main_results[SPECS[-1].name]["evm_pct"]
    fixed_point = {
        "bits": bit_grid,
        "aclr_worst_dbc": fx_aclr,
        "evm_pct": fx_evm,
        "fp64_aclr_dbc": fp64_aclr,
        "fp64_evm_pct": fp64_evm,
    }

    results = {
        "config": {
            "n_fft": cfg.n_fft,
            "n_active_subcarriers": cfg.n_active,
            "signal_bw_mhz": cfg.signal_bw_hz / 1e6,
            "fs_mhz": cfg.fs_hz / 1e6,
            "osr": cfg.osr,
            "modulation": f"{cfg.qam_order}-QAM",
            "nominal_ibo_db": nominal_ibo_db,
            "papr_raw_db": round(papr_raw, 2),
            "seed": seed,
        },
        "main_comparison": main_results,
        "cfr_plus_gmp7": cfr_result,
        "thermal_drift_40c": drift_result,
        "ibo_sweep_aclr_dbc": ibo_sweep,
        "fixed_point_vlsi_gmp7": fixed_point,
    }

    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # SVG 1: PSD / ACLR spectral regrowth
    mask = (f_axis / 1e6 >= -240.0) & (f_axis / 1e6 <= 240.0)
    f_sub = (f_axis[mask] / 1e6).tolist()
    write_line_chart(
        docs_dir / "psd_aclr_spectrum.svg",
        title="5G NR 100 MHz OFDM Power Spectral Density: GaN PA Linearization",
        subtitle=f"Wideband GaN PA @ IBO = {nominal_ibo_db:.0f} dB | Held-out 64-QAM validation | 5× OSR",
        x_label="Frequency Offset (MHz)",
        y_label="Normalized PSD (dB/Hz)",
        x_vals=f_sub,
        x_ticks=[(-200, "-200"), (-100, "-100 (Adj)"), (0, "0 (Main)"), (100, "+100 (Adj)"), (200, "+200")],
        series=[
            {"label": "Input OFDM (ideal)", "color": PALETTE["ideal"], "y": psd_traces["Input OFDM"][1][mask].tolist(), "markers": False, "dash": "5 4", "width": 1.8},
            {"label": "No DPD (raw PA)", "color": PALETTE["no_dpd"], "y": psd_traces["No DPD"][1][mask].tolist(), "markers": False, "width": 2.0},
            {"label": "Memoryless (K=5)", "color": PALETTE["memoryless"], "y": psd_traces["Memoryless (K=5)"][1][mask].tolist(), "markers": False, "width": 2.0},
            {"label": "MP (K=5, M=2)", "color": PALETTE["mp"], "y": psd_traces["MP (K=5, M=2)"][1][mask].tolist(), "markers": False, "width": 2.0},
            {"label": "GMP (K=7, M=3, L=1)", "color": PALETTE["gmp7"], "y": psd_traces["GMP (K=7, M=3, L=1)"][1][mask].tolist(), "markers": False, "width": 2.2},
        ],
        y_min=-75.0,
        y_max=4.0,
        y_ticks=[-70, -60, -50, -45, -40, -30, -20, -10, 0],
        hlines=[{"y": -45.0, "color": PALETTE["limit"], "label": "3GPP -45 dBc ACLR reference"}],
        legend_pos="top-right",
    )

    # SVG 2: Side-by-side ACLR & EVM bar chart
    names = ["No DPD", "Memoryless (K=5)", "MP (K=5, M=2)", "GMP (K=5, M=2, L=1)", "GMP (K=7, M=3, L=1)"]
    short_names = ["No DPD", "ML (K=5)", "MP (5,2)", "GMP (5,2,1)", "GMP (7,3,1)"]
    write_dual_bar_chart(
        docs_dir / "dpd_comparison_metrics.svg",
        title="DPD Architecture Comparison: ACLR & EVM vs. 3GPP TS 38.104 Limits",
        subtitle=f"Held-out 64-QAM validation @ IBO = {nominal_ibo_db:.0f} dB | Indirect Learning Architecture (2 iterations)",
        categories=short_names,
        left_label="Worst Adjacent ACLR (dBc, lower = better)",
        left_vals=[main_results[n]["adj_worst_dbc"] for n in names],
        left_color=PALETTE["ideal"],
        left_limit=(-45.0, "3GPP ≤ -45 dBc"),
        right_label="RMS EVM (%, lower = better)",
        right_vals=[main_results[n]["evm_pct"] for n in names],
        right_color=PALETTE["gmp5"],
        right_limit=(3.5, "256-QAM ≤ 3.5%"),
    )

    # SVG 3: IBO backoff sweep
    write_line_chart(
        docs_dir / "ibo_backoff_sweep.svg",
        title="Worst-Case ACLR vs. GaN PA Input Backoff (Efficiency Trade-Off)",
        subtitle="Driving the PA harder (lower IBO) improves efficiency; GMP stays below -45 dBc at much lower backoff",
        x_label="PA Input Backoff IBO (dB below V_sat)",
        y_label="Worst Adjacent ACLR (dBc)",
        x_vals=ibo_grid,
        x_ticks=[(v, f"{v} dB") for v in ibo_grid],
        series=[
            {"label": "No DPD", "color": PALETTE["no_dpd"], "y": ibo_sweep["No DPD"]},
            {"label": "Memoryless (K=5)", "color": PALETTE["memoryless"], "y": ibo_sweep["Memoryless (K=5)"]},
            {"label": "MP (K=5, M=2)", "color": PALETTE["mp"], "y": ibo_sweep["MP (K=5, M=2)"]},
            {"label": "GMP (K=7, M=3, L=1)", "color": PALETTE["gmp7"], "y": ibo_sweep["GMP (K=7, M=3, L=1)"]},
        ],
        y_min=-70.0,
        y_max=-18.0,
        y_ticks=[-70, -60, -50, -45, -40, -30, -20],
        hlines=[{"y": -45.0, "color": PALETTE["limit"], "label": "3GPP TS 38.104 limit (-45 dBc)"}],
        legend_pos="bottom-left",
    )

    # SVG 4: VLSI fixed-point coefficient bit-width sweep
    write_line_chart(
        docs_dir / "fixed_point_vlsi_dpd.svg",
        title="VLSI DFE Coefficient Precision: Fixed-Point Bit-Width vs. ACLR",
        subtitle=f"GMP (K=7, M=3, L=1), {base_model.n_coeffs} complex coefficients | Signed INTb I/Q quantization",
        x_label="Coefficient Bit-Width (bits, signed I/Q)",
        y_label="Worst Adjacent ACLR (dBc)",
        x_vals=bit_grid,
        x_ticks=[(b, f"INT{b}") for b in bit_grid],
        series=[
            {"label": f"FP64 Reference ({fp64_aclr:.1f} dBc)", "color": PALETTE["ideal"], "y": [fp64_aclr] * len(bit_grid), "dash": "5 4", "markers": False},
            {"label": "Fixed-Point INTb GMP", "color": PALETTE["gmp5"], "y": fx_aclr},
        ],
        y_min=min(-70.0, min(fx_aclr) - 4.0, fp64_aclr - 4.0),
        y_max=max(-20.0, max(fx_aclr) + 4.0),
        y_ticks=[-70, -60, -50, -45, -40, -30, -20],
        hlines=[{"y": -45.0, "color": PALETTE["limit"], "label": "3GPP TS 38.104 limit (-45 dBc)"}],
        legend_pos="top-right",
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5G NR GaN PA DPD benchmark.")
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ibo", type=float, default=11.0)
    args = parser.parse_args()
    res = run_all(args.docs_dir, seed=args.seed, nominal_ibo_db=args.ibo)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
