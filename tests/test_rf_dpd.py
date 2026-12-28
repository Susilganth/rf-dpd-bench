"""Unit tests verifying 5G OFDM generation, GaN PA distortion, DPD linearization, and fixed-point quantization."""

from __future__ import annotations

import unittest
import numpy as np

from rf_dpd.dpd import DPDSpec, apply_dpd, build_basis_matrix, fit_dpd_ila, quantize_dpd_coeffs
from rf_dpd.metrics import compute_aclr_db, compute_evm_pct, compute_nmse_db, compute_papr_db
from rf_dpd.pa_model import apply_pa, drifted_gan_pa, nominal_gan_pa
from rf_dpd.waveform import OFDMConfig, generate_ofdm, scale_to_ibo, soft_clip_cfr


class TestRFDPDBench(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = OFDMConfig()
        self.rng = np.random.default_rng(7)
        self.wf_train = generate_ofdm(self.cfg, n_symbols=20, rng=self.rng)
        self.wf_val = generate_ofdm(self.cfg, n_symbols=12, rng=self.rng)
        self.pa = nominal_gan_pa()

    def test_ideal_ofdm_zero_evm_and_low_aclr(self) -> None:
        wf_unfiltered = generate_ofdm(OFDMConfig(apply_duc_filter=False), n_symbols=8, rng=np.random.default_rng(1))
        self.assertLess(compute_evm_pct(wf_unfiltered.samples, wf_unfiltered), 1e-10)
        evm = compute_evm_pct(self.wf_val.samples, self.wf_val)
        aclr = compute_aclr_db(self.wf_val.samples, self.cfg.fs_hz, self.cfg.signal_bw_hz)
        self.assertLess(evm, 1.0)
        self.assertLess(aclr["adj_worst_dbc"], -60.0)

    def test_cfr_reduces_papr(self) -> None:
        papr_raw = compute_papr_db(self.wf_val.samples)
        cfr = soft_clip_cfr(self.wf_val.samples, 7.5, self.cfg)
        papr_cfr = compute_papr_db(cfr)
        self.assertLess(papr_cfr, papr_raw)

    def test_gmp_beats_mp_and_memoryless_out_of_sample(self) -> None:
        xt = scale_to_ibo(self.wf_train.samples, 11.0, self.pa.v_sat)
        xv = scale_to_ibo(self.wf_val.samples, 11.0, self.pa.v_sat)

        y_raw = apply_pa(xv, self.pa)
        aclr_raw = compute_aclr_db(y_raw, self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]

        spec_ml = DPDSpec("ML", poly_order=5, mem_depth=0, cross_lag=0, ridge_lambda=1e-7)
        spec_mp = DPDSpec("MP", poly_order=5, mem_depth=2, cross_lag=0, ridge_lambda=1e-7)
        spec_gmp = DPDSpec("GMP", poly_order=7, mem_depth=3, cross_lag=1, ridge_lambda=1e-7)

        aclr_ml = compute_aclr_db(
            apply_pa(apply_dpd(xv, fit_dpd_ila(xt, self.pa, spec_ml)), self.pa),
            self.cfg.fs_hz,
            self.cfg.signal_bw_hz,
        )["adj_worst_dbc"]
        aclr_mp = compute_aclr_db(
            apply_pa(apply_dpd(xv, fit_dpd_ila(xt, self.pa, spec_mp)), self.pa),
            self.cfg.fs_hz,
            self.cfg.signal_bw_hz,
        )["adj_worst_dbc"]
        m_gmp = fit_dpd_ila(xt, self.pa, spec_gmp)
        y_gmp = apply_pa(apply_dpd(xv, m_gmp), self.pa)
        aclr_gmp = compute_aclr_db(y_gmp, self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]

        self.assertLess(aclr_ml, aclr_raw - 8.0)
        self.assertLess(aclr_mp, aclr_ml - 4.0)
        self.assertLess(aclr_gmp, aclr_mp - 2.0)
        self.assertLess(aclr_gmp, -52.0)
        self.assertLess(compute_nmse_db(xv, y_gmp), compute_nmse_db(xv, y_raw) - 18.0)

    def test_fixed_point_int16_tracks_fp64(self) -> None:
        xt = scale_to_ibo(self.wf_train.samples, 11.0, self.pa.v_sat)
        xv = scale_to_ibo(self.wf_val.samples, 11.0, self.pa.v_sat)
        spec = DPDSpec("GMP", poly_order=7, mem_depth=3, cross_lag=1, ridge_lambda=1e-7)
        model = fit_dpd_ila(xt, self.pa, spec)
        q16 = quantize_dpd_coeffs(model, 16)
        q8 = quantize_dpd_coeffs(model, 8)
        a_fp = compute_aclr_db(apply_pa(apply_dpd(xv, model), self.pa), self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]
        a_16 = compute_aclr_db(apply_pa(apply_dpd(xv, q16), self.pa), self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]
        a_8 = compute_aclr_db(apply_pa(apply_dpd(xv, q8), self.pa), self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]
        self.assertLess(abs(a_16 - a_fp), 1.5)
        self.assertLess(a_16, a_8)

    def test_thermal_drift_adaptation_recovers_aclr(self) -> None:
        xt = scale_to_ibo(self.wf_train.samples, 11.0, self.pa.v_sat)
        xv = scale_to_ibo(self.wf_val.samples, 11.0, self.pa.v_sat)
        pa_hot = drifted_gan_pa(40.0)
        spec = DPDSpec("GMP", poly_order=7, mem_depth=3, cross_lag=1, ridge_lambda=1e-7)
        static_m = fit_dpd_ila(xt, self.pa, spec)
        adapt_m = fit_dpd_ila(xt, pa_hot, spec)
        a_static = compute_aclr_db(apply_pa(apply_dpd(xv, static_m), pa_hot), self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]
        a_adapt = compute_aclr_db(apply_pa(apply_dpd(xv, adapt_m), pa_hot), self.cfg.fs_hz, self.cfg.signal_bw_hz)["adj_worst_dbc"]
        self.assertLess(a_adapt, a_static - 10.0)

    def test_basis_matrix_column_count(self) -> None:
        x = np.ones(64, dtype=np.complex128)
        # MP: K=5 (3 odd orders) * (M+1=3) = 9 cols
        self.assertEqual(build_basis_matrix(x, DPDSpec("MP", 5, 2, 0)).shape[1], 9)
        # GMP: 9 aligned + 2 nonlinear orders * 3 taps * 2 lags = 9 + 12 = 21 cols
        self.assertEqual(build_basis_matrix(x, DPDSpec("GMP", 5, 2, 1)).shape[1], 21)


if __name__ == "__main__":
    unittest.main()
