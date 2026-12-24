"""Testes de unidades, ganho complexo, pareamento e rastreabilidade dos ensaios."""
import copy
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from piloto_radio import configs
from plotar_atrasos_sbrt import calculate_episode

from channels.quadriga import QuadrigaChannels
from channels.radio import Link, dbm_to_w, gain
from traffics.industrial import IndustrialTraffic

D = dict(configs())
C = D["media"]
L = Link.from_yaml(C["basestations"], C["radio"])


class TestRadio(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(dbm_to_w(20), 0.1)
        self.assertAlmostEqual(dbm_to_w(35), np.sqrt(10))
        self.assertAlmostEqual(L.power_per_resource * 100, dbm_to_w(35))
        self.assertEqual(L.width, 100000)
        self.assertAlmostEqual(10 * np.log10(L.noise_per_resource) + 30, -115)
        wide = replace(L, bandwidth_hz=1e8, mode="abstract")
        self.assertAlmostEqual(
            wide.noise_per_resource / L.noise_per_resource, 10
        )
        np.testing.assert_allclose(
            L.efficiency(np.array([[1e-7 + 0j, 0, 0, 0]])), np.log2(1 + 0.1)
        )

    def test_mrt(self):
        v = np.array([[1, 1j, 0, 0], [0, 0, 0, 0]], dtype=complex)
        np.testing.assert_array_equal(gain(v), [2, 0])
        np.testing.assert_array_equal(gain(v, "legacy"), [0, 0])
        rng = np.random.default_rng(41)
        v = rng.normal(size=(300, 4)) + 1j * rng.normal(size=(300, 4))
        w = v.conj() / np.linalg.norm(v, axis=1, keepdims=True)
        np.testing.assert_allclose(abs((v * w).sum(1)) ** 2, gain(v))
        np.testing.assert_allclose(
            gain(v * np.exp(1j * rng.normal(size=v.shape))), gain(v)
        )
        np.testing.assert_allclose(
            gain(v, "legacy"), abs((v * w.conj()).sum(1)) ** 2
        )

    def test_wrong_band_and_grid(self):
        L.validate_trace(1e7, 6e9, 100)
        for item in [(1e8, 6e9, 100), (1e7, 6e9, 99), (1e7, 5e9, 100)]:
            with self.assertRaises(ValueError):
                L.validate_trace(*item)
        for kw in (
            dict(tx_dbm=float("nan")),
            dict(noise_figure_db=-1),
            dict(fixed_noise_w=1e-13),
            dict(resources=0),
        ):
            with self.assertRaises(ValueError):
                replace(L, **kw)

    def test_masks(self):
        c = QuadrigaChannels(100, 1, np.array([100]))
        c.configure_radio(C["basestations"], C["radio"])
        rng = np.random.default_rng(19)
        v = rng.normal(size=(1, 4, 100, 100, 1)) + 1j * rng.normal(
            size=(1, 4, 100, 100, 1)
        )
        c.episode_channels = v
        a = np.zeros((1, 100, 100))
        a[0, rng.integers(0, 100, 100), np.arange(100)] = 1
        se = c.calc_spectral_eff(a, 0)
        np.testing.assert_allclose(
            se[0], a[0] * L.efficiency(v[0, :, :, :, 0].transpose(1, 2, 0))
        )
        self.assertFalse(c.calc_spectral_eff(np.zeros_like(a), 0).any())

    def test_ceiling(self):
        capped = replace(L, ceiling_bps_hz=7.4063)
        self.assertAlmostEqual(capped.efficiency(np.ones(4)), 7.4063)
        self.assertEqual(capped.efficiency(np.zeros(4)), 0)

    def test_load_pairing(self):
        prev = None
        for level, tag in enumerate(("baixa", "media", "alta"), 1):
            req = D[tag]["slices"]["slice_req"]
            gen = IndustrialTraffic(100, np.random.default_rng(17), tti_us=250)
            y = np.stack(
                [gen.step(np.zeros((3, 100)), req, t, 0) for t in range(1800)]
            )
            self.assertAlmostEqual(
                y[:, :30].mean() / 1e6, 2 * level, delta=0.22
            )
            if prev is not None:
                np.testing.assert_array_equal(y[:, 30:], prev[:, 30:])
                self.assertTrue(np.all(y[:, :30] >= prev[:, :30]))
            prev = y

    def test_plotter_consistency(self):
        history = Path(__file__).parent / "validacao/media/delay_0/sim_71.npz"
        if not history.exists():
            self.skipTest("Histórico de validação opcional")
        calculate_episode(history, C)
        cfg = copy.deepcopy(C)
        cfg["radio"]["tx_dbm"] = 20
        with self.assertRaisesRegex(ValueError, "rádio"):
            calculate_episode(history, cfg)
        with self.assertRaisesRegex(ValueError, "Oferta"):
            calculate_episode(history, D["alta"])


if __name__ == "__main__":
    unittest.main()
