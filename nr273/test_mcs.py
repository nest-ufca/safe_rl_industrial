"""Testes determinísticos de MCS e reprodução independente do diagnóstico."""
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from piloto_radio import configs

from channels import nr_mcs
from channels.quadriga import QuadrigaChannels
from channels.radio import Link

BASE = Path(__file__).resolve().parent / "validacao/ruido100/delay_0"
CONFIG = dict(configs())["ruido100"]
LINK = Link.from_yaml(CONFIG["basestations"], CONFIG["radio"])
MCS = replace(LINK, tx_dbm=20, mcs_block_bits=640, mcs_bler_target=0.1)


class TestMcs(unittest.TestCase):
    def test_thresholds_and_outage(self):
        snr = np.array(
            [0, 10 ** (27.6 / 10), 10 ** (31.74 / 10), 10 ** (31.75 / 10), 1e9]
        )
        idx = nr_mcs.choose(snr, np.array([0, 1, 3, 4, 5]), 6, 640, 0.1)
        np.testing.assert_array_equal(idx, [-1, 26, -2, 26, 27, 27])
        np.testing.assert_array_equal(
            nr_mcs.efficiency(idx), [0, 7.1602, 0, 7.1602, 7.4063, 7.4063]
        )
        np.testing.assert_array_equal(
            nr_mcs.choose([], [], 2, 640, 0.1), [-2, -2]
        )

    def test_eesm(self):
        # Um recurso fraco e outro forte devem formar um único MCS.
        rng = np.random.default_rng(76)
        items = rng.integers(1, 6, 100)
        x = 10 ** rng.uniform(-1, 3.0, items.sum())
        groups = np.repeat(np.arange(len(items)), items)
        for block in [456, 640, 4096]:
            for target in [0.01, 0.1]:
                row = nr_mcs.choose(x, groups, len(items), block, target)
                for i, k in enumerate(row):
                    valid = [
                        j
                        for j, s, b in nr_mcs.parameters(block, target)
                        if -b
                        * np.log(
                            np.exp(
                                -x[groups == i].astype(np.longdouble) / b
                            ).mean()
                        )
                        >= s
                    ]
                    self.assertEqual(k, max(valid, default=-1))

    def test_validation(self):
        for settings in [
            dict(mcs_bler_target=None),
            dict(mcs_block_bits=500),
            dict(ceiling_bps_hz=2),
        ]:
            with self.assertRaises(ValueError):
                replace(MCS, **settings)
        for snr, ue in [
            ([-1], [0]),
            ([np.nan], [0]),
            ([1, 1], [1, 0]),
            ([1], [2]),
        ]:
            with self.assertRaises(ValueError):
                nr_mcs.choose(snr, ue, 2, 640, 0.1)
        with self.assertRaises(ValueError):
            MCS.efficiency(np.ones(4))
        self.assertNotIn("mcs_block_bits", json.loads(LINK.stamp()))
        self.assertEqual(json.loads(MCS.stamp())["mcs_block_bits"], 640)

    @unittest.skipUnless(
        (BASE / "sim_71.npz").is_file(), "Referência legada local opcional"
    )
    def test_legacy_stamp(self):
        with np.load(BASE / "sim_71.npz", allow_pickle=False) as a:
            self.assertEqual(str(a["radio_json"]), LINK.stamp())

    @unittest.skipUnless(
        os.environ.get("TESTE_CANAL_71") == "1", "Canal real opcional"
    )
    def test_reference(self):
        c = QuadrigaChannels(100, 1, np.array([100]))
        c.configure_radio(
            CONFIG["basestations"],
            dict(
                CONFIG["radio"],
                tx_dbm=20,
                mcs_block_bits=640,
                mcs_bler_target=0.1,
            ),
        )
        with np.load(BASE / "sim_71.npz", allow_pickle=False) as data:
            r = data["rbs_per_ue"]
        c.step(0, 70, np.zeros(100))
        for t, row in enumerate(r):
            a = np.zeros((1, 100, 100))
            a[0, np.repeat(np.arange(100), row), np.arange(100)] = 1
            se = c.step(t, 70, np.zeros(100), a)
            np.testing.assert_allclose(
                se[0].sum(1), row * nr_mcs.efficiency(c.mcs_history[-1])
            )
        idx = c.radio_export()["mcs_per_ue"]
        np.testing.assert_array_equal(idx == -2, r == 0)
        self.assertAlmostEqual(
            100 * np.mean(idx[r > 0] == 27), 66.45, delta=0.005
        )
        c.configure_radio(CONFIG["basestations"], CONFIG["radio"])
        self.assertFalse(c.mcs_history)
        self.assertNotIn("mcs_per_ue", c.radio_export())


if __name__ == "__main__":
    unittest.main()
