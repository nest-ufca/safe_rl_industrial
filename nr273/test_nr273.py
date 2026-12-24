"""Unidades da grade e consistência entre o rádio, as filas, o Oracle e os agentes."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from gerador_sionna import grade
from oracle_inter.avaliar import episode
from oracle_inter.model import SCALE, Oracle, State
from referencias_ic import metrics

from channels import nr_mcs, nr_tbs
from channels.channel_source import ChannelSource
from channels.quadriga import QuadrigaChannels
from channels.radio import Link

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load(
    (ROOT / "env_config" / "industrial_nr273.yml").read_text(encoding="utf8")
)


class TestNR(unittest.TestCase):
    def test_grid(self):
        link = Link.from_yaml(CFG["basestations"], CFG["radio"])
        source = ChannelSource.parse(CFG["channel"], ROOT)
        source.validate(link, 100, 250, 1000)
        self.assertEqual(link.width, 360000)
        self.assertEqual(link.width * link.resources, 98280000)
        self.assertAlmostEqual(link.power_per_resource * 273, 0.1)
        self.assertAlmostEqual(
            link.noise_per_resource / (10 ** ((-174 + 9 - 30) / 10)), 360000
        )
        self.assertEqual(grade.DATA_RE, 78)
        with self.assertRaises(ValueError):
            ChannelSource.parse({"model": "sionna"}, ROOT).validate(
                link, 100, 250, 1000
            )
        with self.assertRaises(ValueError):
            ChannelSource.parse({"grid": "nr273"}, ROOT)
        with self.assertRaises(ValueError):
            link.validate_trace(1e8, 6e9, 100)

    def test_transport(self):
        self.assertEqual(len(nr_tbs.SMALL), 93)
        eff = np.array(nr_tbs.QM) * np.array(nr_tbs.R1024) / 1024
        np.testing.assert_allclose(
            eff, nr_mcs.EFFICIENCY, atol=0.0000501, rtol=0
        )
        self.assertEqual(nr_tbs.quantize(3824, 948), 3824)
        self.assertEqual(nr_tbs.quantize(3825, 948), 3840)
        self.assertEqual(nr_tbs.quantize(4024, 948), 4032)
        self.assertEqual(nr_tbs.quantize(4024, 193), 4040)
        np.testing.assert_array_equal(
            nr_tbs.bits(
                [0, -2, -1, 27, 27, 27, 27, 27], [1, 0, 3, 0, 1, 2, 7, 273]
            ),
            [24, 0, 0, 0, 576, 1160, 4032, 155776],
        )
        self.assertTrue((np.diff(nr_tbs.TBS, axis=1) >= 0).all())
        self.assertTrue((nr_tbs.TBS % 8 == 0).all())
        with self.assertRaises(ValueError):
            nr_tbs.bits([28], [1])

    def test_exhaustive(self):
        counts = [30, 40, 30]
        o = Oracle(counts, 273, 8, 5)
        self.assertEqual(len(o.quotas), 37675)
        self.assertTrue((o.quotas.sum(1) == 273).all())
        zero = np.zeros(100, dtype=np.int64)
        pending = zero + 100
        size = np.repeat([10000, 320, 512], counts) * SCALE
        state = State(pending, zero, size, zero, zero)
        # Referência independente por cota para um canal uniforme no MCS máximo.
        cap = []
        for n in counts:
            q, r = divmod(np.arange(274), n)
            ref = (n - r) * nr_tbs.bits(27, q) + r * nr_tbs.bits(27, q + 1)
            cap.append(ref)
        all_cap = np.column_stack(
            [tab[o.quotas[:, i]] for i, tab in enumerate(cap)]
        )
        valid = (all_cap[:, 0] >= 8 * 30 * 250) & (
            all_cap[:, 1] >= 5 * 40 * 250
        )
        result = o.solve(np.full((100, 273), 1.0e7), state, [1, 23, 24])
        self.assertEqual(result.feasible, int(valid.sum()))
        np.testing.assert_array_equal(
            result.capacity,
            SCALE
            * np.array([tab[result.quotas[i]] for i, tab in enumerate(cap)]),
        )
        self.assertEqual(result.per_ue.sum(), 273)
        z = o.solve(np.zeros((100, 273)), state, [0, 0, 0])
        self.assertEqual(z.capacity.sum(), 0)
        self.assertTrue(z.outage_global and z.outage_urllc)

    @unittest.skipUnless(
        os.environ.get("IC_TEST_NR") == "1", "Requer sim_71.mat de 273 PRBs"
    )
    def test_channel_and_schedulers(self):
        from avaliar_atrasos_local import evaluate
        from test_tti import DummyPolicy

        from agents.marl_safe import MARLSafe

        ch = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
        ch.configure_radio(CFG["basestations"], CFG["radio"])
        ch.configure_source(CFG["channel"], 250, 12)
        ch.episode_channels = ch.read_mat_files(70)
        ch.validate_sampling(250, 12)
        d, _ = episode(ch, CFG, 71, 20071, 12, 8)
        self.assertEqual(metrics(d)["ttis"], 12)
        self.assertEqual(int(d["tti_candidates"]), 37675)
        del ch
        spaces = MARLSafe.get_action_space()
        for choice in (0, 1, 2):
            pol = {
                "inter_slice_sched": DummyPolicy(
                    spaces["player_0"], np.array([0.6, 0.3, -0.6])
                ),
                "intra_slice_sched": DummyPolicy(spaces["player_1"], choice),
            }
            with TemporaryDirectory() as tmp:
                evaluate(
                    pol,
                    70,
                    20071,
                    0,
                    12,
                    Path(tmp),
                    rotate_rr=True,
                    config_name="industrial_nr273",
                    embb_target=8,
                )
                with np.load(
                    Path(tmp) / "sim_71.npz", allow_pickle=False
                ) as saved:
                    self.assertEqual(metrics(saved)["ttis"], 12)
                    np.testing.assert_array_equal(
                        saved["pkt_incoming"], d["pkt_incoming"]
                    )
                    self.assertTrue((saved["intra_actions"] == choice).all())


if __name__ == "__main__":
    unittest.main()
