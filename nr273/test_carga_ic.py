"""Verifica a conservação de identidades, tráfego e métricas do piloto de carga."""
import csv
import os
import unittest
from pathlib import Path

import numpy as np
from carga_ic import (
    BASE,
    CHANNELS,
    ORIGINAL,
    ROOT,
    SERVICES,
    N,
    configuration,
    inputs_for,
    measure,
    order_for,
    summarize,
    traces,
)


class TestCarga(unittest.TestCase):
    def test_reducao(self):
        cfg, scenarios = configuration()
        original = np.broadcast_to(np.arange(100), (5, 100))
        extra = original[:, :70] + 100
        for label, counts in scenarios.items():
            config, order, packets = inputs_for(cfg, counts, original, extra)
            np.testing.assert_array_equal(np.sort(order), np.arange(100))
            e, u, m = counts
            np.testing.assert_array_equal(order[:e], np.arange(e))
            np.testing.assert_array_equal(
                order[e : e + u], np.arange(30, 30 + u)
            )
            np.testing.assert_array_equal(
                order[e + u : e + u + 30], np.arange(70, 100)
            )
            np.testing.assert_array_equal(
                packets[:, : 100 - m + 30], original[:, order[: 100 - m + 30]]
            )
            np.testing.assert_array_equal(
                packets[:, 100 - m + 30 :], extra[:, order[100 - m + 30 :]]
            )
            self.assertEqual(
                [
                    config["slices"]["slice_req"][s]["number_ues"]
                    for s in SERVICES
                ],
                counts,
            )
        self.assertEqual(
            [cfg["slices"]["slice_req"][s]["number_ues"] for s in SERVICES],
            ORIGINAL,
        )
        with self.assertRaises(ValueError):
            order_for([25, 40, 30])

    @unittest.skipUnless(
        os.getenv("IC_CARGA_REF"), "Requer campanha NR de referência"
    )
    def test_referencia(self):
        root = Path(os.environ["IC_CARGA_REF"])
        cfg, _ = configuration()
        rows = []
        with (root / "por_canal.csv").open(encoding="utf8", newline="") as f:
            old = {
                int(r["canal"]): r
                for r in csv.DictReader(f)
                if int(r["tx_dbm"]) == 30 and int(r["meta_embb"]) == 8
            }
        for n in CHANNELS:
            with np.load(
                root / "meta_8" / "30dBm" / f"sim_{n}.npz", allow_pickle=False
            ) as archive:
                d = dict(archive)
            original, _ = traces(cfg, 20000 + n, n, N)
            np.testing.assert_array_equal(d["pkt_incoming"], original)
            row = measure(d, n, 30, 8, 20000 + n, 273)
            self.assertEqual(set(row), set(old[n]))
            for k, v in row.items():
                if v is not None:
                    self.assertAlmostEqual(
                        float(old[n][k]),
                        float(v),
                        places=8,
                        msg=f"Canal {n}, {k}",
                    )
            rows.append(
                dict(
                    row,
                    cenario=BASE,
                    n_embb=30,
                    n_urllc=40,
                    n_mmtc=30,
                    oferta_nominal_mbps=621.5,
                )
            )
        self.assertEqual(
            summarize(rows)[0]["ttis_com_violacao"],
            sum(int(r["ttis_com_violacao"]) for r in old.values()),
        )

    @unittest.skipUnless(
        os.getenv("IC_TEST_NR") == "1", "Requer canal de validação 71"
    )
    def test_piloto_curto(self):
        from oracle_inter.avaliar import episode
        from referencias_ic import metrics

        from channels.quadriga import QuadrigaChannels

        cfg, scenarios = configuration()
        ch = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
        ch.configure_radio(cfg["basestations"], cfg["radio"])
        ch.configure_source(cfg["channel"], 250, 10)
        raw = ch.read_mat_files(70)
        original, extra = traces(cfg, 20071, 71, 10)
        for label, counts in scenarios.items():
            config, order, pkts = inputs_for(cfg, counts, original, extra)
            ch.episode_channels = raw[:, :, order, :, :10]
            ch.validate_sampling(250, 10)
            np.testing.assert_array_equal(
                ch.episode_channels[0, :, :, 15, 2],
                raw[0, :, :, 15, 2][:, order],
            )
            d, _ = episode(ch, config, 71, 20071, 10, 8, packet_trace=pkts)
            np.testing.assert_array_equal(d["pkt_incoming"], pkts)
            np.testing.assert_array_equal(
                d["capacity_floors_units"],
                np.array(counts[:2]) * [8, 5] * 250 * 40,
            )
            np.testing.assert_array_equal(
                d["slice_ue_assoc"][0].sum(1), counts
            )
            out = metrics(d)
            for i, s in enumerate(SERVICES):
                mask = d["slice_ue_assoc"][0, i].astype(bool)
                self.assertAlmostEqual(
                    out[s + "_mbps_ue"],
                    (
                        d["pkt_effective_thr"][:, mask]
                        * d["packet_bits"][mask]
                    ).mean()
                    / 250,
                )


if __name__ == "__main__":
    unittest.main()
