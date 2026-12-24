"""Verificações do gerador e das duas definições de vazão, sem simular canais."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from alfa1_c import GOALS, demand, inputs, paired_traffic
from ambiente_c import RecordedEnvC, condition
from ambiente_ic import RecordedEnv


class TestAlfa1(unittest.TestCase):
    def test_oferta_pareada(self):
        previous = None
        for g in GOALS:
            cfg, packets = inputs(71, g)
            req = cfg["slices"]["slice_req"]
            self.assertEqual(req["embb"]["ue_throughput"], g)
            self.assertEqual(req["embb"]["offered_mbps"], g)
            if previous is not None:
                np.testing.assert_array_equal(
                    previous[:, 20:], packets[:, 20:]
                )
                self.assertTrue(np.all(packets[:, :20] >= previous[:, :20]))
                self.assertGreater(
                    packets[:, :20].sum(), previous[:, :20].sum()
                )
            previous = packets
            sizes = np.repeat(
                [
                    8 * req[name]["packet_bytes"]
                    for name in ("embb", "urllc", "mmtc")
                ],
                [20, 30, 50],
            )
            data = dict(pkt_incoming=packets, packet_bits=sizes, tti_us=250)
            traffic = paired_traffic(71, data)(
                100, np.random.default_rng(9), tti_us=250
            )
            for t in (0, 60, 999):
                np.testing.assert_array_equal(
                    traffic.step(None, req, t, 70) / 4000 / sizes, packets[t]
                )

    def test_metas_treino_validacao(self):
        env = object.__new__(RecordedEnvC)
        for paired in (False, True):
            req = {"embb": dict(offered_mbps=14, oferta_igual_meta=paired)}
            for validation in (False, True):
                for i in range(180 if validation else 210):
                    n, g = condition(i, validation)
                    env.completed = i
                    env.comm_env = SimpleNamespace(
                        slice_req=req,
                        initial_episode_number=80 if validation else 0,
                        episode_number=n - 1,
                        ues=SimpleNamespace(poisson_means_mbps=[g, 5, 0.1]),
                        slices=SimpleNamespace(requirements=req),
                    )
                    obs = dict(
                        player_0=[1, 0.6, 0.4, 5 / g, 0.02, 0.6, 0.1 / g, 1, 1]
                    )
                    with patch.object(
                        RecordedEnv, "reset", return_value=(obs, {})
                    ):
                        env.reset()
                    self.assertEqual(req["embb"]["ue_throughput"], g)
                    self.assertEqual(
                        req["embb"]["offered_mbps"], g if paired else 14
                    )

    def test_fila_vazia_nao_reduz_capacidade(self):
        # Cada linha tem 20 UEs. O piso de 6 Mbps exige 1500 bits por UE.
        shape = (3, 20)
        bits = np.array([2000, 1000, 1000])[:, None] * np.ones(
            shape, dtype=int
        )
        incoming = np.zeros(shape, dtype=int)
        incoming[2] = 1
        data = dict(
            slice_ue_assoc=np.ones((1, 1, 20)),
            overflow_pkts=np.zeros(shape),
            packet_bits=np.full(20, 10000),
            pkt_incoming=incoming,
            buffer_bits=np.zeros(shape),
            capacity_bits=bits,
            served_bits=np.minimum(incoming * 10000, bits),
            pkt_effective_thr=np.zeros(shape),
            tti_us=250,
        )
        stats = demand(data, 6, 71, "teste")
        self.assertEqual(stats["tti_vazao_efetiva_abaixo"], 3)
        self.assertEqual(stats["tti_capacidade_abaixo"], 2)
        self.assertEqual(stats["tti_capacidade_abaixo_com_pouca_demanda"], 1)
        self.assertEqual(stats["tti_capacidade_abaixo_mas_cobre_demanda"], 1)


if __name__ == "__main__":
    unittest.main()
