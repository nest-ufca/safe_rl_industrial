"""Verificações determinísticas do plano de treino e do pareamento no cenário C."""
import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ambiente_c import METAS, condition
from marlsafe_c import (
    CONFIG,
    ORDER,
    ROOT,
    check_pair,
    checked_plan,
    load,
    metrics,
    paired_classes,
    read_policies,
    report,
)


class TestTreinoC(unittest.TestCase):
    def test_divisao(self):
        training = [condition(t, False) for t in range(210)]
        validation = [condition(t, True) for t in range(180)]
        self.assertEqual(
            Counter(g for _, g in training), Counter({g: 35 for g in METAS})
        )
        self.assertEqual(len(set(training)), 210)
        self.assertEqual([n for n, _ in training], list(range(1, 71)) * 3)
        self.assertEqual(
            validation, [(n, g) for n in range(81, 91) for g in METAS] * 3
        )
        self.assertTrue(
            set(range(71, 81)).isdisjoint(n for n, g in training + validation)
        )

    @unittest.skipUnless(
        os.getenv("IC_C_SMOKE_CK"),
        "Requer checkpoint e históricos do cenário C",
    )
    def test_par(self):
        import torch
        from avaliar_atrasos_local import evaluate

        torch.set_num_threads(1)
        checkpoint = Path(os.environ["IC_C_SMOKE_CK"])
        oracle = ROOT / "execucoes/varredura_c01"
        plan = checked_plan(oracle, checkpoint, "retreinado")
        os.environ["SIONNA_CHANNEL_DIR"] = plan["pasta"]
        policy = read_policies(checkpoint)
        base = load(Path(plan["referencia"]) / "C/sim_71.npz")
        channel, traffic = paired_classes(plan, 71, base)
        with TemporaryDirectory() as tmp:
            for g in (6, 16):
                o = load(oracle / f"meta_{g}/sim_71.npz")
                evaluate(
                    policy,
                    70,
                    20071,
                    0,
                    1000,
                    Path(tmp),
                    rotate_rr=True,
                    channel_class=channel,
                    traffic_class=traffic,
                    config_name=CONFIG,
                    embb_target=g,
                )
                m = load(Path(tmp) / "sim_71.npz")
                m["physical_ue_id"] = ORDER
                check_pair(m, o)
                rows = [
                    dict(
                        metodo=method,
                        meta_embb=g,
                        canal=71,
                        semente=20071,
                        **metrics(d),
                    )
                    for method, d in (("MARLSafe", m), ("Oracle-RR", o))
                ]
                self.assertEqual(len(report(Path(tmp), rows)), 2)
                self.assertTrue((Path(tmp) / "comparacao.csv").is_file())


if __name__ == "__main__":
    unittest.main()
