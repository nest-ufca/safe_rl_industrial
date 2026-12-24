"""Testes de equivalência do Oracle com RR, PF e MT na grade NR."""
import unittest
from collections import deque
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agents.common import max_throughput, proportional_fairness, round_robin
from channels import nr_mcs, nr_tbs

from .escolha import ChoiceOracle, plans
from .model import SCALE, State, select


def original(o, cursor, quotas, modes):
    """Distribuição com as funções originais do MARLSafe, sem reutilizar plans."""
    cursor = cursor.copy()
    obs = deque(
        dict(
            last_measured_se=o.se,
            buffer_bits=o.backlog,
            served_bits=h,
            buffer_occupancies=o.backlog > 0,
        )
        for h in o.history
    )
    env = SimpleNamespace(
        comm_env=SimpleNamespace(
            channel=SimpleNamespace(link=SimpleNamespace(nr273=True))
        )
    )
    allocation = np.zeros((1, len(o.se), o.bands))
    for s, mode in enumerate(modes):
        if not quotas[s]:
            continue
        ids = np.arange(o.bounds[s], o.bounds[s + 1])
        if mode == 0:
            round_robin(
                allocation,
                s,
                quotas,
                ids,
                obs,
                account_buffer=False,
                rr_cursor=cursor,
            )
        else:
            fn = proportional_fairness if mode == 1 else max_throughput
            fn(
                allocation,
                s,
                quotas,
                ids,
                env,
                obs,
                np.array([o.bands]),
                rr_cursor=cursor,
            )
    return allocation[0].sum(1).astype(int), cursor


def brute(o, snr, state, cursor):
    # Todas as 27 ações, inclusive as equivalentes em slices de cota zero.
    variants = np.array(list(product(range(3), repeat=3)))
    q = np.repeat(o.quotas, len(variants), axis=0)
    modes = np.tile(variants, (len(o.quotas), 1))
    # Usa o escalonador original e o MCS original, sem podas do Oracle.
    rows = [original(o, cursor, x, y) for x, y in zip(q, modes)]
    per = np.stack([r[0] for r in rows])
    n = len(o.se)
    ids = np.repeat(np.arange(per.size), per.ravel())
    bands = np.tile(np.arange(o.bands), len(per))
    mcs = nr_mcs.choose(snr[ids % n, bands], ids, per.size, o.block, o.bler)
    cap = nr_tbs.bits(mcs.reshape(per.shape), per) * SCALE
    used = np.minimum(cap, state.pending * state.size - state.partial)
    done = (used + state.partial) // state.size
    miss = state.due - np.clip(done - state.late, 0, state.due)
    due = np.add.reduceat(state.due, o.starts)
    values = [
        np.add.reduceat(v, o.starts, axis=1)
        for v in (cap, done * state.size, used, miss)
    ]
    k, _, u = select(*values, due, o.floors)
    ok = (values[0][:, :2] >= o.floors).all(1) & (values[3] == 0).all(1)
    return (
        q[k],
        modes[k],
        *rows[k],
        *(v[k] for v in values),
        int(ok.reshape(-1, 27).any(1).sum()),
        u == 0,
    )


class ChoiceTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(947)
        situations = set()
        for i in range(9):
            goals = [(0.0, 0.0), (100.0, 0.1), (1.0, 100.0)][i % 3]
            o = ChoiceOracle([2, 3, 2], 5 + i % 3, *goals)
            o.se = rng.uniform(0, 7, 7)
            o.backlog = rng.integers(10, 1000, 7).astype(float)
            o.history.appendleft(rng.integers(0, 3, 7).astype(float))
            cursor = np.array([1, 2, 1])
            snr = 10.0 ** rng.uniform(-1, 3, (7, o.bands))
            size = rng.integers(8, 65, 7) * 8 * SCALE
            z = np.zeros(7, dtype=np.int64)
            due = z if i < 3 else rng.integers(0, 3, 7)
            st = State(z + 4, rng.integers(0, size), size, z + i % 2, due)
            ans = o.solve(snr, st, cursor)
            situations.add((ans.outage_global, ans.outage_urllc))
            for actual, expected in zip(
                (
                    ans.quotas,
                    ans.actions,
                    ans.per_ue,
                    ans.next_cursor,
                    ans.capacity,
                    ans.delivered,
                    ans.served,
                    ans.missed,
                    ans.feasible,
                    ans.outage_urllc,
                ),
                brute(o, snr, st, cursor),
            ):
                np.testing.assert_array_equal(
                    actual, expected, err_msg=f"estado {i}"
                )
            np.testing.assert_array_equal(cursor, [1, 2, 1])
        self.assertEqual(
            situations, {(False, False), (True, False), (True, True)}
        )

    def test_all_quotas_real_grid(self):
        rng = np.random.default_rng(53)
        o = ChoiceOracle([20, 30, 50], 273, 16, 5)
        cursor = np.array([9, 21, 33])
        np.testing.assert_array_equal(nr_tbs.TBS[-1], nr_tbs.TBS.max(0))
        for stage in range(3):
            if stage == 1:
                o.backlog = rng.choice(
                    [0.0, 320.0, 123.0, 512.0, 10000.0], 100
                )
                o.se = rng.choice([0.0, 1.0, 7.4063], 100)
            if stage == 2:
                o.history.extendleft(
                    rng.integers(0, 1400, (10, 100)).astype(float)
                )
                o.se = rng.uniform(0, 7.4, 100)
            sizes, rotates = plans(
                o.counts, 273, cursor, o.se, o.backlog, np.mean(o.history, 0)
            )
            for q in range(274):
                for mode in range(3):
                    # Três cotas q testadas em triplas válidas com soma 273.
                    quotas = (
                        np.array([q, 273 - q, 0])
                        if q % 2
                        else np.array([0, 273 - q, q])
                    )
                    for qs in [
                        quotas,
                        np.array([273 - q, 0, q]),
                        np.array([q, 0, 273 - q]),
                    ]:
                        per, after = original(o, cursor, qs, [mode] * 3)
                        calc = np.concatenate(
                            [
                                sizes[mode, qs[j], l:h]
                                for j, (l, h) in enumerate(
                                    zip(o.bounds, o.bounds[1:])
                                )
                            ]
                        )
                        np.testing.assert_array_equal(calc, per)
                        np.testing.assert_array_equal(
                            (cursor + qs * rotates[mode, qs, np.arange(3)])
                            % o.counts,
                            after,
                        )

    def test_archived_marl(self):
        root = Path(__file__).resolve().parents[1] / "execucoes"
        files = [
            root / "alfa1_c01/referencias/meta_8/sim_71.npz",
            root / "alfa1_20_01/novos/marlsafe/meta_20/sim_101.npz",
        ]
        if not all(p.is_file() for p in files):
            self.skipTest("Históricos opcionais ausentes")
        for path in files:
            with np.load(path) as d:
                m = {
                    k: d[k]
                    for k in (
                        "mcs_per_ue",
                        "served_bits",
                        "buffer_bits",
                        "rbs_per_ue",
                        "rr_cursor_before",
                        "intra_actions",
                        "rbs_per_slice",
                        "rr_cursor_end",
                    )
                }
            o = ChoiceOracle([20, 30, 50], 273, 8, 5)
            for t, per in enumerate(m["rbs_per_ue"]):
                ids = np.repeat(np.arange(100), per)
                alloc = np.zeros((1, 100, 273))
                alloc[0, ids, np.arange(273)] = 1
                if t < 15 or t % 17 == 0 or t == 999:
                    c, qs, acts = (
                        m[k][t]
                        for k in (
                            "rr_cursor_before",
                            "rbs_per_slice",
                            "intra_actions",
                        )
                    )
                    np.testing.assert_array_equal(qs, qs.astype(int))
                    qs = qs.astype(int)
                    sizes, rotates = plans(
                        o.counts,
                        273,
                        c,
                        o.se,
                        o.backlog,
                        np.mean(o.history, 0),
                    )
                    pred = np.concatenate(
                        [
                            sizes[acts[j], qs[j], l:h]
                            for j, (l, h) in enumerate(
                                zip(o.bounds, o.bounds[1:])
                            )
                        ]
                    )
                    np.testing.assert_array_equal(
                        pred, per, err_msg=f"{path} TTI {t}"
                    )
                    after = (
                        c + qs * rotates[acts, qs, np.arange(3)]
                    ) % o.counts
                    np.testing.assert_array_equal(
                        after,
                        m["rr_cursor_before"][t + 1]
                        if t < 999
                        else m["rr_cursor_end"],
                    )
                o.observe(
                    {k: m[k][t] for k in ("served_bits", "buffer_bits")},
                    alloc,
                    alloc
                    * nr_mcs.efficiency(m["mcs_per_ue"][t])[None, :, None],
                )


if __name__ == "__main__":
    unittest.main()
