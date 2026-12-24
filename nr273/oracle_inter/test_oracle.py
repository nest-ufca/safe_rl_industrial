"""Referência escalar independente e casos de fronteira. Execute com unittest."""
import unittest
from fractions import Fraction

import numpy as np

from channels import nr_mcs

from .model import SCALE, Oracle, State, rate_floor, select, snapshot


def reference(snr, state, counts, cursor, goals):
    """Enumera novamente. Aplica RR recurso a recurso e MCS em cada alocação."""
    n, b = snr.shape
    targets = [round(g * 10000 * count) for g, count in zip(goals, counts)]
    best = None
    all_ok, urllc_ok = 0, 0
    for e in range(b + 1):
        for u in range(b + 1 - e):
            quotas = [e, u, b - e - u]
            r = np.zeros(n, dtype=int)
            group = np.repeat(np.arange(3), counts)
            for j, quota in enumerate(quotas):
                for k in range(quota):
                    r[sum(counts[:j]) + (cursor[j] + k) % counts[j]] += 1
            ids = np.repeat(np.arange(n), r)
            mcs = nr_mcs.choose(snr[ids, np.arange(b)], ids, n, 640, 0.1)
            amounts = np.rint(nr_mcs.efficiency(mcs) * r * 10000).astype(int)
            cap, due, misses = [0] * 3, [0] * 3, [0] * 3
            delivered, used = 0, 0
            for i in range(n):
                s = group[i]
                left = int(amounts[i])
                cap[s] += left
                for p in range(state.pending[i]):
                    size = int(state.size[i])
                    remaining = size - (int(state.partial[i]) if p == 0 else 0)
                    take = min(remaining, left)
                    used += take
                    left -= take
                    if take == remaining:
                        delivered += size
                    if state.late[i] <= p < state.late[i] + state.due[i]:
                        due[s] += 1
                        misses[s] += int(take != remaining)
            deficit_e, deficit_u = [
                max(0, target - c) for target, c in zip(targets, cap)
            ]
            rest = (
                Fraction(deficit_e, max(1, targets[0]))
                + Fraction(misses[0], max(1, due[0]))
                + Fraction(misses[2], max(1, due[2]))
            )
            protected = misses[1] == 0 and deficit_u == 0
            urllc_ok += int(protected)
            all_ok += int(protected and rest == 0)
            rank = (misses[1], deficit_u, rest, -delivered, -used)
            if best is None or rank < best:
                best = rank
                winner = quotas, r, cap, due, misses, delivered, used
    return winner, all_ok, urllc_ok


class Tests(unittest.TestCase):
    def decide(
        self,
        caps,
        delivered,
        losses,
        due=(0, 0, 0),
        floors=(100, 100),
        used=None,
    ):
        good = np.asarray(delivered, dtype=np.int64)[:, None]
        used = good if used is None else np.asarray(used)[:, None]
        return select(
            np.array(caps), good, used, np.array(losses), due, floors
        )

    def test_feasible_maximizes_completed_packets(self):
        self.assertEqual(
            self.decide(
                [[99, 150, 0], [100, 100, 0], [110, 125, 0]],
                [700, 200, 100],
                [[0, 0, 0]] * 3,
                used=[900, 90, 150],
            ),
            (1, 2, 3),
        )

    def test_keep_urllc_and_minimize_relative_deficits(self):
        # Sacrificar URLLC daria mais vazão. Entre as duas opções restantes,
        # perder 1/10 dos pacotes de eMBB é preferível a perder 1/2 dos de mMTC.
        self.assertEqual(
            self.decide(
                [[100, 150, 0], [100, 100, 0], [100, 110, 0]],
                [900, 200, 300],
                [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
                (10, 1, 2),
            ),
            (1, 0, 2),
        )

    def test_no_urllc_solution_protect_deadlines_then_rate(self):
        self.assertEqual(
            self.decide(
                [[100, 120, 0], [100, 80, 0], [50, 90, 0]],
                [900, 300, 100],
                [[0, 1, 0], [0, 0, 0], [0, 0, 0]],
                (0, 1, 0),
            ),
            (2, 0, 0),
        )

    def test_zero_targets_and_partial_tiebreak(self):
        self.assertEqual(
            self.decide(
                [[0, 0, 0]] * 2,
                [0, 0],
                [[0, 0, 0]] * 2,
                floors=(0, 0),
                used=[0, 5],
            ),
            (1, 2, 2),
        )

    def test_all_resources_and_no_signal(self):
        o = Oracle([30, 40, 30], 100, 12.5, 5)
        self.assertEqual(len(o.quotas), 5151)
        self.assertEqual(len(np.unique(o.quotas, axis=0)), 5151)
        self.assertTrue((o.quotas.sum(1) == 100).all())
        z = np.zeros(100, dtype=int)
        dec = o.solve(
            np.zeros((100, 100)), State(z, z, z + 12800, z, z), [1, 2, 3]
        )
        self.assertTrue(dec.outage_global and dec.outage_urllc)
        self.assertEqual(dec.delivered.sum(), 0)
        self.assertEqual(dec.missed.sum(), 0)

    def test_deadlines_and_partial_fifo(self):
        from sixg_radio_mgmt.sixg_radio_mgmt.timed_ues import TimedUEs

        req = {
            key: dict(
                number_ues=1,
                packet_bytes=40,
                latency=1,
                strict_deadline=(key == "urllc"),
            )
            for key in ("embb", "urllc", "mmtc")
        }
        q = TimedUEs(3, 250, dict(buffer_bytes=10000, max_age_ms=100), req)
        for queue in q.buffers:
            queue.advance(0, 2, 100.5)
            queue.advance(1, 3, 0)
        q.step_index = 2
        s = snapshot(q, np.array([1, 1, 1]))
        np.testing.assert_array_equal(s.due, [0, 2, 0])
        np.testing.assert_array_equal(s.partial, [4020] * 3)
        q.step_index = 3
        s = snapshot(q, np.zeros(3, dtype=int))
        np.testing.assert_array_equal(s.late, [0, 2, 0])
        np.testing.assert_array_equal(s.due, [2, 3, 2])
        self.assertEqual(q.buffers[1].pending, 5)
        with self.assertRaises(ValueError):
            snapshot(q, np.array([0, 0, 1000]))

    def test_integrated_full_outage(self):
        # Canal nulo para exercitar ambas as inviabilidades e a censura final.
        from pathlib import Path

        import yaml

        from channels.quadriga import QuadrigaChannels

        from .avaliar import episode

        cfg = yaml.safe_load(
            Path("env_config/industrial_sionna.yml").read_text(encoding="utf8")
        )
        ch = QuadrigaChannels(100, 1, np.array([100]))
        ch.configure_radio(cfg["basestations"], cfg["radio"])
        ch.sample_us, ch.trace_bandwidth_hz, ch.trace_carrier_hz = (
            250,
            1e8,
            6e9,
        )
        ch.trace_power_dbm, ch.trace_width_field_hz = 20, 1e6
        ch.episode_channels = np.zeros((1, 4, 100, 100, 6), dtype=np.complex64)
        data, metrics = episode(ch, cfg, 71, 15, 6, 12.5)
        self.assertEqual(metrics["outage_global_ttis"], 6)
        self.assertEqual(metrics["outage_urllc_ttis"], 6)
        self.assertEqual(metrics["urllc_falhas_pct"], 100)
        self.assertEqual(metrics["global_mbps"], 0)
        self.assertTrue(metrics["urllc_elegiveis"] > 0)
        self.assertIsNone(metrics["mmtc_falhas_pct"])
        self.assertIsNone(metrics["embb_falhas_pct"])
        np.testing.assert_array_equal(
            data["missed_pkts"][2:, 1], data["pkt_incoming"][:-2, 30:70].sum(1)
        )
        self.assertEqual(data["missed_pkts"][:2].sum(), 0)

    def test_recoverable_packets_before_deficit(self):
        # Sem solução URLLC, salvar um pacote a mais tem precedência sobre a meta de taxa.
        self.assertEqual(
            self.decide(
                [[100, 100, 0], [0, 20, 0]],
                [200, 100],
                [[0, 2, 0], [0, 1, 0]],
                (0, 2, 0),
            ),
            (1, 0, 0),
        )

    def test_validation(self):
        self.assertEqual(rate_floor(12.5, 30), 3750000)
        for v in (-1, 0.000001, float("inf")):
            with self.assertRaises(ValueError):
                rate_floor(v, 30)
        with self.assertRaises(ValueError):
            Oracle([1, 0, 2], 6, 1, 1)

    def test_every_triple_against_scalar_reference(self):
        rng = np.random.default_rng(81)
        for i in range(24):
            counts = [2, 3, 2]
            n, b = sum(counts), 8
            goals = [
                float(rng.choice([0, 1.25, 5, 12])),
                float(rng.choice([0, 2, 5])),
            ]
            o = Oracle(counts, b, *goals)
            snr = 10 ** rng.uniform(-1, 4, (n, b))
            if i % 4 == 0:
                snr.fill(1e5)
            cursor = rng.integers(0, counts)
            pending = rng.integers(0, 6, n)
            size = np.repeat([512, 320, 512], counts) * SCALE
            partial = rng.integers(0, size) * (pending > 0)
            late = rng.integers(0, pending + 1)
            due = rng.integers(0, pending - late + 1)
            state = State(pending, partial, size, late, due)
            ans = o.solve(snr, state, cursor)
            (
                (quotas, r, cap, due, misses, delivered, used),
                all_ok,
                u_ok,
            ) = reference(snr, state, counts, cursor, goals)
            for got, want in [
                (ans.quotas, quotas),
                (ans.per_ue, r),
                (ans.capacity, cap),
                (ans.due, due),
                (ans.missed, misses),
            ]:
                np.testing.assert_array_equal(got, want)
            self.assertEqual(
                (ans.delivered.sum(), ans.served.sum()), (delivered, used)
            )
            self.assertEqual(
                (ans.feasible, ans.feasible_urllc), (all_ok, u_ok)
            )


if __name__ == "__main__":
    unittest.main()
