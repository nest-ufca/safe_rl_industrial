"""Testes de conservação, janelas e integração do modelo com tempo explícito."""
import os
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from avaliar_atrasos_local import evaluate
from metricas_tti import packet_metrics
from plotar_atrasos_sbrt import calculate_episode, collect_metrics

from agents.common import _available_bits
from agents.marl_safe import MARLSafe
from associations.industrial import IndustrialAssociation
from channels.quadriga import QuadrigaChannels
from channels.simple import SimpleChannel
from mobilities.simple import SimpleMobility
from sixg_radio_mgmt import MARLCommEnv
from sixg_radio_mgmt.sixg_radio_mgmt.timed_ues import (
    DELIVERED,
    EXPIRED,
    OVERFLOW,
    PENDING,
    PacketQueue,
    TimedUEs,
)
from traffics.industrial import IndustrialTraffic

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load(
    (ROOT / "env_config/industrial.yml").read_text(encoding="utf-8")
)


def terminal(strict=True, buf=1024, max_age=100):
    req = {
        s: dict(
            number_ues=1, packet_bytes=40, strict_deadline=strict, latency=1
        )
        for s in ("embb", "urllc", "mmtc")
    }
    return TimedUEs(3, 250, dict(buffer_bytes=buf, max_age_ms=max_age), req)


def tick(u, rate, capacity):
    # Um recurso com 4 kHz por UE. A eficiência numérica equivale aos bits em 250 µs.
    return u.step(
        np.eye(3)[None],
        np.array([0.0, rate, 0.0]),
        np.full((1, 3, 3), float(capacity)),
        np.array([12000]),
        np.array([3]),
    )


def snapshot(u, rows):
    return dict(
        u.export(),
        pkt_incoming=np.stack([r["pkt_incoming"] for r in rows]),
        slice_ue_assoc=np.tile(np.eye(3)[None], (len(rows), 1, 1)),
    )


class PacketTrafficTests(unittest.TestCase):
    @staticmethod
    def samples(
        seed,
        steps,
        model="poisson_packets",
        tti_us=250,
        trace=None,
        background=None,
        **params,
    ):
        cfg = {s: v.copy() for s, v in CONFIG["slices"]["slice_req"].items()}
        cfg["urllc"].update(arrival_model=model, **params)
        for name, options in (background or {}).items():
            cfg[name].update(options)
        rng = np.random.default_rng(seed)
        source = IndustrialTraffic(
            100, rng=rng, tti_us=tti_us, urllc_trace_bps=trace
        )
        assoc = np.zeros((3, 100))
        return np.stack([source.step(assoc, cfg, t, 0) for t in range(steps)])

    def test_same_seed_and_paired_background(self):
        a = self.samples(15, 100)
        b = self.samples(15, 100, model="poisson_mbps")
        np.testing.assert_array_equal(a, self.samples(15, 100))
        np.testing.assert_array_equal(a[:, :30], b[:, :30])
        np.testing.assert_array_equal(a[:, 70:], b[:, 70:])
        self.assertFalse(np.array_equal(a[:, 30:70], b[:, 30:70]))
        self.assertFalse(
            np.array_equal(a[:, 30:70], self.samples(16, 100)[:, 30:70])
        )
        self.assertTrue((b[:, 30:70] % 1e6 == 0).all())

    def test_distribution_and_configurable_units(self):
        for size, rate, us in [(40, 5, 250), (80, 2.5, 500), (64, 0, 125)]:
            traffic = self.samples(
                25,
                2000,
                packet_bytes=size,
                offered_mbps=rate,
                ue_throughput=17,
                tti_us=us,
            )
            counts = traffic[:, 30:70] * us / (8 * size * 1e6)
            np.testing.assert_array_equal(counts, np.round(counts))
            expected = rate * us / (8 * size)
            self.assertAlmostEqual(counts.mean(), expected, delta=0.04)
            self.assertAlmostEqual(counts.var(), expected, delta=0.12)
            self.assertAlmostEqual(
                np.mean(counts == 0), np.exp(-expected), delta=0.005
            )
            if rate == 0:
                self.assertFalse(counts.any())

    def test_explicit_trace_overrides_sampling(self):
        trace = np.tile(np.arange(40) * 1234.0, (5, 1))
        got = self.samples(10, 5, trace=trace)
        np.testing.assert_array_equal(got[:, 30:70], trace)

    def test_invalid_configuration(self):
        for invalid in [
            dict(tti_us=None),
            dict(tti_us=0),
            dict(packet_bytes=0),
            dict(packet_bytes=1.5),
            dict(offered_mbps=-1),
            dict(model="typo"),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.samples(71, 1, **invalid)

    def test_integer_packets_reach_queue_unchanged(self):
        cfg = {s: v.copy() for s, v in CONFIG["slices"]["slice_req"].items()}
        cfg["urllc"]["arrival_model"] = "poisson_packets"
        users = TimedUEs(100, 250, CONFIG["ues"], cfg)
        alloc = np.eye(100)[None]
        for bps in self.samples(15, 100):
            hist = users.step(alloc, bps, alloc * 8, [100e6], [100])
            np.testing.assert_array_equal(
                hist["pkt_incoming"], bps * 250 / (1e6 * users.pkt_sizes)
            )
            self.assertFalse(hist["source_residual_bits"].any())

    def test_embb_and_mmtc_statistics(self):
        values = self.samples(25, 4000)
        for sl, size, lam, prob, tol in (
            (
                slice(0, 30),
                1250,
                CONFIG["slices"]["slice_req"]["embb"]["offered_mbps"] / 40,
                1.0,
                0.012,
            ),
            (slice(70, 100), 64, 0.048828125, 0.5, 0.0025),
        ):
            counts = values[:, sl] * 250 / (8 * size * 1e6)
            np.testing.assert_array_equal(counts, np.round(counts))
            self.assertAlmostEqual(counts.mean(), prob * lam, delta=tol)
            self.assertAlmostEqual(
                counts.var(),
                prob * lam + prob * (1 - prob) * lam**2,
                delta=tol,
            )
            self.assertAlmostEqual(
                np.mean(counts > 0), prob * (1 - np.exp(-lam)), delta=tol
            )

    def test_background_modes_are_paired(self):
        a = self.samples(15, 100)
        for name, indices in [
            ("embb", slice(0, 30)),
            ("mmtc", slice(70, 100)),
        ]:
            b = self.samples(
                15, 100, background={name: dict(arrival_model="poisson_mbps")}
            )
            changed = np.zeros(100, dtype=bool)
            changed[indices] = True
            np.testing.assert_array_equal(a[:, ~changed], b[:, ~changed])
            self.assertFalse(np.array_equal(a[:, changed], b[:, changed]))
            self.assertTrue((b[:, changed] % 1e6 == 0).all())
            with self.assertRaises(ValueError):
                self.samples(
                    15, 1, background={name: dict(arrival_model="periodic")}
                )

    def test_mmtc_probability(self):
        def draw(p):
            req = deepcopy(CONFIG["slices"]["slice_req"])
            req["mmtc"]["active_probability"] = p
            flow = IndustrialTraffic(
                100, tti_us=250, rng=np.random.default_rng(49)
            )
            active, rates = [], []
            for t in range(500):
                rates.append(flow.step(np.zeros((3, 100)), req, t, 0)[70:])
                active.append(flow.last_mmtc_active)
            return np.array(active), np.array(rates)

        mask, rates = draw(0.5)
        self.assertAlmostEqual(mask.mean(), 0.5, delta=0.02)
        always, full = draw(1)
        self.assertTrue(always.all())
        np.testing.assert_array_equal(rates, full * mask)
        self.assertTrue((full == 0).any())
        self.assertTrue((full > 0).any())
        off, empty = draw(0)
        self.assertFalse(off.any() or empty.any())
        for p in (-0.01, 1.1):
            with self.assertRaises(ValueError):
                draw(p)

    def test_periodic_phases_and_background(self):
        a = self.samples(15, 24)
        for phases in (None, [20, 10, 5, 5], [40, 0, 0, 0]):
            b = self.samples(15, 24, model="periodic", phase_counts=phases)
            np.testing.assert_array_equal(a[:, :30], b[:, :30])
            np.testing.assert_array_equal(a[:, 70:], b[:, 70:])
            cycles = b[:, 30:70].reshape(6, 4, 40) / 1.28e6
            np.testing.assert_array_equal(cycles.sum(axis=1), np.ones((6, 40)))
            np.testing.assert_array_equal(
                cycles.sum(axis=2), np.tile(phases or [10] * 4, (6, 1))
            )
            np.testing.assert_array_equal(cycles[0], cycles[-1])
            self.assertAlmostEqual(b[:, 30:70].mean(), 320000)

    def test_bad_period_or_phases(self):
        for kw in (
            dict(period_us=610),
            dict(period_us=0),
            dict(phase_counts=[40]),
            dict(phase_counts=[5] * 4),
            dict(phase_counts=[21, 10, 10, -1]),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.samples(7, 1, model="periodic", **kw)


class QueueTests(unittest.TestCase):
    def test_rate_residual_and_service(self):
        u = terminal()
        r = tick(u, 5e6, 0)
        self.assertEqual(r["source_bits"][1], 1250)
        self.assertEqual(r["pkt_incoming"][1], 3)
        self.assertEqual(r["source_residual_bits"][1], 290)
        self.assertEqual(r["buffer_latencies"][1], 0.25)
        rows = [r] + [tick(u, 5e6, 1250) for _ in range(999)]
        self.assertEqual(sum(x["pkt_incoming"][1] for x in rows), 3906)
        self.assertEqual(u.residual[1], 80)
        self.assertAlmostEqual(rows[-1]["capacity_bits"][1], 1250)

    def test_partial_no_credit(self):
        u = terminal()
        tick(u, 0, 1000)
        a = tick(u, 1.28e6, 160)
        b = tick(u, 0, 160)
        self.assertEqual(a["pkt_effective_thr"][1], 0)
        self.assertEqual(a["buffer_bits"][1], 160)
        self.assertEqual(b["pkt_effective_thr"][1], 1)
        self.assertEqual(b["buffer_bits"][1], 0)
        self.assertEqual(u.events, [(1, 1, 3, DELIVERED, 1)])

    def test_deadline_boundary(self):
        for strict, k, failed in [
            (True, 3, 0),
            (True, 4, 1),
            (False, 4, 0),
            (False, 5, 1),
        ]:
            u = terminal(strict)
            rows = [
                tick(u, 1.28e6 if j == 0 else 0, 320 if j == k - 1 else 0)
                for j in range(k)
            ]
            m = packet_metrics(snapshot(u, rows))
            self.assertEqual(m["urllc_elegiveis"], 1)
            self.assertEqual(m["urllc_falhas"], failed)
            self.assertEqual(m["urllc_tempo_entrega_ms"], 0.25 * k)
            self.assertIsNone(m["mmtc_falhas_pct"])

    def test_eligible_pending_and_censor(self):
        u = terminal()
        rows = [tick(u, 1.28e6, 0) for _ in range(4)]
        m = packet_metrics(snapshot(u, rows))
        self.assertEqual(m["urllc_falhas"], 2)
        self.assertEqual(m["urllc_pendentes"], 4)
        self.assertEqual(m["urllc_censuradas"], 2)
        self.assertEqual(m["urllc_falhas_pct"], 100)
        self.assertFalse(u.events)
        self.assertTrue(
            (u.export()["packet_events"]["status"] == PENDING).all()
        )

    def test_overflow_expiration_and_partial(self):
        u = terminal(buf=40, max_age=2)
        rows = [tick(u, 2.56e6, 160)] + [tick(u, 0, 0) for _ in range(7)]
        res = packet_metrics(snapshot(u, rows))
        self.assertEqual(res["urllc_falhas"], 2)
        self.assertEqual(res["urllc_overflow"], 1)
        self.assertEqual(res["urllc_expiradas"], 1)
        self.assertEqual(rows[-1]["expired_partial_bits"][1], 160)
        self.assertEqual(tick(u, 1.28e6, 160)["pending_pkts"][1], 1)

    def test_grouped_fifo_against_individual_fifo(self):
        rng = np.random.default_rng(71)
        events = []
        q = PacketQueue(0, 320, 1450, 5, events)
        ref = deque()
        for t in range(500):
            n = int(rng.integers(0, 6))
            c = int(rng.integers(0, 1000)) if t % 17 > 6 else 0
            overflow = 0
            for _ in range(n):
                if sum(b for _, b in ref) + 320 <= 1450:
                    ref.append([t, 320])
                else:
                    overflow += 1
            left = c
            sent = 0
            while left and ref:
                v = min(left, ref[0][1])
                ref[0][1] -= v
                left -= v
                if ref[0][1] == 0:
                    ref.popleft()
                    sent += 1
            expired = wasted = 0
            while ref and t + 1 - ref[0][0] >= 5:
                wasted += 320 - ref.popleft()[1]
                expired += 1
            result = q.advance(t, n, c)
            self.assertEqual(
                result[:6],
                (
                    sent,
                    c - left,
                    overflow,
                    expired,
                    wasted,
                    sum(b for _, b in ref),
                ),
            )
            self.assertEqual(result[-1], len(ref))
            self.assertAlmostEqual(
                result[6], np.mean([t + 1 - a for a, _ in ref]) if ref else 0
            )
        self.assertEqual(
            {e[3] for e in events}, {OVERFLOW, EXPIRED, DELIVERED}
        )

    def test_configuration_guard(self):
        c = QuadrigaChannels(100, 1, np.array([100]))
        c.sample_us = 250
        c.episode_channels = np.empty((1, 1, 1, 1, 1001))
        c.validate_sampling(250, 1000)
        with self.assertRaises(ValueError):
            c.validate_sampling(1000, 1000)
        with self.assertRaises(ValueError):
            c.validate_sampling(250, 1002)
        with self.assertRaises(ValueError):
            terminal(buf=39)

    def test_poisson_packetizer_conserves_source_across_1000_steps(self):
        cfg = CONFIG["slices"]["slice_req"]
        users = TimedUEs(100, 250, CONFIG["ues"], cfg)
        traffic = IndustrialTraffic(
            100,
            tti_us=CONFIG["simulation"]["tti_us"],
            rng=np.random.default_rng(24),
        )
        src = np.zeros(100)
        admitted = np.zeros(100)
        alloc = np.eye(100)[None]
        for t in range(1000):
            rate = traffic.step(np.zeros((3, 100)), cfg, t, 0)
            row = users.step(alloc, rate, alloc * 6, [100e6], [100])
            src += rate * 0.00025
            admitted += row["pkt_incoming"] * users.pkt_sizes
        np.testing.assert_allclose(src, admitted + users.residual, atol=1e-8)
        self.assertTrue(np.all(users.residual < users.pkt_sizes))
        self.assertEqual(users.step_index * users.tti_us, 250000)

    def test_pf_and_mt_convert_to_bits(self):
        env = SimpleNamespace(tti_us=250, bandwidths=[100e6])
        obs = dict(
            spectral_efficiencies=np.ones((1, 2, 100)),
            buffer_bits=np.array([125.0, 600.0]),
        )
        np.testing.assert_allclose(
            _available_bits(env, obs, np.arange(2), 2, 100), [125, 250]
        )


def make_env(channel):
    env = MARLCommEnv(
        ChannelClass=channel,
        TrafficClass=IndustrialTraffic,
        AssociationClass=IndustrialAssociation,
        MobilityClass=SimpleMobility,
        root_path=str(ROOT),
        config_file="industrial",
        save_hist=False,
        initial_episode_number=70,
        max_episode_number=80,
    )
    comm = env.comm_env
    agent = MARLSafe(env, 100, 3, 1, comm.num_available_rbs, rotate_rr=True)
    env.set_agent_functions(
        agent.obs_space_format,
        agent.action_format,
        agent.calculate_reward,
        agent.get_obs_space(),
        agent.get_action_space(),
    )
    return env, agent


class DummyPolicy:
    """Apenas para verificar o avaliador, sem treinar nem ler checkpoint."""

    def __init__(self, space, out):
        self.action_space_struct = space
        self.out = out

    def compute_single_action(self, obs, explore=False):
        return self.out, [], {}


class IntegrationTests(unittest.TestCase):
    def exercise(self, channel, n):
        env, agent = make_env(channel)
        comm = env.comm_env
        comm.max_number_steps = n
        obs, _ = env.reset(seed=15, options={"initial_episode": 70})
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(comm.tti_us, 250)
        self.assertEqual(
            comm.bandwidths[0], CONFIG["basestations"]["bandwidths"][0]
        )
        np.testing.assert_array_equal(
            comm.pkt_sizes, np.repeat([10000, 320, 512], [30, 40, 30])
        )
        for t in range(n):
            action = dict(
                player_0=np.array([-0.4, -0.2, -0.4]),
                player_1=t % 3,
                player_2=(t + 1) % 3,
                player_3=(t + 2) % 3,
            )
            obs, reward, done, _, _ = env.step(action)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(np.isfinite(list(reward.values())).all())
            self.assertEqual(done["__all__"], t == n - 1)
            history = comm.metrics_hist.metrics_hist
            cap = history["capacity_bits"][-1]
            self.assertAlmostEqual(
                obs["player_0"][10] * 50, cap[30:70].mean() / 250
            )
            if channel is SimpleChannel:
                self.assertAlmostEqual(
                    cap.sum(),
                    float(comm.bandwidths[0]) * 10 * comm.tti_us / 1e6,
                )
        h = comm.metrics_hist.metrics_hist

        def get(k):
            return np.stack(h[k])

        np.testing.assert_array_equal(
            np.cumsum(
                get("pkt_incoming")
                - get("pkt_effective_thr")
                - get("dropped_pkts"),
                0,
            ),
            get("pending_pkts"),
        )
        np.testing.assert_allclose(
            np.cumsum(get("source_bits"), 0),
            np.cumsum(get("pkt_incoming"), 0) * comm.pkt_sizes
            + get("source_residual_bits"),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.cumsum(
                get("pkt_incoming") * comm.pkt_sizes
                - get("served_bits")
                - get("dropped_pkts") * comm.pkt_sizes
                + get("expired_partial_bits"),
                0,
            ),
            get("buffer_bits"),
            atol=1e-7,
        )
        self.assertTrue(
            np.all(get("served_bits") <= get("capacity_bits") + 1e-8)
        )
        raw = comm.export_history()
        for name in ("embb", "urllc", "mmtc"):
            self.assertEqual(
                raw[f"{name}_arrival_model"],
                CONFIG["slices"]["slice_req"][name].get(
                    "arrival_model", "poisson_mbps"
                ),
            )
        self.assertFalse(get("source_residual_bits").any())
        m = packet_metrics(
            dict(
                raw,
                pkt_incoming=get("pkt_incoming"),
                slice_ue_assoc=get("slice_ue_assoc"),
            )
        )
        self.assertEqual(
            m["urllc_elegiveis"], get("pkt_incoming")[:-2, 30:70].sum()
        )
        with TemporaryDirectory() as tmp:
            comm.metrics_hist.root_path = tmp
            comm.metrics_hist.save("check", "agent", 70, extra=raw)
            file = Path(tmp) / "hist/check/agent/ep_70.npz"
            metrics = calculate_episode(file, CONFIG)[0]
            self.assertEqual(metrics["urllc_falhas"], m["urllc_falhas"])
            read = comm.metrics_hist.read(tmp, "check", "agent", 70)
            np.testing.assert_array_equal(
                read["packet_events"], raw["packet_events"]
            )
        if channel is SimpleChannel:
            env.reset(seed=15, options={"initial_episode": 70})
            self.assertEqual(len(agent.last_unformatted_obs), 1)
            self.assertFalse(comm.ues.residual.any())
            self.assertEqual(comm.ues.step_index, 0)
            self.assertFalse(comm.ues.events)
        env.close()

    def test_environment(self):
        self.exercise(SimpleChannel, 40)

    @unittest.skipUnless(
        os.environ.get("TESTE_CANAL_71") == "1", "Teste real opcional"
    )
    def test_actual_channel(self):
        self.exercise(QuadrigaChannels, 12)

    def test_periodic_evaluation_and_history(self):
        cfg = deepcopy(CONFIG)
        urllc = cfg["slices"]["slice_req"]["urllc"]
        urllc.update(
            arrival_model="periodic",
            period_us=1000,
            phase_counts=[20, 10, 5, 5],
        )
        spaces = MARLSafe.get_action_space()
        policies = {
            "inter_slice_sched": DummyPolicy(
                spaces["player_0"], np.array([-0.4, -0.2, -0.4])
            ),
            "intra_slice_sched": DummyPolicy(spaces["player_1"], 0),
        }
        with TemporaryDirectory() as tmp, patch(
            "avaliar_atrasos_local.ROOT", Path(tmp)
        ):
            root = Path(tmp)
            (root / "env_config").mkdir()
            (root / "env_config/industrial.yml").write_text(
                yaml.safe_dump(cfg), encoding="utf-8"
            )
            evaluate(
                policies,
                70,
                15,
                1,
                12,
                root,
                rotate_rr=True,
                channel_class=SimpleChannel,
            )
            data = root / "sim_71.npz"
            with np.load(data, allow_pickle=False) as saved:
                actual = saved["pkt_incoming"][:, 30:70]
                np.testing.assert_array_equal(
                    actual.sum(axis=1), np.tile([20, 10, 5, 5], 3)
                )
                np.testing.assert_array_equal(
                    actual.sum(axis=0), np.full(40, 3)
                )
            calculate_episode(data, cfg)
            urllc["phase_counts"] = [40, 0, 0, 0]
            with self.assertRaisesRegex(ValueError, "fases"):
                calculate_episode(data, cfg)

    def test_evaluation_and_csv_reader(self):
        spaces = MARLSafe.get_action_space()
        policies = {
            "inter_slice_sched": DummyPolicy(
                spaces["player_0"], np.array([-0.4, -0.2, -0.4])
            ),
            "intra_slice_sched": DummyPolicy(spaces["player_1"], 0),
        }
        with TemporaryDirectory() as tmp:
            row = evaluate(
                policies,
                70,
                15,
                0,
                12,
                Path(tmp),
                rotate_rr=True,
                channel_class=SimpleChannel,
            )
            summary, _ = collect_metrics(
                {0: {"sim_71.npz": Path(tmp) / "sim_71.npz"}}, CONFIG
            )
            for name in ("embb", "urllc", "mmtc"):
                mismatched = deepcopy(CONFIG)
                mismatched["slices"]["slice_req"][name][
                    "arrival_model"
                ] = "poisson_mbps"
                with self.assertRaisesRegex(ValueError, name):
                    calculate_episode(Path(tmp) / "sim_71.npz", mismatched)
            mismatch = deepcopy(CONFIG)
            mismatch["slices"]["slice_req"]["embb"]["offered_mbps"] = 10
            with self.assertRaisesRegex(ValueError, "Oferta"):
                calculate_episode(Path(tmp) / "sim_71.npz", mismatch)
            self.assertAlmostEqual(
                row["metrics"]["global_mbps"], summary[0]["vazao_global_mbps"]
            )
            self.assertEqual(
                row["metrics"]["urllc_falhas"], summary[0]["urllc_falhas"]
            )
            self.assertAlmostEqual(
                row["metrics"]["urllc_atraso_medio_ms"],
                summary[0]["latencia_urllc_ms"],
            )


if __name__ == "__main__":
    unittest.main()
