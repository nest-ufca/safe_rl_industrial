"""Regressão da rotação intra-slice. Use python -m unittest test_rr_rotation."""
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from agents.common import max_throughput, proportional_fairness, round_robin
from agents.marl_safe import MARLSafe
from sixg_radio_mgmt import MARLCommEnv


class RoundRobinTest(unittest.TestCase):
    def setUp(self):
        self.cursor = np.zeros(3, dtype=int)
        self.obs = deque(
            [
                dict(
                    buffer_occupancies=np.zeros(40),
                    spectral_efficiencies=np.zeros((1, 40, 100)),
                    pkt_effective_thr=np.zeros(40),
                )
            ]
        )

    def allocate(self, n, quota, index=0, fixed=False):
        budgets = np.zeros(3, dtype=int)
        budgets[index] = quota
        return round_robin(
            np.array([]),
            index,
            budgets,
            np.arange(n),
            self.obs,
            distribute_rbs=False,
            account_buffer=False,
            rr_cursor=None if fixed else self.cursor,
        )

    def test_cycle_urllc_and_legacy(self):
        served = np.array([self.allocate(40, 37) for _ in range(40)])
        self.assertTrue((served.sum(1) == 37).all())
        self.assertTrue((served.sum(0) == 37).all())
        self.assertTrue((served[1, -3:] == 1).all())
        expected = np.r_[np.ones(37), np.zeros(3)]
        for _ in range(2):
            np.testing.assert_array_equal(
                self.allocate(40, 37, fixed=True), expected
            )

    def test_independent_slices_and_wraparound(self):
        np.testing.assert_array_equal(self.allocate(3, 2), [1, 1, 0])
        np.testing.assert_array_equal(self.allocate(3, 0), [0, 0, 0])
        np.testing.assert_array_equal(self.allocate(3, 6), [2, 2, 2])
        np.testing.assert_array_equal(self.allocate(3, 1, 1), [1, 0, 0])
        np.testing.assert_array_equal(self.allocate(3, 5), [2, 1, 2])
        np.testing.assert_array_equal(self.cursor, [1, 1, 0])
        np.testing.assert_array_equal(
            np.stack([self.allocate(30, 1, 2) for _ in range(30)]), np.eye(30)
        )

    def test_pf_and_mt_fallback_only(self):
        env = SimpleNamespace(
            comm_env=SimpleNamespace(
                bandwidths=[100_000_000],
                ues=SimpleNamespace(
                    max_buffer_pkts=np.full(40, 1024),
                    pkt_sizes=np.full(40, 65536),
                ),
            )
        )

        def allocation(fn):
            return fn(
                np.zeros((1, 40, 100)),
                0,
                np.array([1]),
                np.arange(40),
                env,
                self.obs,
                np.array([100]),
                rr_cursor=self.cursor,
            )[0].sum(1)

        for k, fn in enumerate((proportional_fairness, max_throughput)):
            np.testing.assert_array_equal(allocation(fn), np.eye(40)[k])
        self.obs[0]["buffer_occupancies"][7] = 1
        self.obs[0]["spectral_efficiencies"][0, 7] = 1
        for fn in (proportional_fairness, max_throughput):
            np.testing.assert_array_equal(allocation(fn), np.eye(40)[7])
        np.testing.assert_array_equal(self.cursor, [2, 0, 0])

    def test_episode_reset(self):
        env = object.__new__(MARLCommEnv)
        env.comm_env = SimpleNamespace(
            step_number=0,
            slice_req={
                k: dict(number_ues=1, ue_throughput=1, latency=1)
                for k in ("embb", "urllc", "mmtc")
            },
        )
        agent = MARLSafe(env, 3, 3, 1, np.array([3]), rotate_rr=True)
        obs = dict(
            slice_ue_assoc=np.eye(3),
            sched_decision=np.zeros((1, 3, 3)),
            spectral_efficiencies=np.ones((1, 3, 3)),
            pkt_throughputs=np.zeros(3),
            buffer_latencies=np.zeros(3),
            buffer_occupancies=np.zeros(3),
        )
        agent.rr_cursor[:] = [1, 2, 3]
        env.comm_env.step_number = 1
        agent.obs_space_format(obs)
        np.testing.assert_array_equal(agent.rr_cursor, [1, 2, 3])
        env.comm_env.step_number = 0
        agent.obs_space_format(obs)
        np.testing.assert_array_equal(agent.rr_cursor, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
