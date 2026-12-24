import unittest
from types import SimpleNamespace

import numpy as np

from agents.common import _available_bits
from agents.marl_safe import MARLSafe
from sixg_radio_mgmt import MARLCommEnv


class ObservationTest(unittest.TestCase):
    def test_carry_measurement_and_reset(self):
        env = object.__new__(MARLCommEnv)
        env.comm_env = SimpleNamespace(
            step_number=0,
            tti_us=250,
            bandwidths=[3e6],
            slice_req={
                k: dict(number_ues=1, ue_throughput=1, latency=1)
                for k in ("embb", "urllc", "mmtc")
            },
        )
        a = MARLSafe(env, 3, 3, 1, np.array([3]), rotate_rr=True)
        data = dict(
            slice_ue_assoc=np.eye(3),
            sched_decision=np.zeros((1, 3, 3)),
            spectral_efficiencies=np.ones((1, 3, 3)),
            pkt_throughputs=np.zeros(3),
            served_bits=np.zeros(3),
            capacity_bits=np.zeros(3),
            buffer_bits=np.full(3, 5000.0),
            buffer_latencies=np.zeros(3),
            buffer_occupancies=np.ones(3),
        )
        a.obs_space_format(data)
        env.comm_env.step_number = 1
        data["sched_decision"] = np.array([[[1, 1, 0], [0, 0, 1], [0, 0, 0]]])
        data["spectral_efficiencies"] = np.array(
            [[[4.0, 6.0, 0], [0, 0, 2.0], [0, 0, 0]]]
        )
        a.obs_space_format(data)
        np.testing.assert_allclose(a.last_measured_se, [5, 2, 1])
        env.comm_env.step_number = 2
        data["sched_decision"] = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 1]]])
        data["spectral_efficiencies"] = np.array(
            [[[0.0, 0, 0], [0, 0, 0], [0, 2, 4]]]
        )
        a.obs_space_format(data)
        np.testing.assert_allclose(a.last_measured_se, [5, 0, 3])
        np.testing.assert_allclose(
            a.last_unformatted_obs[1]["last_measured_se"], [5, 2, 1]
        )
        np.testing.assert_allclose(
            _available_bits(
                env.comm_env, a.last_unformatted_obs[0], np.arange(3), 3, 3
            ),
            [1250, 0, 750],
        )
        self.assertNotIn("last_measured_se", data)
        env.comm_env.step_number = 0
        data["sched_decision"].fill(0)
        a.obs_space_format(data)
        np.testing.assert_allclose(a.last_measured_se, 1)


if __name__ == "__main__":
    unittest.main()
