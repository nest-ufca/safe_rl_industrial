from collections import deque
from typing import Union

import joblib
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.sac.sac import SAC

from agents.common import (
    max_throughput,
    proportional_fairness,
    round_robin,
    scores_to_rbs,
)
from marl_custom_env import MARLCustomEnv
from sixg_radio_mgmt import Agent, MARLCommEnv


class MARLSafe(Agent):
    def __init__(
        self,
        env: Union[MARLCustomEnv, MARLCommEnv],
        max_number_ues: int,
        max_number_slices: int,
        max_number_basestations: int,
        num_available_rbs: np.ndarray,
        hyperparameters: dict = {},
        seed: int = np.random.randint(1000),
        hyperparams: str = "",
        rotate_rr: bool = False,
    ) -> None:
        super().__init__(
            env,  # type: ignore We created a new class instead of using MARLCommEnv
            max_number_ues,
            max_number_slices,
            max_number_basestations,
            num_available_rbs,
            seed,
        )

        # Variables for round-robin scheduling
        self.rr_cursor = (
            np.zeros(max_number_slices, dtype=int) if rotate_rr else None
        )
        self.current_ues = np.array([])
        self.rbs_per_ue = np.zeros((self.max_number_slices, max_number_ues))
        self.allocation_rbs = []
        self.last_unformatted_obs = deque(maxlen=10)
        self.last_measured_se = np.ones(max_number_ues, dtype=float)

    def step(self, obs_space: Union[np.ndarray, dict]) -> np.ndarray:
        return self.agent.predict(np.asarray(obs_space), deterministic=True)[0]

    def train(self, total_timesteps: int) -> None:
        pass

    def save(self, filename: str) -> None:
        self.agent.save(filename)

    def load(self, filename: str, env: MARLCustomEnv) -> None:
        self.agent = SAC.load(filename, env=env)

    def obs_space_format(
        self, obs_space: dict, normalization: bool = True
    ) -> dict:
        assert isinstance(
            self.env, (MARLCustomEnv, MARLCommEnv)
        ), "The environment must be an instance of the CommunicationEnv class"
        if self.env.comm_env.step_number == 0:
            self.last_unformatted_obs.clear()
            if self.rr_cursor is not None:
                self.rr_cursor.fill(0)
            self.last_measured_se.fill(1.0)
        # Só PF e MT usam esta estimativa. A observação das redes e o rádio
        # preservam os valores originais. Um MCS em outage medido vale zero.
        if getattr(self.env.comm_env, "tti_us", None) is not None:
            assigned = obs_space["sched_decision"][0]
            values = obs_space["spectral_efficiencies"][0]
            counts = assigned.sum(axis=1)
            np.divide(
                np.einsum("ij,ij->i", assigned, values),
                counts,
                out=self.last_measured_se,
                where=counts > 0,
            )
            obs_space = dict(
                obs_space, last_measured_se=self.last_measured_se.copy()
            )
        self.last_unformatted_obs.appendleft(obs_space)
        formatted_obs_space = {
            "player_0": np.array([]),
            "player_1": np.array([]),
            "player_2": np.array([]),
            "player_3": np.array([]),
        }
        slice_types_idx = ["embb", "urllc", "mmtc"]
        hist_labels = [
            "pkt_throughputs",
            "buffer_latencies",
            "buffer_occupancies",
            "spectral_efficiencies",
        ]
        # Include requirements in the observation
        max_throughput = np.max(
            [
                self.env.comm_env.slice_req["urllc"]["ue_throughput"],
                self.env.comm_env.slice_req["embb"]["ue_throughput"],
                self.env.comm_env.slice_req["mmtc"]["ue_throughput"],
            ]
        )
        max_latency = np.max(
            [
                self.env.comm_env.slice_req["urllc"]["latency"],
                self.env.comm_env.slice_req["embb"]["latency"],
                self.env.comm_env.slice_req["mmtc"]["latency"],
            ]
        )
        max_number_ues = np.max(
            [
                self.env.comm_env.slice_req["urllc"]["number_ues"],
                self.env.comm_env.slice_req["embb"]["number_ues"],
                self.env.comm_env.slice_req["mmtc"]["number_ues"],
            ]
        )
        requirements = np.array(
            [
                self.env.comm_env.slice_req["embb"]["ue_throughput"]
                / max_throughput,
                self.env.comm_env.slice_req["embb"]["latency"] / max_latency,
                self.env.comm_env.slice_req["embb"]["number_ues"]
                / max_number_ues,
                self.env.comm_env.slice_req["urllc"]["ue_throughput"]
                / max_throughput,
                self.env.comm_env.slice_req["urllc"]["latency"] / max_latency,
                self.env.comm_env.slice_req["urllc"]["number_ues"]
                / max_number_ues,
                self.env.comm_env.slice_req["mmtc"]["ue_throughput"]
                / max_throughput,
                self.env.comm_env.slice_req["mmtc"]["latency"] / max_latency,
                self.env.comm_env.slice_req["mmtc"]["number_ues"]
                / max_number_ues,
            ]
        )
        formatted_obs_space["player_0"] = np.append(
            formatted_obs_space["player_0"], requirements
        )

        if normalization:
            normalization_factors = {
                "pkt_throughputs": 50,
                "buffer_latencies": self.max_age_ms,
                "buffer_occupancies": 1,
                "spectral_efficiencies": 30,
            }
        else:
            normalization_factors = {
                "pkt_throughputs": 1,
                "buffer_latencies": 1,
                "buffer_occupancies": 1,
                "spectral_efficiencies": 1,
            }
        for hist_label in hist_labels:
            formatted_obs_space["player_0"] = np.append(
                formatted_obs_space["player_0"],
                self.slice_average(obs_space, hist_label)
                / normalization_factors[hist_label],
                axis=0,
            )

        for intra_idx in np.arange(1, 4):
            slice_rbs_allocated = (
                np.sum(
                    np.sum(
                        self.last_unformatted_obs[0]["sched_decision"], axis=2
                    ).squeeze()
                    * self.last_unformatted_obs[0]["slice_ue_assoc"][
                        intra_idx - 1
                    ]
                )
                / self.num_available_rbs[0]
            )
            requirements_intra = np.array(
                [
                    self.env.comm_env.slice_req[
                        slice_types_idx[intra_idx - 1]
                    ]["ue_throughput"]
                    / max_throughput,
                    self.env.comm_env.slice_req[
                        slice_types_idx[intra_idx - 1]
                    ]["latency"]
                    / max_latency,
                    self.env.comm_env.slice_req[
                        slice_types_idx[intra_idx - 1]
                    ]["number_ues"]
                    / max_number_ues,
                    slice_rbs_allocated,
                ]
            )
            formatted_obs_space[f"player_{intra_idx}"] = np.append(
                formatted_obs_space[f"player_{intra_idx}"], requirements_intra
            )
            for hist_label in hist_labels:
                formatted_obs_space[f"player_{intra_idx}"] = np.append(
                    formatted_obs_space[f"player_{intra_idx}"],
                    self.get_slice_metrics(
                        obs_space, hist_label, intra_idx - 1
                    )
                    / normalization_factors[hist_label],
                    axis=0,
                )

        return {
            key: value.astype(np.float32)
            for key, value in formatted_obs_space.items()
        }

    @property
    def max_age_ms(self):
        return getattr(self.env.comm_env, "ue_config", {}).get(
            "max_age_ms", 100
        )

    def per_ue(self, obs: dict, metric: str) -> np.ndarray:
        if metric == "spectral_efficiencies":
            return np.mean(obs[metric][0], axis=1)
        if metric == "pkt_throughputs":
            comm = self.env.comm_env
            if getattr(comm, "tti_us", None) is not None:
                return obs["capacity_bits"] / comm.tti_us  # bit/µs = Mbps
            return obs[metric] * getattr(comm, "pkt_sizes", 65536) / 1e6
        return obs[metric]

    def slice_average(self, obs_space: dict, metric: str) -> np.ndarray:
        members = obs_space["slice_ue_assoc"]
        return (members @ self.per_ue(obs_space, metric)) / members.sum(axis=1)

    def get_slice_metrics(
        self, obs_space: dict, metric: str, slice_idx: int
    ) -> np.ndarray:
        mask = obs_space["slice_ue_assoc"][slice_idx].astype(bool)
        values = self.per_ue(obs_space, metric)[mask]
        return np.array([np.mean(values), np.max(values), np.min(values)])

    def calculate_reward(self, obs_space: dict) -> dict:
        assert isinstance(
            self.env, (MARLCustomEnv, MARLCommEnv)
        ), "The environment must be an instance of the CommunicationEnv class"
        slice_types_idx = {"embb": 0, "urllc": 1, "mmtc": 2}
        slice_throughputs = self.slice_average(obs_space, "pkt_throughputs")
        slice_latencies = self.slice_average(obs_space, "buffer_latencies")
        maximum_buffer_latency = self.max_age_ms
        reward = {
            "urllc": {
                "throughput": {
                    "value": 0,
                    "weight": 0.5,
                },
                "latency": {
                    "value": 0,
                    "weight": 0.5,
                },
            },
            "embb": {
                "throughput": {
                    "value": 0,
                    "weight": 0.5,
                },
                "latency": {
                    "value": 0,
                    "weight": 0.3,
                },
            },
            "mmtc": {
                "latency": {
                    "value": 0,
                    "weight": 0.2,
                },
            },
        }

        # URLLC
        urllc_req_throughput = self.env.comm_env.slice_req["urllc"][
            "ue_throughput"
        ]
        urllc_req_latency = self.env.comm_env.slice_req["urllc"]["latency"]
        reward["urllc"]["throughput"]["value"] -= (
            1
            - slice_throughputs[slice_types_idx["urllc"]]
            / urllc_req_throughput
            if slice_throughputs[slice_types_idx["urllc"]]
            < urllc_req_throughput
            else 0
        )
        reward["urllc"]["latency"]["value"] -= (
            (slice_latencies[slice_types_idx["urllc"]] - urllc_req_latency)
            / (maximum_buffer_latency - urllc_req_latency)
            if slice_latencies[slice_types_idx["urllc"]] > urllc_req_latency
            else 0
        )

        # eMBB
        embb_req_throughput = self.env.comm_env.slice_req["embb"][
            "ue_throughput"
        ]
        embb_req_latency = self.env.comm_env.slice_req["embb"]["latency"]
        reward["embb"]["throughput"]["value"] -= (
            1
            - slice_throughputs[slice_types_idx["embb"]] / embb_req_throughput
            if slice_throughputs[slice_types_idx["embb"]] < embb_req_throughput
            else 0
        )
        reward["embb"]["latency"]["value"] -= (
            (slice_latencies[slice_types_idx["embb"]] - embb_req_latency)
            / (maximum_buffer_latency - embb_req_latency)
            if slice_latencies[slice_types_idx["embb"]] > embb_req_latency
            else 0
        )

        # mMTC
        mmtc_req_latency = self.env.comm_env.slice_req["mmtc"]["latency"]
        reward["mmtc"]["latency"]["value"] -= (
            (slice_latencies[slice_types_idx["mmtc"]] - mmtc_req_latency)
            / (maximum_buffer_latency - mmtc_req_latency)
            if slice_latencies[slice_types_idx["mmtc"]] > mmtc_req_latency
            else 0
        )

        if np.isclose(
            reward["urllc"]["throughput"]["value"]
            + reward["urllc"]["latency"]["value"],
            0,
        ):
            total_reward = (
                reward["embb"]["throughput"]["weight"]
                * reward["embb"]["throughput"]["value"]
                + reward["embb"]["latency"]["weight"]
                * reward["embb"]["latency"]["value"]
                + reward["mmtc"]["latency"]["value"]
                * reward["mmtc"]["latency"]["weight"]
            )
        else:
            total_reward = (
                reward["urllc"]["throughput"]["value"]
                * reward["urllc"]["throughput"]["weight"]
                + reward["urllc"]["latency"]["value"]
                * reward["urllc"]["latency"]["weight"]
            ) - 1
        reward_dict = {
            "player_0": total_reward,
            "player_1": reward["embb"]["throughput"]["value"]
            + reward["embb"]["latency"]["value"],
            "player_2": reward["urllc"]["throughput"]["value"]
            + reward["urllc"]["latency"]["value"],
            "player_3": reward["mmtc"]["latency"]["value"],
        }

        return reward_dict

    @staticmethod
    def get_action_space() -> spaces.Dict:
        action_space = spaces.Dict(
            {
                f"player_{idx}": (
                    spaces.Box(
                        low=-1,
                        high=1,
                        shape=(3,),
                        dtype=np.float64,
                    )
                    if idx == 0
                    else spaces.Discrete(3)
                )
                for idx in range(4)
            }
        )
        return action_space

    @staticmethod
    def get_obs_space() -> spaces.Dict:
        obs_space = spaces.Dict(
            {
                f"player_{idx}": (
                    spaces.Box(
                        low=0,
                        high=np.inf,
                        shape=(9 + 12,),
                        dtype=np.float64,
                    )
                    if idx == 0
                    else spaces.Box(
                        low=0,
                        high=np.inf,
                        shape=(4 + 12,),
                        dtype=np.float64,
                    )
                )
                for idx in range(4)
            }
        )

        return obs_space

    def action_format(
        self,
        action: Union[np.ndarray, dict],
    ) -> np.ndarray:
        assert isinstance(action, dict), "Action must be a Dict"
        assert isinstance(
            self.env, (MARLCustomEnv, MARLCommEnv)
        ), "The environment must be an instance of the MARLCustomEnv"
        sched_decision = np.array(
            [
                np.zeros(
                    (self.max_number_ues, self.num_available_rbs[basestation])
                )
                for basestation in np.arange(self.max_number_basestations)
            ]
        )
        action_rbs = scores_to_rbs(
            action["player_0"],
            self.num_available_rbs[0].astype(int),
            self.last_unformatted_obs[0]["basestation_slice_assoc"][0, :],
        )
        for player_idx in np.arange(1, len(action)):
            slice_ues = self.last_unformatted_obs[0]["slice_ue_assoc"][
                player_idx - 1
            ].nonzero()[0]
            if np.isclose(action_rbs[player_idx - 1], 0):
                continue
            match action[f"player_{player_idx}"]:
                case 0:
                    sched_decision = round_robin(
                        allocation_rbs=sched_decision,
                        slice_idx=player_idx - 1,
                        rbs_per_slice=action_rbs,
                        slice_ues=slice_ues,
                        last_unformatted_obs=self.last_unformatted_obs,
                        account_buffer=False,
                        rr_cursor=self.rr_cursor,
                    )
                case 1:
                    sched_decision = proportional_fairness(
                        allocation_rbs=sched_decision,
                        slice_idx=player_idx - 1,
                        rbs_per_slice=action_rbs,
                        slice_ues=slice_ues,
                        env=self.env,
                        last_unformatted_obs=self.last_unformatted_obs,
                        num_available_rbs=self.num_available_rbs,
                        rr_cursor=self.rr_cursor,
                    )
                case 2:
                    sched_decision = max_throughput(
                        allocation_rbs=sched_decision,
                        slice_idx=player_idx - 1,
                        rbs_per_slice=action_rbs,
                        slice_ues=slice_ues,
                        env=self.env,
                        last_unformatted_obs=self.last_unformatted_obs,
                        num_available_rbs=self.num_available_rbs,
                        rr_cursor=self.rr_cursor,
                    )
                case _:
                    raise ValueError("Invalid intra-slice scheduling action")
        assert (
            np.sum(sched_decision) == self.num_available_rbs[0]
        ), f"Allocated RBs {np.sum(sched_decision)} are different from available RBs {self.num_available_rbs[0]}"

        return sched_decision
