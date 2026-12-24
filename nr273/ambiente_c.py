"""Variação equilibrada de metas durante o treino do MARLSafe no cenário C."""
import numpy as np
from ambiente_ic import RecordedEnv
from carga_ic import order_for

from channels.quadriga import QuadrigaChannels

METAS = (6, 8, 10, 12, 14, 16)
METAS_23 = (10, 12, 14, 16, 18, 20, 22, 23)


def metas_de(config):
    return METAS_23 if config == "industrial_nr273_c_23" else METAS


ORDEM = order_for([20, 30, 50])
# Em três épocas cada canal recebe três metas distintas. O rodízio produz
# 35 episódios por meta no perfil de seis e 26 ou 27 no de oito.
PERM = np.random.default_rng(10).permutation(70)


def condition(completed, validation, goals=METAS):
    count = len(goals)
    if validation:
        pos = completed % (10 * count)
        return 81 + pos // count, goals[pos % count]
    epoch, pos = divmod(completed, 70)
    return 1 + pos, goals[(int(PERM[pos]) + 2 * epoch) % count]


class CanalC(QuadrigaChannels):
    """Reusa em memória somente o último canal de validação entre as metas."""

    last = None
    fields = (
        "source_json",
        "sample_us",
        "trace_bandwidth_hz",
        "trace_carrier_hz",
        "trace_power_dbm",
        "trace_width_field_hz",
    )

    def read_mat_files(self, episode):
        if not (0 <= episode < 70 or 80 <= episode < 90):
            raise ValueError("Canal fora do plano de treino e validação")
        key = (self.source, episode)
        previous = CanalC.last
        if episode >= 80 and previous is not None and previous[0] == key:
            for field, value in previous[1].items():
                setattr(self, field, value)
            return previous[2]
        CanalC.last = previous = None
        h = super().read_mat_files(episode)[:, :, ORDEM, :, :]
        if episode >= 80:
            h.flags.writeable = False
            CanalC.last = (key, {f: getattr(self, f) for f in self.fields}, h)
        return h


class RecordedEnvC(RecordedEnv):
    goals = METAS

    def reset(self, seed=None, options=None, **kwargs):
        c = self.comm_env
        index, goal = condition(
            self.completed, c.initial_episode_number > 0, self.goals
        )
        req = c.slice_req["embb"]
        req["ue_throughput"] = goal
        if req.get("oferta_igual_meta", False):
            req["offered_mbps"] = goal
        obs, info = super().reset(
            seed=seed, options={"initial_episode": index - 1}, **kwargs
        )
        if req.get("oferta_igual_meta", False):
            np.testing.assert_array_equal(
                c.ues.poisson_means_mbps, [goal, 5, 0.1]
            )
            assert c.slices.requirements["embb"]["offered_mbps"] == goal
        if c.episode_number != index - 1:
            raise RuntimeError("Canal fora da sequência do cenário C")
        # Só os requisitos relativos entram na rede. A referência URLLC de
        # 5 Mbps/UE permite distinguir as metas eMBB, todas acima de 5.
        np.testing.assert_allclose(
            obs["player_0"][:9],
            [1, 0.6, 0.4, 5 / goal, 0.02, 0.6, 0.1 / goal, 1, 1],
            atol=1e-6,
        )
        return obs, info
