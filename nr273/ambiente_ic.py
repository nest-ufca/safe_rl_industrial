"""Registro leve do canal usado em cada episódio de treino e de validação."""
import json
from datetime import datetime
from pathlib import Path

from sixg_radio_mgmt import MARLCommEnv


class RecordedEnv(MARLCommEnv):
    tracking_dir = None
    completed = 0

    def reset(self, seed=None, options=None, **kwargs):
        c = self.comm_env
        # Mesmos dez canais e mesmas chegadas nas três validações.
        if c.initial_episode_number > 0:
            i = c.episode_number
            if c.step_number == c.max_number_steps:
                i = (
                    i + 1
                    if i + 1 < c.max_number_episodes
                    else c.initial_episode_number
                )
            if options and options.get("initial_episode", -1) != -1:
                i = options["initial_episode"]
            seed = 20000 + i + 1
        else:
            seed = 10 + self.completed
        self.episode_seed = seed
        return super().reset(seed=seed, options=options, **kwargs)

    def step(self, action_dict):
        result = super().step(action_dict)
        c = self.comm_env
        if self.tracking_dir and c.step_number == c.max_number_steps:
            self.completed += 1
            phase = "validacao" if c.initial_episode_number else "treino"
            index = json.loads(c.channel.source_json)["index"]
            if index != c.episode_number + 1:
                raise RuntimeError("Canal e episódio não correspondem")
            entry = dict(
                hora=datetime.now().astimezone().isoformat(timespec="seconds"),
                fase=phase,
                canal=index,
                meta_embb=c.slice_req["embb"]["ue_throughput"],
                oferta_embb=c.slice_req["embb"].get("offered_mbps"),
                passos=c.step_number,
                semente=int(self.episode_seed)
                if self.episode_seed is not None
                else None,
            )
            with (Path(self.tracking_dir) / (phase + ".jsonl")).open(
                "a", encoding="utf8"
            ) as stream:
                print(json.dumps(entry), file=stream)
        return result
