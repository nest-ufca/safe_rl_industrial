import argparse
import json
from pathlib import Path

import numpy as np
import ray
from ambiente_ic import RecordedEnv
from ray import air, tune
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.sac import SACConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec
from ray.tune.registry import register_env
from tqdm import tqdm

from agents.marl_safe import MARLSafe
from associations.industrial import IndustrialAssociation
from channels.channel_source import prepare_config
from channels.mimic_quadriga import MimicQuadriga
from channels.quadriga import QuadrigaChannels
from channels.simple import SimpleChannel
from marl_custom_env import MARLCustomEnv
from mobilities.simple import SimpleMobility
from sixg_radio_mgmt import MARLCommEnv
from traffics.industrial import IndustrialTraffic

parser = argparse.ArgumentParser(
    description="Treino e teste do MARLSafe industrial."
)
parser.add_argument(
    "--train-output",
    type=Path,
    help="Executa só o treino 70/10 e grava em uma pasta nova.",
)
parser.add_argument(
    "--config",
    default="industrial",
    help="Nome do YAML em env_config, sem .yml. Ex.: industrial_sionna",
)
parser.add_argument(
    "--channel-dir",
    type=Path,
    help="Pasta opcional de arquivos .mat ou cache.",
)
parser.add_argument(
    "--smoke",
    action="store_true",
    help="Faz um episódio curto de treino e um de validação.",
)
args = parser.parse_args()
train_c = args.config in (
    "industrial_nr273_c_treino",
    "industrial_nr273_c_alfa1",
    "industrial_nr273_c_23",
)
if train_c and args.train_output is None:
    parser.error(
        "Informe --train-output para o treino multimetas do cenário C."
    )
if args.train_output is None and (args.channel_dir is not None or args.smoke):
    parser.error("--channel-dir e --smoke são usados com --train-output.")

read_checkpoint = str(Path("./ray_results/").resolve())
train_batch_size = 256
eps_per_iteration = train_batch_size / 1000


training_flag = True  # False for reading from checkpoint
debug_mode = (
    False  # When true executes in a local mode where GPU cannot be used
)
enable_restore = False  # Restore agent from checkpoint
env_type = "simple"  # option "simple" uses 1 step in the environment per agent step and "4step" uses 4 steps per agent step
agent = "marl_safe_sac"
env_config = {
    "seed": 10,
    "seed_test": 15,
    "agent_class": MARLSafe,
    "channel_class": QuadrigaChannels,
    "traffic_class": IndustrialTraffic,
    "mobility_class": SimpleMobility,
    "association_class": IndustrialAssociation,
    "scenario": args.config,
    "root_path": str(Path(__file__).resolve().parent),
    "training_episodes": 70,
    "max_episode_number": 70,
    "training_epochs": 3,
    "testing_episodes": 30,  # TODO 1000,
    "episode_evaluation_freq": 70,
    "number_evaluation_episodes": 30,
    "eval_initial_env_episode": 70,
}
EnvClass = MARLCustomEnv if env_type == "4step" else MARLCommEnv

train_output = args.train_output
if train_output is not None:
    train_output = train_output.resolve()
    train_channels, validation_channels = (1, 1) if args.smoke else (70, 10)
    validation_offset = 80 if train_c else train_channels
    if train_c:
        from ambiente_c import metas_de

        env_config["metas_embb"] = metas_de(args.config)
    validation_episodes = validation_channels * (
        len(env_config["metas_embb"]) if train_c and not args.smoke else 1
    )
    config_path, channel_dir = prepare_config(
        Path(env_config["root_path"]),
        args.config,
        args.channel_dir,
        [
            *range(1, train_channels + 1),
            *range(
                validation_offset + 1,
                validation_offset + validation_channels + 1,
            ),
        ],
    )
    train_output.mkdir(parents=True, exist_ok=False)
    training_flag, enable_restore = True, False
    env_config.update(
        channel_class=QuadrigaChannels,
        root_path=str(Path(__file__).resolve().parent),
        training_episodes=train_channels,
        max_episode_number=train_channels,
        training_epochs=1 if args.smoke else 3,
        episode_evaluation_freq=train_channels,
        number_evaluation_episodes=validation_episodes,
        eval_initial_env_episode=validation_offset,
        save_hist=False,
    )
    EnvClass = RecordedEnv
    if train_c:
        from ambiente_c import CanalC, RecordedEnvC

        EnvClass = RecordedEnvC
        env_config["channel_class"] = CanalC
    env_config["tracking_dir"] = str(train_output)
    env_config["rotate_rr"] = True
    # Uma linha do Ray por episódio completo, com validações nas fronteiras exatas.
    eps_per_iteration = 1
    if args.smoke:
        env_config["step_limit"] = train_batch_size
        eps_per_iteration = 1
    (train_output / "industrial.yml").write_bytes(config_path.read_bytes())
    (train_output / "divisao.json").write_text(
        json.dumps(
            {
                "channel_dir": str(channel_dir) if channel_dir else None,
                "config": args.config,
                "train_channels": [1, train_channels],
                "validation_channels": [
                    validation_offset + 1,
                    validation_offset + validation_channels,
                ],
                "validation_episodes": validation_episodes,
                "metas_embb": env_config.get("metas_embb"),
                "epochs": env_config["training_epochs"],
                "steps": env_config.get("step_limit", 1000),
                "seed": env_config["seed"],
                "rr": "rotating",
                "pf_mt": "last_measured_se",
                "validacao_semente_base": 20000,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ray.init(address="local", include_dashboard=False, num_cpus=2)
else:
    ray.init(local_mode=debug_mode)


def env_creator(env_config):
    marl_custom = EnvClass(
        ChannelClass=env_config["channel_class"],
        TrafficClass=env_config["traffic_class"],
        MobilityClass=env_config["mobility_class"],
        AssociationClass=env_config["association_class"],
        config_file=env_config["scenario"],
        agent_name=env_config["agent"],
        seed=env_config["seed"],
        root_path=env_config["root_path"],
        initial_episode_number=(
            env_config["initial_episode_number"]
            if "initial_episode_number" in env_config.keys()
            else 0
        ),
        max_episode_number=(
            env_config["max_episode_number"]
            if "max_episode_number" in env_config.keys()
            else None
        ),
    )
    if "metas_embb" in env_config:
        marl_custom.goals = env_config["metas_embb"]
    if "tracking_dir" in env_config:
        marl_custom.tracking_dir = env_config["tracking_dir"]
    marl_custom.comm_env.save_hist = env_config.get("save_hist", True)
    if "step_limit" in env_config:
        marl_custom.comm_env.max_number_steps = env_config["step_limit"]
    agent = env_config["agent_class"](
        marl_custom,
        marl_custom.comm_env.max_number_ues,
        marl_custom.comm_env.max_number_slices,
        marl_custom.comm_env.max_number_basestations,
        marl_custom.comm_env.num_available_rbs,
        rotate_rr=env_config.get("rotate_rr", False),
    )
    marl_custom.set_agent_functions(
        agent.obs_space_format,
        agent.action_format,
        agent.calculate_reward,
        agent.get_obs_space(),
        agent.get_action_space(),
    )

    return marl_custom


# Ray RLlib
register_env("marl_custom", lambda config: env_creator(config))


def policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs):
    agent_idx = int(agent_id.partition("_")[2])

    return "inter_slice_sched" if agent_idx == 0 else "intra_slice_sched"


env_config["agent"] = agent

# Training
if training_flag:
    evaluation_interval = int(
        np.rint(env_config["episode_evaluation_freq"] / eps_per_iteration)
    )
    algo_config = (
        SACConfig()
        .environment(
            env="marl_custom",
            env_config=env_config,
            is_atari=False,
            disable_env_checking=True,
        )
        .multi_agent(
            policies={
                "inter_slice_sched": PolicySpec(),
                "intra_slice_sched": PolicySpec(),
            },
            policy_mapping_fn=policy_mapping_fn,
            count_steps_by="env_steps",
        )
        .framework("torch")
        .rollouts(
            num_rollout_workers=0,
            num_envs_per_worker=1,
            preprocessor_pref=None,
        )
        .resources(
            num_gpus=0,
            num_gpus_per_worker=0,
            num_gpus_per_learner_worker=0,
        )
        .training(
            lr=0.0003,  # SB3 LR
            train_batch_size=train_batch_size,  # SB3 n_steps
            gamma=0.99,  # SB3 gamma
            n_step=1,  # type: ignore
            target_network_update_freq=1,  # type: ignore
            num_steps_sampled_before_learning_starts=100,  # type: ignore
        )
        .evaluation(
            evaluation_interval=evaluation_interval,
            evaluation_duration=env_config["number_evaluation_episodes"],
            evaluation_duration_unit="episodes",
            evaluation_config={
                "explore": False,
                "env_config": dict(
                    env_config,
                    initial_episode_number=env_config[
                        "eval_initial_env_episode"
                    ],
                    max_episode_number=(
                        env_config["eval_initial_env_episode"]
                        + (
                            validation_channels
                            if train_c
                            else env_config["number_evaluation_episodes"]
                        )
                    ),
                ),
            },
            always_attach_evaluation_results=train_output is None,
        )
        .experimental(_enable_new_api_stack=False)
        .debugging(
            seed=env_config["seed"],
        )
        .reporting(
            min_time_s_per_iteration=0,
            min_sample_timesteps_per_iteration=(
                1000
                if train_output is not None and not args.smoke
                else train_batch_size
            ),
        )
    )
    stop = {
        "episodes_total": env_config["training_episodes"]
        * env_config["training_epochs"],
    }
    if enable_restore and tune.Tuner.can_restore(
        f"{read_checkpoint}/{env_config['scenario']}/{env_config['agent']}/"
    ):
        tuner = tune.Tuner.restore(
            f"{read_checkpoint}/{env_config['scenario']}/{env_config['agent']}/",
            trainable="SAC",
            param_space=algo_config.to_dict(),
        )
    else:
        tuner = tune.Tuner(
            "SAC",
            param_space=algo_config.to_dict(),
            run_config=air.RunConfig(
                storage_path=(
                    str(train_output)
                    if train_output is not None
                    else f"{read_checkpoint}/{env_config['scenario']}/"
                ),
                name="marl_safe_sac"
                if train_output is not None
                else env_config["agent"],
                stop=stop,
                verbose=1,
                checkpoint_config=air.CheckpointConfig(
                    checkpoint_frequency=(
                        (1 if args.smoke else 10)
                        if train_output is not None
                        else 3
                    ),
                    checkpoint_at_end=True,
                ),
            ),
        )
    try:
        results = tuner.fit()
        if train_output is not None:
            trial = results[0]
            if trial.error:
                raise RuntimeError(
                    "Treino isolado interrompido."
                ) from trial.error
            validations = []
            for checkpoint, metrics in trial.best_checkpoints or []:
                evaluation = metrics.get("evaluation", {})
                score = evaluation.get("episode_reward_mean")
                iteration = int(metrics["training_iteration"])
                if (
                    score is None
                    or not np.isfinite(score)
                    or iteration % evaluation_interval
                ):
                    continue
                validations.append(
                    {
                        "checkpoint": str(
                            Path(checkpoint.path).resolve(strict=True)
                        ),
                        "iteration": iteration,
                        "training_episodes": int(metrics["episodes_total"]),
                        "mean_reward": float(score),
                    }
                )
            if len(validations) != env_config["training_epochs"]:
                raise RuntimeError(
                    f"Esperava validar {env_config['training_epochs']} checkpoints, "
                    f"mas encontrei {len(validations)}."
                )
            chosen = max(validations, key=lambda row: row["mean_reward"])
            (train_output / "checkpoint_escolhido.json").write_text(
                json.dumps(
                    {"chosen": chosen, "validations": validations},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"Checkpoint escolhido pela validação: {chosen['checkpoint']}",
                flush=True,
            )
    finally:
        if train_output is not None:
            ray.shutdown()
    if train_output is not None:
        raise SystemExit(0)

# Testing
analysis = tune.ExperimentAnalysis(
    f"{read_checkpoint}/{env_config['scenario']}/{env_config['agent']}/"
)
assert analysis.trials is not None, "Analysis trial is None"
best_checkpoint = analysis.get_best_checkpoint(
    analysis.trials[0], "evaluation/episode_reward_mean", "max"
)
assert best_checkpoint is not None, "Best checkpoint is None"
algo = Algorithm.from_checkpoint(best_checkpoint)
marl_custom = env_creator(env_config)
marl_custom.comm_env.max_number_episodes = (
    env_config["testing_episodes"] + env_config["training_episodes"]
)
marl_custom.comm_env.save_hist = True  # Save metrics for test
obs, _ = marl_custom.reset(
    seed=env_config["seed_test"],
    options={"initial_episode": env_config["training_episodes"]},
)
if env_type == "4step":
    assert isinstance(marl_custom, MARLCustomEnv), "MARLCustomEnv expected"
    aggregate_actions = marl_custom.aggregate_actions_steps
else:
    aggregate_actions = 1
for step in tqdm(
    np.arange(
        np.floor(
            marl_custom.comm_env.max_number_steps / aggregate_actions
        ).astype(int)
        * env_config["testing_episodes"]
    ),
    desc="Testing...",
):
    action = {}
    assert isinstance(obs, dict), "Observation must be a dict"
    for agent_id, agent_obs in obs.items():
        policy_id = policy_mapping_fn(agent_id)
        action[agent_id] = algo.compute_single_action(
            agent_obs,
            policy_id=policy_id,
            explore=False,
        )
    obs, reward, terminated, truncated, info = marl_custom.step(action)
    assert isinstance(terminated, dict), "Termination must be a dict"
    if terminated["__all__"]:
        obs, _ = marl_custom.reset()

ray.shutdown()
