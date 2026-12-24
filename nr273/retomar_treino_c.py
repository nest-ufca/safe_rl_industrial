"""Retoma o SAC do cenário C com o estado do Tune e o cursor de episódios correto."""
import argparse
import json
import math
import os
import zipfile
from datetime import datetime
from pathlib import Path

from campanha_ic import records
from potencia_ic import ROOT, now, read, save, write_json


def inspect_checkpoint(out, config_name="industrial_nr273_c_treino"):
    import yaml
    from ambiente_c import condition, metas_de
    from ray import cloudpickle

    train = out / "treino"
    root = train / "marl_safe_sac"
    if read(train / "divisao.json")["config"] != config_name:
        raise ValueError("A campanha não é do cenário C")
    if (ROOT / "env_config" / (config_name + ".yml")).read_bytes() != (
        train / "industrial.yml"
    ).read_bytes():
        raise ValueError("Configuração de treino alterada")
    config = yaml.safe_load(
        (train / "industrial.yml").read_text(encoding="utf8")
    )
    pos = ROOT / config["channel"]["positions_dir"]
    for n in [*range(1, 71), *range(81, 91)]:
        (pos / f"sim_{n}.mat").resolve(strict=True)
    meta = read(sorted(root.glob("experiment_state-*.json"))[-1])
    if len(meta["trial_data"]) != 1:
        raise ValueError("Esperada uma única execução SAC")
    trial, stats = map(json.loads, meta["trial_data"][0])
    assert trial["stopping_criterion"] == {"episodes_total": 210}
    manager = cloudpickle.loads(
        bytes.fromhex(stats["checkpoint_manager"]["value"])
    )
    last = manager.latest_checkpoint_result
    ck = Path(last.checkpoint.path).resolve(strict=True)
    assert (
        ck.parent.parent == root
        and ck == sorted(root.glob("SAC_*/checkpoint_*"))[-1]
    )
    data = cloudpickle.loads((ck / "algorithm_state.pkl").read_bytes())
    start = data["training_iteration"]
    assert 0 < start < 210 and start % 10 == 0
    assert (
        last.metrics["training_iteration"]
        == last.metrics["episodes_total"]
        == start
    )
    assert data["counters"]["num_env_steps_sampled"] == start * 1000
    for name in ("inter_slice_sched", "intra_slice_sched"):
        policy = cloudpickle.loads(
            (ck / "policies" / name / "policy_state.pkl").read_bytes()
        )
        assert policy["weights"] and policy["_optimizer_variables"]
    goals = metas_de(config_name)
    assert list(goals) == read(train / "divisao.json")["metas_embb"]
    keep = {"treino": start, "validacao": 10 * len(goals) * (start // 70)}
    for phase, count in keep.items():
        lines = records(out, phase)
        if len(lines) < count:
            raise ValueError("Histórico incompleto para o checkpoint")
        for i, row in enumerate(lines[:count]):
            n, g = condition(i, phase == "validacao", goals)
            assert (
                row["canal"] == n
                and row["meta_embb"] == g
                and row["passos"] == 1000
            )
            assert row["semente"] == (
                20000 + n if phase == "validacao" else 10 + i
            )
    return root, ck, start, keep, "local_replay_buffer" in data


def archive_and_align(out, keep):
    # Primeiro congela uma cópia integral da execução, sem alterar os dados do Ray.
    dst = out.parent / (
        out.name
        + "_antes_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".zip"
    )
    files = [
        p for p in out.rglob("*") if p.is_file() and p != out / "campanha.lock"
    ]
    with zipfile.ZipFile(
        dst, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for p in files:
            z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(dst) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise RuntimeError("Falha ao verificar a cópia")
    for phase, count in keep.items():
        path = out / "treino" / (phase + ".jsonl")
        if path.exists():
            rows = records(out, phase)[:count]
            content = "".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            )
            save(path, lambda f: f.write(content))
    return dst


def make_creator(start):
    from ambiente_c import RecordedEnvC, condition

    def create(cfg):
        env = RecordedEnvC(
            ChannelClass=cfg["channel_class"],
            TrafficClass=cfg["traffic_class"],
            MobilityClass=cfg["mobility_class"],
            AssociationClass=cfg["association_class"],
            config_file=cfg["scenario"],
            agent_name=cfg["agent"],
            seed=cfg["seed"],
            root_path=cfg["root_path"],
            initial_episode_number=cfg.get("initial_episode_number", 0),
            max_episode_number=cfg.get("max_episode_number"),
        )
        env.goals = cfg.get("metas_embb", env.goals)
        env.tracking_dir = cfg["tracking_dir"]
        c = env.comm_env
        c.save_hist = False
        validation = c.initial_episode_number > 0
        env.completed = 0 if validation else start
        agent = cfg["agent_class"](
            env,
            c.max_number_ues,
            c.max_number_slices,
            c.max_number_basestations,
            c.num_available_rbs,
            rotate_rr=cfg["rotate_rr"],
        )
        env.set_agent_functions(
            agent.obs_space_format,
            agent.action_format,
            agent.calculate_reward,
            agent.get_obs_space(),
            agent.get_action_space(),
        )
        if not validation:
            print(
                "Retomada do ambiente",
                env.completed + 1,
                "canal e meta",
                condition(start, False, env.goals),
                flush=True,
            )
        return env

    return create


def fit(out, root, ck, start):
    import ray
    from ray import tune
    from ray.rllib.algorithms.sac import SAC
    from ray.tune.registry import register_env

    if not tune.Tuner.can_restore(str(root)):
        raise RuntimeError("O estado do Tune não permite retomar")
    register_env("marl_custom", make_creator(start))
    ray.init(address="local", include_dashboard=False, num_cpus=2)
    try:
        tuner = tune.Tuner.restore(
            str(root),
            trainable="SAC",
            resume_unfinished=True,
            resume_errored=True,
        )
        trial = tuner.fit()[0]
        if trial.error:
            raise RuntimeError(
                "A retomada do SAC foi interrompida"
            ) from trial.error
        valid = []
        for cp, metrics in trial.best_checkpoints or []:
            it = int(metrics["training_iteration"])
            score = metrics.get("evaluation", {}).get("episode_reward_mean")
            if (
                it in (70, 140, 210)
                and score is not None
                and math.isfinite(score)
            ):
                valid.append(
                    dict(
                        checkpoint=str(Path(cp.path).resolve(strict=True)),
                        iteration=it,
                        training_episodes=int(metrics["episodes_total"]),
                        mean_reward=float(score),
                    )
                )
        assert sorted(v["training_episodes"] for v in valid) == [70, 140, 210]
        chosen = max(valid, key=lambda v: v["mean_reward"])
        write_json(
            out / "treino/checkpoint_escolhido.json",
            dict(chosen=chosen, validations=valid),
        )
    finally:
        ray.shutdown()


def main(out):
    if not __debug__:
        raise RuntimeError("Mantenha as verificações habilitadas")
    root, ck, start, keep, replay = inspect_checkpoint(out)
    snapshot = archive_and_align(out, keep)
    info = dict(
        pid=os.getpid(),
        checkpoint_origem=str(ck),
        episodios_restaurados=start,
        copia=str(snapshot),
        replay_salvo=replay,
        treino_total=210,
        validacao_total=180,
        comparacoes=60,
    )
    write_json(
        out / f"retomada_{snapshot.stem}.json", dict(hora=now(), **info)
    )
    write_json(
        out / "estado.json", dict(etapa="treino", atualizado=now(), **info)
    )
    print(
        now(),
        "Restaurando",
        ck,
        "a partir de",
        start,
        "episódios. Cópia",
        snapshot,
        flush=True,
    )
    try:
        fit(out, root, ck, start)
    except BaseException as exc:
        write_json(
            out / "estado.json",
            dict(
                etapa="interrompido", atualizado=now(), erro=repr(exc), **info
            ),
        )
        raise
    from campanha_c import run

    run(out, ROOT / "execucoes/varredura_c01", True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pasta", type=Path)
    args = parser.parse_args()
    main(args.pasta.resolve(strict=True))
