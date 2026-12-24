"""Retoma a fase de referências de uma campanha industrial_ic interrompida."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import campanha_ic as campaign
import numpy as np
import referencias_ic as ref
import yaml


def load_result(path):
    # Descompactar todos os vetores também verifica o CRC do arquivo salvo.
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def sync_file(path):
    # Descarrega os dados do arquivo antes de publicar o nome definitivo.
    with path.open("r+b") as f:
        os.fsync(f.fileno())


def save_table(path, rows):
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        ref.save_csv(pending, rows)
        sync_file(pending)
        pending.replace(path)


def previous_rows(folder):
    results = folder / "por_canal.csv"
    with results.open(encoding="utf8", newline="") as stream:
        old = list(csv.DictReader(stream))
    previous = len(old) // 2
    assert len(old) == 2 * previous and previous <= 160
    return results, old, previous


def previous_config(plan):
    config_name = (
        "industrial_nr273"
        if plan["config"]["channel"].get("grid") == "nr273"
        else "industrial_ic"
    )
    cfg = yaml.safe_load(
        (ref.ROOT / "env_config" / (config_name + ".yml")).read_text(
            encoding="utf8"
        )
    )
    return config_name, cfg


def pair_paths(folder, goal, n):
    prefix = folder / f"meta_{goal}"
    marl_path, oracle_path = [
        prefix / method / f"sim_{n}.npz" for method in ref.METHODS
    ]
    for filename in (marl_path, oracle_path):
        filename.parent.mkdir(exist_ok=True, parents=True)
    return marl_path, oracle_path


def resume(out):
    if not __debug__:
        raise RuntimeError("Mantenha as verificações habilitadas.")
    folder = out / "referencias"
    plan = campaign.read(folder / "plano.json")
    choice = campaign.read(out / "treino" / "checkpoint_escolhido.json")
    ck = Path(choice["chosen"]["checkpoint"]).resolve(strict=True)
    channels = Path(plan["pasta"]).resolve(strict=True)
    config_name, cfg = previous_config(plan)
    steps = plan["passos"]
    assert ck == Path(plan["checkpoint"]).resolve(strict=True)
    assert choice["chosen"] == max(
        choice["validations"], key=lambda row: row["mean_reward"]
    )
    assert cfg == plan["config"] and steps == 1000
    assert (
        plan["canais"] == list(range(81, 101))
        and tuple(plan["metas"]) == ref.GOALS
    )
    assert plan["semente_inicial"] == 30081
    assert not (out / "referencias_helio.zip").exists()
    os.environ["SIONNA_CHANNEL_DIR"] = str(channels)
    results, old, previous = previous_rows(folder)
    print(
        campaign.now(),
        "Retomada",
        previous,
        "pares registrados",
        ck.name,
        flush=True,
    )

    rows = []

    def status(name, error=None):
        tmp = folder / "status.tmp"
        tmp.write_text(
            json.dumps(
                dict(
                    estado=name,
                    pares=max(previous, len(rows) // 2),
                    total=160,
                    hora=campaign.now(),
                    erro=error,
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        sync_file(tmp)
        tmp.replace(folder / "status.json")

    phase = "referencias"
    try:
        campaign.state(
            out, phase, checkpoint=str(ck), pares=160, retomada=True
        )
        sync_file(out / "estado.json")
        status("avaliando")
        import torch
        from avaliar_atrasos_local import evaluate
        from oracle_inter.avaliar import episode

        from channels.quadriga import QuadrigaChannels

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        policies = ref.read_policies(ck)
        print(
            campaign.now(), "Políticas do checkpoint carregadas.", flush=True
        )
        for j, n in enumerate(plan["canais"]):
            seed = plan["semente_inicial"] + j
            arrivals = None
            ch = None
            for goal in plan["metas"]:
                marl_path, oracle_path = pair_paths(folder, goal, n)
                if not marl_path.is_file():
                    print(
                        campaign.now(), "MARLSafe", n, goal, seed, flush=True
                    )
                    with TemporaryDirectory(dir=out) as temp:
                        evaluate(
                            policies,
                            n - 1,
                            seed,
                            0,
                            steps,
                            Path(temp),
                            rotate_rr=True,
                            config_name=config_name,
                            embb_target=goal,
                        )
                        pending = Path(temp) / marl_path.name
                        sync_file(pending)
                        pending.rename(marl_path)
                m = load_result(marl_path)
                assert int(m["elapsed_steps"]) == steps
                assert json.loads(str(m["channel_source_json"]))["index"] == n
                np.testing.assert_array_equal(
                    m["inter_source_step"], np.arange(steps)
                )
                np.testing.assert_array_equal(
                    m["targets_mbps"], [goal, 5, 0.1]
                )
                if arrivals is None:
                    arrivals = m["pkt_incoming"]
                np.testing.assert_array_equal(m["pkt_incoming"], arrivals)
                if not oracle_path.is_file():
                    print(
                        campaign.now(), "Oracle-RR", n, goal, seed, flush=True
                    )
                    if ch is None:
                        ch = QuadrigaChannels(
                            100,
                            1,
                            np.array(cfg["basestations"]["num_available_rbs"]),
                            root_path=str(ref.ROOT),
                        )
                        ch.configure_radio(cfg["basestations"], cfg["radio"])
                        ch.configure_source(cfg["channel"], 250, steps)
                        ch.episode_channels = ch.read_mat_files(n - 1)
                        ch.validate_sampling(250, steps)
                    oracle, _ = episode(ch, cfg, n, seed, steps, goal)
                    with TemporaryDirectory(dir=out) as temp:
                        pending = Path(temp) / oracle_path.name
                        np.savez_compressed(pending, **oracle)
                        sync_file(pending)
                        pending.rename(oracle_path)
                o = load_result(oracle_path)
                assert (
                    int(o["traffic_seed"]) == seed
                    and int(o["channel_index"]) == n
                )
                for key in (
                    "radio_json",
                    "channel_source_json",
                    "slice_ue_assoc",
                    "pkt_incoming",
                    "targets_mbps",
                    "packet_bits",
                    "deadline_us",
                    "strict_deadline",
                    "tti_us",
                    "elapsed_steps",
                ):
                    np.testing.assert_array_equal(m[key], o[key], err_msg=key)
                for name, data in zip(ref.METHODS, (m, o)):
                    row = dict(
                        metodo=name,
                        canal=n,
                        semente=seed,
                        meta_embb=goal,
                        **ref.metrics(data),
                    )
                    if len(rows) < len(old):
                        original = old[len(rows)]
                        assert original["metodo"] == name
                        for key in ("canal", "semente", "meta_embb", "ttis"):
                            assert int(original[key]) == row[key]
                        for key in (
                            "global_mbps",
                            "violacao_global_tti_pct",
                            "embb_falhas",
                            "urllc_falhas",
                            "mmtc_falhas",
                        ):
                            np.testing.assert_allclose(
                                float(original[key]), row[key], rtol=1e-10
                            )
                    rows.append(row)
                if len(rows) == len(old):
                    print(
                        campaign.now(),
                        previous,
                        "pares anteriores conferidos.",
                        flush=True,
                    )
                if len(rows) > len(old):
                    save_table(results, rows)
                    status("avaliando")
                    print(
                        campaign.now(),
                        len(rows) // 2,
                        "pares completos",
                        flush=True,
                    )
                    gc.collect()
            del ch
        assert len(rows) == 320
        summary = ref.aggregate(rows)
        save_table(folder / "resumo.csv", summary)
        from graficos_ic import plot

        plot(folder, summary)
        status("concluido")
        phase = "pacote"
        campaign.export(out, ck, choice)
        sync_file(out / "referencias_helio.zip")
        campaign.state(
            out,
            "concluido",
            checkpoint=str(ck),
            pares=160,
            pacote="referencias_helio.zip",
            retomada=True,
        )
    except BaseException as exc:
        status("falha", repr(exc))
        campaign.state(out, "interrompido", fase=phase, erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    resume(parser.parse_args().saida.resolve(strict=True))
