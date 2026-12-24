"""Avalia um checkpoint MARLSafe e o Oracle RR por pares. Não treina."""
import argparse
import csv
import gc
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SERVICES = ("embb", "urllc", "mmtc")
METHODS = ("MARLSafe", "Oracle-RR")
GOALS = (6, 8, 10, 11, 12, 13, 14, 16)


def metrics(d):
    from metricas_tti import packet_metrics

    from sixg_radio_mgmt.sixg_radio_mgmt.timed_ues import DELIVERED

    out = packet_metrics(d)
    n = int(d["elapsed_steps"])
    bits = d["packet_bits"]
    step = int(d["tti_us"])
    assert (
        n == len(d["capacity_bits"])
        and step == 250
        and not d["overflow_pkts"].any()
    )
    np.testing.assert_array_equal(
        d["pkt_incoming"].sum(0),
        d["pkt_effective_thr"].sum(0)
        + d["dropped_pkts"].sum(0)
        + d["pending_pkts"][-1],
    )
    members = np.asarray(d["slice_ue_assoc"][0])
    if (
        members.shape != (3, len(bits))
        or not np.isin(members, [0, 1]).all()
        or not (members.sum(0) == 1).all()
        or not members.any(1).all()
    ):
        raise ValueError(
            "Esperados três slices não vazios e um serviço por UE"
        )
    count = members.sum(1).astype(int)
    labels = members.argmax(0)

    def by_slice(a):
        return np.column_stack([a[:, labels == i].sum(1) for i in range(3)])

    np.testing.assert_array_equal(
        by_slice(d["rbs_per_ue"]), d["rbs_per_slice"]
    )
    grid = json.loads(str(d["radio_json"]))["resources"]
    assert grid in (100, 273) and np.all(
        d["rbs_per_slice"].sum(axis=1) == grid
    )
    if grid == 273:
        from channels.nr_tbs import bits as tbs_bits

        np.testing.assert_array_equal(
            d["capacity_bits"],
            tbs_bits(d["mcs_per_ue"], d["rbs_per_ue"].astype(int)),
        )
    rate = by_slice(d["pkt_effective_thr"] * bits) / step
    capacity = by_slice(np.rint(d["capacity_bits"] * 40).astype(np.int64))
    low = capacity < np.rint(
        np.r_[d["targets_mbps"][:2], 0] * count * step * 40
    ).astype(np.int64)
    ev = d["packet_events"]
    ue = ev["ue"]
    end = (
        ev["t0"]
        + ((d["deadline_us"] - d["strict_deadline"].astype(int)) // step)[ue]
    )
    missed = (end <= n) & ((ev["status"] != DELIVERED) | (ev["t1"] > end))
    losses = np.zeros((n, 3), np.int64)
    np.add.at(
        losses,
        (end[missed] - 1, labels[ue[missed]]),
        ev["count"][missed],
    )
    flags = low | (losses > 0)
    out.update(
        ttis=n,
        global_mbps=rate.sum(1).mean(),
        violacao_global_tti_pct=100 * flags.any(1).mean(),
    )
    avg_delay = by_slice(d["buffer_latencies"]) / count
    for j, s in enumerate(SERVICES):
        assert int(losses[:, j].sum()) == out[s + "_falhas"]
        out[s + "_mbps_ue"] = rate[:, j].mean() / count[j]
        out[s + "_atraso_buffer_ms"] = avg_delay[:, j].mean()
        out[s + "_violacao_tti_pct"] = 100 * flags[:, j].mean()
        out[s + "_rbs"] = d["rbs_per_slice"][:, j].mean()
        if j < 2:
            out[s + "_viol_capacidade_pct"] = 100 * low[:, j].mean()
        if "intra_actions" in d:
            decision = d["intra_actions"][:, j]
            active = d["rbs_per_slice"][:, j] > 0
            for a, name in enumerate(("rr", "pf", "mt")):
                out[s + "_escolha_" + name + "_pct"] = (
                    100 * float((decision[active] == a).mean())
                    if active.any()
                    else None
                )
    if "outage_global" in d:
        np.testing.assert_array_equal(flags.any(1), d["outage_global"])
        np.testing.assert_array_equal(flags[:, 1], d["outage_urllc"])
        out["outage_global_pct"] = 100 * float(d["outage_global"].mean())
        out["outage_urllc_pct"] = 100 * float(d["outage_urllc"].mean())
    return out


def read_policies(path):
    from avaliar_atrasos_local import ObsPreprocessorConnector, Policy

    pol = Policy.from_checkpoint(str(path))
    if set(pol) != {"inter_slice_sched", "intra_slice_sched"}:
        raise ValueError("Faltam as duas políticas SAC")
    for p in pol.values():
        if (
            not p.config["normalize_actions"]
            or p.get_initial_state()
            or any(
                not item.is_identity()
                for item in p.agent_connectors[ObsPreprocessorConnector]
            )
        ):
            raise ValueError("Checkpoint incompatível")
    return pol


def save_csv(file, rows):
    tmp = file.with_suffix(".tmp")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def aggregate(rows, methods=METHODS):
    from metricas_tti import aggregate_packets

    output = []
    for method in methods:
        for goal in sorted({r["meta_embb"] for r in rows}):
            part = [
                r
                for r in rows
                if r["metodo"] == method and r["meta_embb"] == goal
            ]
            a = dict(
                metodo=method,
                meta_embb=goal,
                canais=len(part),
                ttis=sum(r["ttis"] for r in part),
            )
            for k in part[0]:
                if k in ("canal", "semente", "metodo", "meta_embb", "ttis"):
                    continue
                vals = [r[k] for r in part if r[k] is not None]
                a[k] = float(np.mean(vals)) if vals else None
            a.update(aggregate_packets(part))
            a["global_elegiveis"] = sum(a[s + "_elegiveis"] for s in SERVICES)
            a["global_falhas"] = sum(a[s + "_falhas"] for s in SERVICES)
            a["falhas_global_pacotes_pct"] = (
                100 * a["global_falhas"] / a["global_elegiveis"]
                if a["global_elegiveis"]
                else None
            )
            output.append(a)
    return output


def run(
    out,
    checkpoint,
    folder,
    channels,
    goals,
    steps,
    seed,
    config_name="industrial_ic",
):
    if not __debug__:
        raise ValueError("Use o modo padrão de verificação")
    import torch
    from avaliar_atrasos_local import evaluate
    from oracle_inter.avaliar import episode

    from channels.quadriga import QuadrigaChannels

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = yaml.safe_load(
        (ROOT / "env_config" / (config_name + ".yml")).read_text(
            encoding="utf8"
        )
    )
    folder = folder.resolve(strict=True)
    os.environ["SIONNA_CHANNEL_DIR"] = str(folder)
    assert (
        len(channels) == len(set(channels))
        and len(goals) == len(set(goals))
        and 3 <= steps <= 1000
    )
    assert min(channels) >= 1 and min(goals) > 0 and seed >= 0
    out.mkdir(exist_ok=False, parents=True)
    (out / "plano.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(checkpoint),
                canais=channels,
                metas=goals,
                passos=steps,
                semente_inicial=seed,
                pasta=str(folder),
                config=cfg,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    rows = []

    def status(state, err=None):
        tmp = out / "status.tmp"
        tmp.write_text(
            json.dumps(
                dict(
                    estado=state,
                    pares=len(rows) // 2,
                    total=len(channels) * len(goals),
                    hora=datetime.now()
                    .astimezone()
                    .isoformat(timespec="seconds"),
                    erro=err,
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        tmp.replace(out / "status.json")

    status("avaliando")
    try:
        policies = read_policies(checkpoint)
        for j, n in enumerate(channels):
            ch = QuadrigaChannels(
                100,
                1,
                np.array(cfg["basestations"]["num_available_rbs"]),
                root_path=str(ROOT),
            )
            ch.configure_radio(cfg["basestations"], cfg["radio"])
            ch.configure_source(cfg["channel"], 250, steps)
            ch.episode_channels = ch.read_mat_files(n - 1)
            ch.validate_sampling(250, steps)
            arrivals = None
            for goal in goals:
                path = out / ("meta_" + str(goal))
                for method in METHODS:
                    (path / method).mkdir(exist_ok=True, parents=True)
                filename = f"sim_{n}.npz"
                current = seed + j
                evaluate(
                    policies,
                    n - 1,
                    current,
                    0,
                    steps,
                    path / METHODS[0],
                    rotate_rr=True,
                    config_name=config_name,
                    embb_target=goal,
                )
                oracle, _ = episode(ch, cfg, n, current, steps, goal)
                np.savez_compressed(path / METHODS[1] / filename, **oracle)
                with np.load(
                    path / METHODS[0] / filename, allow_pickle=False
                ) as m:
                    if arrivals is None:
                        arrivals = m["pkt_incoming"]
                    np.testing.assert_array_equal(m["pkt_incoming"], arrivals)
                    np.testing.assert_array_equal(
                        m["targets_mbps"], [goal, 5, 0.1]
                    )
                    for k in (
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
                        np.testing.assert_array_equal(
                            m[k], oracle[k], err_msg=k
                        )
                    for name, data in zip(METHODS, (m, oracle)):
                        rows.append(
                            dict(
                                metodo=name,
                                canal=n,
                                semente=current,
                                meta_embb=goal,
                                **metrics(data),
                            )
                        )
                del oracle
                save_csv(out / "por_canal.csv", rows)
                status("avaliando")
                print(f"{len(rows)//2} pares completos", flush=True)
                gc.collect()
            del ch
        summary = aggregate(rows)
        save_csv(out / "resumo.csv", summary)
        from graficos_ic import plot

        plot(out, summary)
        status("concluido")
    except BaseException as exc:
        status("falha", repr(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saida", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--canais", type=Path, required=True)
    p.add_argument("--sim", type=int, nargs="+", default=list(range(81, 101)))
    p.add_argument("--metas", type=int, nargs="+", default=list(GOALS))
    p.add_argument("--passos", type=int, default=1000)
    p.add_argument("--semente", type=int, default=30081)
    p.add_argument(
        "--config",
        choices=["industrial_ic", "industrial_nr273"],
        default="industrial_ic",
    )
    a = p.parse_args()
    run(
        a.saida,
        a.checkpoint.resolve(strict=True),
        a.canais,
        a.sim,
        a.metas,
        a.passos,
        a.semente,
        a.config,
    )
