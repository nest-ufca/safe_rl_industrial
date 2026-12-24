"""Avalia o Oracle inter-slice no cenário industrial Sionna, sem treinamento."""
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import yaml

from .model import SCALE, SLICES, TTI_US, Oracle, snapshot

ROOT = Path(__file__).resolve().parents[1]


def episode(
    channel, cfg, index, seed, steps, goal, *, packet_trace=None, escolha=False
):
    from metricas_tti import packet_metrics

    from sixg_radio_mgmt.sixg_radio_mgmt.timed_ues import DELIVERED, TimedUEs
    from traffics.industrial import IndustrialTraffic

    req = dict(cfg["slices"]["slice_req"])
    req["embb"] = dict(req["embb"], ue_throughput=goal)
    counts = [req[s]["number_ues"] for s in SLICES]
    users = sum(counts)
    link = channel.link
    if (
        users != 100
        or cfg["simulation"]["tti_us"] != TTI_US
        or (link.resources, link.width) not in ((100, 1e6), (273, 360000))
        or link.mcs_block_bits is None
    ):
        raise ValueError(
            "Esperados 100 UEs, 100 recursos de 1 MHz ou 273 PRBs de 360 kHz, MCS e TTI de 250 µs"
        )
    if any(
        req[s]["arrival_model"] not in ("poisson_packets", "periodic")
        or "offered_mbps" not in req[s]
        for s in SLICES
    ):
        raise ValueError(
            "Especifique a carga por slice e use um gerador de pacotes inteiros"
        )
    q = TimedUEs(users, TTI_US, cfg["ues"], req)
    if packet_trace is None:
        traffic = IndustrialTraffic(
            users, np.random.default_rng(seed), tti_us=TTI_US
        )
    else:
        # Um traço permite conservar as chegadas dos mesmos UEs ao mudar o mix.
        packet_trace = np.asarray(packet_trace)
        if (
            packet_trace.shape != (steps, users)
            or packet_trace.dtype.kind not in "iu"
            or (packet_trace < 0).any()
        ):
            raise ValueError(
                "Esperadas chegadas inteiras não negativas por TTI e UE"
            )
    if escolha:
        if link.resources != 273 or not link.nr273:
            raise ValueError(
                "O Oracle com escolha usa o perfil NR de 273 PRBs"
            )
        from .escolha import ChoiceOracle
    solver = ChoiceOracle if escolha else Oracle
    oracle = solver(
        counts,
        link.resources,
        goal,
        req["urllc"]["ue_throughput"],
        link.mcs_block_bits,
        link.mcs_bler_target,
    )
    cursor = np.zeros(3, dtype=np.int32)
    members = np.repeat(np.eye(3, dtype=np.int8), counts, axis=1)
    schedule = np.zeros((1, users, link.resources))
    data = {}
    channel.mcs_history.clear()

    for t in range(steps):
        if packet_trace is None:
            rates = traffic.step(members, req, t, index - 1)
        else:
            rates = packet_trace[t] * q.pkt_sizes * (1e6 / TTI_US)
        packets = rates * TTI_US / 1e6 / q.pkt_sizes
        arrivals = np.rint(packets).astype(np.int64)
        if not np.allclose(packets, arrivals, rtol=0, atol=1e-10):
            raise ValueError("A fonte precisa gerar pacotes inteiros por TTI")
        h = channel.episode_channels[0, :, :, :, t].transpose(1, 2, 0)
        start = perf_counter_ns()
        answer = oracle.solve(link.snr(h), snapshot(q, arrivals), cursor)
        elapsed = perf_counter_ns() - start
        schedule.fill(0)
        schedule[
            0,
            np.repeat(np.arange(users), answer.per_ue),
            np.arange(link.resources),
        ] = 1
        # Aplicar a ação na implementação original de MCS e FIFO e conferir a previsão.
        efficiency = channel.calc_spectral_eff(schedule, t)
        obs = q.step(
            schedule,
            rates,
            efficiency,
            [link.bandwidth_hz],
            [link.resources],
            transport_bits=channel.transport_bits,
        )
        if (
            not np.array_equal(obs["pkt_incoming"], arrivals)
            or obs["overflow_pkts"].any()
        ):
            raise RuntimeError(f"Admissão divergente no TTI {t}")
        for actual, predicted in (
            (obs["capacity_bits"], answer.capacity),
            (obs["served_bits"], answer.served),
            (obs["pkt_effective_thr"] * q.pkt_sizes, answer.delivered),
        ):
            if not np.allclose(
                members @ actual * SCALE, predicted, atol=1e-4, rtol=0
            ):
                raise RuntimeError(f"Rádio ou fila divergente no TTI {t}")
        obs.update(
            rr_cursor=cursor,
            rbs_per_slice=answer.quotas,
            rbs_per_ue=answer.per_ue,
            qos_capacity_units=answer.capacity,
            due_pkts=answer.due,
            missed_pkts=answer.missed,
            feasible_count=np.int32(answer.feasible),
            outage_global=np.bool_(answer.outage_global),
            outage_urllc=np.bool_(answer.outage_urllc),
            decision_ns=np.int64(elapsed),
        )
        if escolha:
            oracle.observe(obs, schedule, efficiency)
            obs.update(intra_actions=answer.actions, rr_used=answer.used_rr)
        else:
            obs["feasible_urllc_count"] = np.int32(answer.feasible_urllc)
        if not data:
            data = {
                k: np.empty((steps, *v.shape), dtype=v.dtype)
                for k, v in obs.items()
            }
        for key, value in obs.items():
            data[key][t] = value
        cursor = (
            answer.next_cursor
            if escolha
            else (cursor + answer.quotas) % oracle.counts
        )

    data.update(q.export())
    data.update(channel.radio_export())
    data.update(
        slice_ue_assoc=np.broadcast_to(members, (steps, *members.shape)),
        targets_mbps=np.array(
            [goal, req["urllc"]["ue_throughput"], req["mmtc"]["ue_throughput"]]
        ),
        capacity_floors_units=np.array(oracle.floors, dtype=np.int64),
        policy="oracle_inter_qos_escolha"
        if escolha
        else "oracle_inter_qos_rr",
        traffic_seed=seed,
        channel_index=index,
        tti_candidates=len(oracle.quotas),
        units_per_bit=SCALE,
    )
    if escolha:
        data.update(
            rr_cursor_end=cursor,
            intra_labels=np.array(["RR", "PF", "MT"]),
            nominal_actions_per_tti=27 * len(oracle.quotas),
        )
    metrics = packet_metrics(data)
    # Recontar todas as perdas a partir das datas de chegada e entrega.
    # Uma falha pertence ao último TTI permitido, ainda que haja entrega tardia.
    events = data["packet_events"]
    ue = events["ue"]
    ends = (
        events["t0"] + ((q.deadline_us - q.strict.astype(int)) // TTI_US)[ue]
    )
    failed = (ends <= steps) & (
        (events["status"] != DELIVERED) | (events["t1"] > ends)
    )
    expected = np.zeros((steps, 3), dtype=np.int64)
    np.add.at(
        expected,
        (ends[failed] - 1, members.argmax(0)[ue[failed]]),
        events["count"][failed],
    )
    if not np.array_equal(expected, data["missed_pkts"]):
        raise RuntimeError("Prazos previstos divergem dos eventos FIFO")
    failed_count = sum(metrics[s + "_falhas"] for s in SLICES)
    eligible_count = sum(metrics[s + "_elegiveis"] for s in SLICES)
    metrics.update(
        global_falhas=failed_count,
        global_elegiveis=eligible_count,
        global_pacotes_pct=100 * failed_count / eligible_count
        if eligible_count
        else None,
    )
    metrics.update(summarize(data, oracle))
    return data, metrics


def summarize(data, oracle):
    membership = data["slice_ue_assoc"][0]
    rate = (
        (data["pkt_effective_thr"] * data["packet_bits"])
        @ membership.T
        / TTI_US
    )
    cap = data["qos_capacity_units"]
    below = cap[:, :2] < oracle.floors
    misses = data["missed_pkts"] > 0
    out = data["outage_global"]
    critical = data["outage_urllc"]
    if not np.array_equal(
        out, below.any(1) | misses.any(1)
    ) or not np.array_equal(critical, below[:, 1] | misses[:, 1]):
        raise RuntimeError(
            "A alocação escolhida contradiz a viabilidade das cotas"
        )
    result = dict(
        ttis=len(out),
        cotas_por_tti=len(oracle.quotas),
        outage_global_ttis=int(out.sum()),
        outage_global_pct=float(100 * out.mean()),
        outage_urllc_ttis=int(critical.sum()),
        outage_urllc_pct=float(100 * critical.mean()),
        todos_atendidos_ttis=int((~out).sum()),
        apenas_outage_global_ttis=int((out & ~critical).sum()),
        global_mbps=float(rate.sum(1).mean()),
        servico_global_mbps=float(data["served_bits"].sum(1).mean() / TTI_US),
        decisao_media_ms=float(data["decision_ns"].mean() / 1e6),
    )
    for i, s in enumerate(SLICES):
        n = oracle.counts[i]
        result[s + "_mbps_por_ue"] = float(rate[:, i].mean() / n)
        result[s + "_capacidade_mbps_ue"] = float(
            cap[:, i].mean() / (n * TTI_US * SCALE)
        )
        result[s + "_rbs_medio"] = float(data["rbs_per_slice"][:, i].mean())
        result[s + "_prazos_perdidos_ttis"] = int(misses[:, i].sum())
        result[s + "_atraso_medio_ms"] = float(
            data["buffer_latencies"][:, membership[i].astype(bool)].mean()
        )
        if i < 2:
            result[s + "_viol_capacidade_pct"] = float(
                100 * below[:, i].mean()
            )
    return result


def run(args):
    from channels.quadriga import QuadrigaChannels

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if cfg["channel"]["model"] != "sionna":
        raise ValueError("Use uma configuração Sionna")
    if args.pasta_canais:
        folder = str(args.pasta_canais.resolve(strict=True))
        cfg["channel"].update(
            directory=folder, generation_mode="offline", cache=False
        )
        os.environ["SIONNA_CHANNEL_DIR"] = folder
    maximum = cfg["simulation"]["max_number_steps"]
    steps = maximum if args.passos is None else args.passos
    if not 1 <= steps <= maximum or args.semente < 0:
        raise ValueError("Passos ou semente inválidos")
    goals = args.metas or [cfg["slices"]["slice_req"]["embb"]["ue_throughput"]]
    if (
        not np.all(np.isfinite(goals))
        or min(goals) < 0
        or len(set(goals)) != len(goals)
        or min(args.canais) < 1
        or len(set(args.canais)) != len(args.canais)
    ):
        raise ValueError(
            "Canais positivos e metas não negativas, sem repetições"
        )
    ch = QuadrigaChannels(
        100,
        1,
        np.array(cfg["basestations"]["num_available_rbs"]),
        root_path=str(ROOT),
    )
    ch.configure_radio(cfg["basestations"], cfg["radio"])
    ch.configure_source(cfg["channel"], TTI_US, steps)
    out = args.saida
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(
        config=cfg,
        metas_embb=goals,
        canais=args.canais,
        passos=steps,
        sementes=[args.semente + j for j in range(len(args.canais))],
    )
    (out / "plano.json").write_text(
        json.dumps(plan, indent=2, allow_nan=False), encoding="utf8"
    )

    def status(state, done, error=None):
        item = dict(
            estado=state,
            concluidos=done,
            total=len(args.canais) * len(goals),
            hora=datetime.now().astimezone().isoformat(timespec="seconds"),
            erro=error,
        )
        temp = out / "status.tmp"
        temp.write_text(json.dumps(item, indent=2), encoding="utf8")
        temp.replace(out / "status.json")

    done = 0
    status("em andamento", done)
    try:
        with (out / "por_canal.csv").open(
            "x", encoding="utf8", newline=""
        ) as file:
            for n, seed in zip(args.canais, plan["sementes"]):
                ch.episode_channels = ch.read_mat_files(n - 1)
                ch.validate_sampling(TTI_US, steps)
                reference = None
                for goal in goals:
                    data, metrics = episode(ch, cfg, n, seed, steps, goal)
                    if reference is None:
                        reference = data["pkt_incoming"]
                    elif not np.array_equal(reference, data["pkt_incoming"]):
                        raise RuntimeError("As metas alteraram as chegadas")
                    path = out / ("meta_" + str(goal).replace(".", "p"))
                    path.mkdir(exist_ok=True)
                    np.savez_compressed(path / f"sim_{n}.npz", **data)
                    row = dict(
                        canal=n,
                        semente=seed,
                        meta_embb_mbps_ue=goal,
                        **metrics,
                    )
                    if done == 0:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    done += 1
                    status("em andamento", done)
                    print(
                        f"sim_{n} | meta {goal} | {steps} TTIs | {done} concluídos",
                        flush=True,
                    )
                ch.episode_channels = np.empty([])
        status("concluido", done)
    except BaseException as exc:
        status("interrompido", done, repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path, help="Nova pasta de resultados")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "env_config/industrial_sionna.yml",
    )
    parser.add_argument(
        "--pasta-canais",
        type=Path,
        help="Usar .mat existentes em modo offline",
    )
    parser.add_argument(
        "--canais",
        type=int,
        nargs="+",
        default=[71],
        help="Índices de sim_N, a partir de 1",
    )
    parser.add_argument(
        "--metas",
        type=float,
        nargs="+",
        help="Taxas requeridas eMBB em Mbps/UE",
    )
    parser.add_argument(
        "--passos", type=int, help="TTIs por episódio. Padrão do YAML"
    )
    parser.add_argument(
        "--semente",
        type=int,
        default=15,
        help="Tráfego do primeiro canal. Soma 1 por canal",
    )
    run(parser.parse_args())
