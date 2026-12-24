"""Cenário C com oferta média e requisito eMBB iguais. Não altera o agente.
python alfa1_c.py execucoes/alfa1_c01 [--verificar | --status | --retomar]
"""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import campanha_c
import numpy as np
import yaml
from campanha_ic import records
from carga_ic import configuration, inputs_for, traces
from marlsafe_c import (
    CONFIG,
    check_pair,
    paired_classes,
    paired_traffic,
    report,
)
from potencia_ic import CHANNELS, ROOT, N, now, read, save, table, write_json
from referencias_ic import metrics, read_policies
from varredura_c import COUNTS, GOALS, ORDER, audit, load, plan_for
from varredura_c import report as oracle_report

TRAIN = "industrial_nr273_c_alfa1"
FIXED = ROOT / "execucoes/treino_c01"
SWEEP = ROOT / "execucoes/varredura_c01"
X_LABEL = "Meta de capacidade e oferta média eMBB (Mbps/UE)"
OLD = 14


def path_for(parent, g, n):
    return parent / f"meta_{g}" / f"sim_{n}.npz"


def make_plan():
    old = read(SWEEP / "plano.json")
    assert old == plan_for(Path(old["referencia"]))
    assert old["config"] == yaml.safe_load(
        (ROOT / "env_config" / (CONFIG + ".yml")).read_text(encoding="utf8")
    )
    profile = yaml.safe_load(
        (ROOT / "env_config" / (TRAIN + ".yml")).read_text(encoding="utf8")
    )
    req = profile["slices"]["slice_req"]["embb"]
    assert req.pop("oferta_igual_meta") is True and req["offered_mbps"] == 8
    req["offered_mbps"] = OLD
    for k in ("slices", "ues", "radio", "basestations", "simulation"):
        assert profile[k] == old["config"][k], k
    assert (ROOT / "agents/marl_safe.py").is_file()
    ck = campanha_c.audit(FIXED)
    prior = read(FIXED / "referencias/plano.json")
    assert prior["checkpoint"] == str(ck) and prior["config"] == old["config"]
    assert read(FIXED / "estado.json")["etapa"] == "concluido"
    assert (
        prior["atraso_extra"] == 0
        and not prior["explorar"]
        and prior["rr_rotativo"]
    )
    return dict(
        config_base=old["config"],
        perfil_treino=TRAIN,
        pasta=old["pasta"],
        arquivos=old["arquivos"],
        metas=list(GOALS),
        canais=list(CHANNELS),
        sementes=old["sementes"],
        passos=N,
        alfa=1,
        controle_reutilizado=OLD,
        checkpoint_anterior=str(ck),
        oferta_embb_por_meta={str(g): g for g in GOALS},
        treino=[1, 70],
        validacao=[81, 90],
        reserva=[91, 100],
        recompensa="MARLSafe original",
        selecao="episode_reward_mean",
    )


def inputs(n, g):
    # Recria os mesmos fluxos do piloto de 30/40/30 antes da permutação física.
    cfg, scenarios = configuration()
    assert scenarios["C"] == COUNTS
    cfg["slices"]["slice_req"]["embb"].update(ue_throughput=g, offered_mbps=g)
    raw, extra = traces(cfg, 20000 + n, n, N)
    config, order, pkts = inputs_for(cfg, COUNTS, raw, extra)
    np.testing.assert_array_equal(order, ORDER)
    return config, pkts


def check_history(d, n, g, pkt):
    assert int(d["channel_index"]) == n and int(d["traffic_seed"]) == 20000 + n
    assert int(d["elapsed_steps"]) == N and int(d["tti_us"]) == 250
    np.testing.assert_array_equal(d["targets_mbps"], [g, 5, 0.1])
    np.testing.assert_array_equal(d["poisson_means_mbps"], [g, 5, 0.1])
    np.testing.assert_array_equal(d["physical_ue_id"], ORDER)
    np.testing.assert_array_equal(d["pkt_incoming"], pkt)


def demand(d, g, n, label):
    """Diagnóstico paralelo. Nenhum filtro altera a métrica oficial."""
    idx = np.flatnonzero(d["slice_ue_assoc"][0, 0])
    assert len(idx) == 20 and not d["overflow_pkts"].any()
    bits = d["packet_bits"][idx]
    incoming = d["pkt_incoming"][:, idx] * bits
    queue = d["buffer_bits"][:, idx]
    available = incoming + np.vstack([np.zeros(len(idx)), queue[:-1]])
    capacity = d["capacity_bits"][:, idx]
    sent = d["pkt_effective_thr"][:, idx] * bits
    np.testing.assert_array_equal(
        np.minimum(capacity, available), d["served_bits"][:, idx]
    )
    target = int(d["tti_us"]) * g * len(idx)
    low = capacity.sum(1) < target
    short = available.sum(1) < target
    below = sent.sum(1) < target
    return dict(
        metodo=label,
        meta_embb=g,
        canal=n,
        ttis=len(low),
        oferta_embb_mbps_ue=float(incoming.mean() / int(d["tti_us"])),
        tti_chegadas_abaixo=int((incoming.sum(1) < target).sum()),
        tti_demanda_abaixo=int(short.sum()),
        tti_vazao_efetiva_abaixo=int(below.sum()),
        tti_capacidade_abaixo=int(low.sum()),
        tti_capacidade_abaixo_com_pouca_demanda=int((short & low).sum()),
        tti_capacidade_abaixo_mas_cobre_demanda=int(
            (low & (capacity.sum(1) >= available.sum(1))).sum()
        ),
        tti_vazao_abaixo_com_capacidade_suficiente=int((below & ~low).sum()),
    )


def preflight(plan):
    assert plan["metas"] == list(GOALS) and plan["alfa"] == 1
    # A única carga reaproveitável é a de 14 Mbps. Confere todos os fluxos,
    # incluindo a igualdade dos outros serviços e a inclusão dos fluxos eMBB.
    totals = {g: [] for g in GOALS}
    control = []
    for n in CHANNELS:
        o = load(path_for(SWEEP, OLD, n))
        m = load(path_for(FIXED / "referencias", OLD, n))
        check_pair(m, o)
        prev = None
        for g in GOALS:
            cfg, pkt = inputs(n, g)
            assert cfg["slices"]["slice_req"]["embb"]["offered_mbps"] == g
            np.testing.assert_array_equal(
                pkt[:, 20:], o["pkt_incoming"][:, 20:]
            )
            if prev is not None:
                assert np.all(pkt[:, :20] >= prev) and np.any(
                    pkt[:, :20] > prev
                )
            prev = pkt[:, :20]
            totals[g].append(prev.sum(1))
            if g == OLD:
                for label, d in (("Oracle-RR", o), ("MARLSafe", m)):
                    check_history(d, n, g, pkt)
                    control.append(demand(d, g, n, label))
    result = []
    for g in GOALS:
        incoming = np.concatenate(totals[g])
        # 10 000 bits/pacote, 250 microssegundos, 20 usuários eMBB.
        rate = incoming * 10000 / (250 * 20)
        result.append(
            dict(
                meta_embb=g,
                ttis=len(rate),
                oferta_media_mbps_ue=float(rate.mean()),
                tti_chegadas_abaixo=int((rate < g).sum()),
                tti_sem_chegadas=int((rate == 0).sum()),
            )
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    for label in ("Oracle-RR", "MARLSafe"):
        part = [r for r in control if r["metodo"] == label]
        print(
            label,
            {
                k: sum(r[k] for r in part)
                for k in part[0]
                if k.startswith("tti")
            },
            flush=True,
        )
    return result, control


def oracle_run(folder, plan):
    from oracle_inter.avaliar import episode

    from channels.quadriga import QuadrigaChannels

    cfg = plan["config_base"]
    ch = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
    ch.configure_radio(cfg["basestations"], cfg["radio"])
    ch.configure_source(cfg["channel"], 250, N)
    results = {}
    for n in CHANNELS:
        ctrl = load(path_for(SWEEP, OLD, n))
        ch.episode_channels = None
        for g in GOALS:
            config, pkts = inputs(n, g)
            dest = path_for(folder, g, n)
            if dest.exists():
                d = load(dest)
            elif g == OLD:
                d = ctrl
            else:
                if ch.episode_channels is None:
                    ch.episode_channels = ch.read_mat_files(n - 1)[
                        :, :, ORDER, :, :
                    ]
                    ch.validate_sampling(250, N)
                    assert ch.source_json == str(ctrl["channel_source_json"])
                d, _ = episode(
                    ch, config, n, 20000 + n, N, g, packet_trace=pkts
                )
                d.update(physical_ue_id=ORDER, cenario="C")
            check_history(d, n, g, pkts)
            for k in (
                "channel_source_json",
                "radio_json",
                "slice_ue_assoc",
                "deadline_us",
                "strict_deadline",
            ):
                np.testing.assert_array_equal(d[k], ctrl[k])
            entry = audit(d, n, g, None)
            entry["oferta_nominal_mbps"] = 20 * g + 152.5
            if not dest.exists():
                save(
                    dest,
                    lambda f, values=d: np.savez_compressed(f, **values),
                    True,
                )
            results[g, n] = entry
            oracle_report(folder, results)
            notify(folder, len(results), n, g)
            del d
    assert len(results) == 60
    del ch
    gc.collect()


def notify(folder, count, n, g):
    write_json(
        folder / "status.json",
        dict(
            hora=now(),
            estado="avaliando",
            concluidos=count,
            total=60,
            ultimo_canal=n,
            ultima_meta=g,
            pid=os.getpid(),
        ),
    )
    print(now(), folder.name, count, "/ 60", n, g, flush=True)


def finish(folder):
    write_json(
        folder / "status.json",
        dict(hora=now(), estado="concluido", concluidos=60, total=60),
    )


def compare(folder, oracle, plan, checkpoint, old):
    import torch
    from avaliar_atrasos_local import evaluate
    from graficos_ic import plot

    torch.set_num_threads(1)
    policies = read_policies(checkpoint)
    rows = []
    diagnostics = []
    for n in CHANNELS:
        channel = None
        for g in GOALS:
            o = load(path_for(oracle, g, n))
            dest = path_for(folder, g, n)
            if dest.is_file():
                m = load(dest)
            elif old and g == OLD:
                m = load(path_for(FIXED / "referencias", g, n))
            else:
                if channel is None:
                    channel, traffic = paired_classes(plan, n, o)
                else:
                    traffic = paired_traffic(n, o)
                with TemporaryDirectory(dir=folder) as tmp:
                    evaluate(
                        policies,
                        n - 1,
                        20000 + n,
                        0,
                        N,
                        Path(tmp),
                        rotate_rr=True,
                        channel_class=channel,
                        traffic_class=traffic,
                        config_name=CONFIG,
                        embb_target=g,
                        embb_offer=g,
                    )
                    m = load(Path(tmp) / dest.name)
                m.update(
                    physical_ue_id=ORDER,
                    cenario="C",
                    channel_index=n,
                    traffic_seed=20000 + n,
                )
            check_pair(m, o)
            for label, d in (("MARLSafe", m), ("Oracle-RR", o)):
                check_history(d, n, g, o["pkt_incoming"])
                row = dict(
                    metodo=label,
                    meta_embb=g,
                    canal=n,
                    semente=20000 + n,
                    **metrics(d),
                )
                diag = demand(d, g, n, label)
                assert np.isclose(
                    diag["tti_capacidade_abaixo"] * 100 / N,
                    row["embb_viol_capacidade_pct"],
                )
                diagnostics.append(diag)
                rows.append(row)
            if not dest.exists():
                save(
                    dest,
                    lambda f, values=m: np.savez_compressed(f, **values),
                    True,
                )
            summary = report(folder, rows)
            table(folder / "demanda_embb.csv", diagnostics)
            notify(folder, len(rows) // 2, n, g)
            del m, o
        del channel
        gc.collect()
    assert len(summary) == 12 and all(r["canais"] == 10 for r in summary)
    plot(folder, summary, xlabel=X_LABEL)
    return summary


def summary_calibration(folder):
    with (folder / "resumo.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12 and all(
        int(r["canais"]) == len(CHANNELS) for r in rows
    )
    with (folder / "demanda_embb.csv").open(encoding="utf8") as stream:
        diag = list(csv.DictReader(stream))
    assert len(diag) == 120
    result = []
    for row in rows:
        key = (row["metodo"], int(row["meta_embb"]))
        part = [r for r in diag if (r["metodo"], int(r["meta_embb"])) == key]
        assert {int(r["canal"]) for r in part} == set(CHANNELS) and len(
            part
        ) == 10
        totals = {
            s: sum(int(r[s]) for r in part)
            for s in part[0]
            if s.startswith("tti")
        }
        result.append(
            dict(
                metodo=key[0],
                meta_embb=key[1],
                oferta_media_mbps_ue=np.mean(
                    [float(r["oferta_embb_mbps_ue"]) for r in part]
                ),
                violacao_global_pct=float(row["violacao_global_tti_pct"]),
                falhas_urllc_pct=float(row["urllc_falhas_pct"]),
                **totals,
            )
        )
    table(folder / "demanda_resumo.csv", result)
    return result


def calibration(out):
    vals = summary_calibration(out / "preliminar")
    rows = []
    for g in GOALS:
        m, o = [r for r in vals if r["meta_embb"] == g]
        assert m["metodo"] == "MARLSafe" and o["metodo"] == "Oracle-RR"
        oracle = o["violacao_global_pct"]
        prev = m["violacao_global_pct"]
        rows.append(
            dict(
                meta_mbps_ue=g,
                oracle_pct=oracle,
                marlsafe_anterior_pct=prev,
                oracle_ate_10_pct=oracle <= 10,
                diferenca_pp=prev - oracle,
            )
        )
    table(out / "calibracao.csv", rows)
    print(
        now(),
        "Metas com Oracle até 10%",
        [r["meta_mbps_ue"] for r in rows if r["oracle_ate_10_pct"]],
        flush=True,
    )


def fit(out):
    train = out / "treino"
    if (train / "checkpoint_escolhido.json").is_file():
        pass
    elif not train.exists():
        campanha_c.run_child(
            out,
            "simu_marl_industrial.py",
            ["--config", TRAIN, "--train-output", train],
            "treino.log",
        )
    else:
        from retomar_treino_c import archive_and_align, inspect_checkpoint

        root, ck, start, keep, replay = inspect_checkpoint(out, TRAIN)
        snapshot = archive_and_align(out, keep)
        info = dict(
            checkpoint=str(ck),
            episodios_restaurados=start,
            copia=str(snapshot),
            replay_salvo=replay,
        )
        write_json(out / f"retomada_{snapshot.stem}.json", info)
        campanha_c.run_child(
            out,
            "alfa1_c.py",
            [out, "--restaurar-ray", root, ck, start],
            "treino.log",
        )
    ck = campanha_c.audit(out)
    assert read(train / "divisao.json")["config"] == TRAIN
    for phase in ("treino", "validacao"):
        assert all(
            r["oferta_embb"] == r["meta_embb"] for r in records(out, phase)
        )
    return ck


def run(out, resume):
    if not __debug__:
        raise RuntimeError("Execute sem -O para manter a auditoria.")
    if resume:
        state = read(out / "estado.json")
        if state["etapa"] == "concluido":
            return show(out)
        import psutil

        if (
            psutil.pid_exists(state["pid"])
            and state["etapa"] != "interrompido"
        ):
            raise RuntimeError(
                "Há um processo com o PID da campanha. Confira o estado antes de retomar."
            )
    else:
        out.mkdir(parents=True, exist_ok=False)

    def state(phase, **extra):
        write_json(
            out / "estado.json",
            dict(
                etapa=phase,
                atualizado=now(),
                pid=os.getpid(),
                treino_total=210,
                validacao_total=180,
                comparacoes=60,
                **extra,
            ),
        )
        print(now(), phase, flush=True)

    phase = "verificacao"
    try:
        state(phase)
        plan = make_plan()
        os.environ["SIONNA_CHANNEL_DIR"] = plan["pasta"]
        if (out / "plano.json").exists():
            assert (
                read(out / "plano.json") == plan
            ), "O plano ou os dados mudaram"
        else:
            write_json(out / "plano.json", plan)
        offers, control = preflight(plan)
        table(out / "chegadas.csv", offers)
        table(out / "controle_14.csv", control)
        for phase in ("oracle", "preliminar", "treino", "referencias"):
            state(phase)
            if phase == "treino":
                ck = fit(out)
                continue
            folder = out / phase
            folder.mkdir(exist_ok=True)
            step = dict(plan)
            step["config"] = plan["config_base"]
            if phase != "oracle":
                step["checkpoint"] = (
                    str(ck)
                    if phase == "referencias"
                    else plan["checkpoint_anterior"]
                )
            if (folder / "plano.json").exists():
                assert read(folder / "plano.json") == step
            else:
                write_json(folder / "plano.json", step)
            if not (
                (folder / "status.json").exists()
                and read(folder / "status.json")["estado"] == "concluido"
            ):
                if phase == "oracle":
                    oracle_run(folder, step)
                else:
                    compare(
                        folder,
                        out / "oracle",
                        step,
                        Path(step["checkpoint"]),
                        phase == "preliminar",
                    )
                finish(folder)
            if phase == "preliminar":
                calibration(out)
        summary_calibration(out / "referencias")
        state("concluido", checkpoint=str(ck))
    except BaseException as exc:
        state("interrompido", fase_erro=phase, erro=repr(exc))
        raise


def show(out):
    state = read(out / "estado.json")
    state["checagem"] = now()
    for phase in ("oracle", "preliminar", "referencias"):
        f = out / phase / "status.json"
        if f.exists():
            state[phase] = read(f)
    for phase in ("treino", "validacao"):
        data = records(out, phase)
        state[phase] = len(data)
        if data:
            state["ultimo_" + phase] = data[-1]
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    group = parser.add_mutually_exclusive_group()
    for name in ("status", "verificar", "retomar"):
        group.add_argument("--" + name, action="store_true")
    group.add_argument("--restaurar-ray", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.saida.resolve()
    if args.status:
        show(out)
    elif args.verificar:
        preflight(make_plan())
    elif args.restaurar_ray:
        from retomar_treino_c import fit as restore

        root, ck, start = args.restaurar_ray
        restore(out, Path(root), Path(ck), int(start))
    else:
        run(out, args.retomar)
