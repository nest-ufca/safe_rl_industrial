"""Testes adicionais da campanha alfa1, sem treino nem seleção de pesos.
python robustez_alfa1.py execucoes/robustez_alfa1_01 [--aguardar | --retomar | --status]
"""
import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from alfa1_c import CONFIG, COUNTS, GOALS, ORDER, X_LABEL, N, demand, path_for
from carga_ic import configuration, inputs_for, traces
from marlsafe_c import check_pair, paired_traffic, report
from potencia_ic import ROOT, now, read, save, table, write_json
from referencias_ic import metrics, read_policies
from varredura_c import load

PARENT = ROOT / "execucoes/alfa1_c01"
BATCHES = {"novos": list(range(101, 121)), "repeticao": list(range(71, 81))}
TOTAL = sum(map(len, BATCHES.values())) * len(GOALS)
DRAWS = 10000
LABELS = ("MARLSafe", "Oracle-RR")
KEY = "violacao_global_tti_pct"


def seed_for(name, n):
    assert n in BATCHES[name]
    return (20000 if name == "novos" else 30000) + n


def settings():
    data = read(PARENT / "plano.json")
    cfg = data["config_base"]
    assert cfg == yaml.safe_load(
        (ROOT / "env_config" / (CONFIG + ".yml")).read_text(encoding="utf8")
    )
    assert (
        data["alfa"] == 1
        and data["metas"] == list(GOALS)
        and data["passos"] == N == 1000
    )
    assert data["canais"] == BATCHES["repeticao"] and data["reserva"] == [
        91,
        100,
    ]
    assert (
        cfg["channel"]["grid"] == "nr273"
        and cfg["channel"]["scenario"] == "InF-DH"
    )
    assert cfg["channel"]["seed"] == 10 and cfg["radio"]["tx_dbm"] == 30
    for n in BATCHES["repeticao"]:
        st = (Path(data["pasta"]) / f"sim_{n}.mat").stat()
        assert [st.st_size, st.st_mtime_ns] == data["arquivos"][str(n)]
    seeds = {
        str(n): seed_for(name, n) for name in BATCHES for n in BATCHES[name]
    }
    assert len(set(seeds.values())) == 30 and set(seeds.values()).isdisjoint(
        data["sementes"]
    )
    return dict(
        origem=str(PARENT),
        config=cfg,
        pasta=data["pasta"],
        grupos=BATCHES,
        sementes_trafego=seeds,
        metas=list(GOALS),
        ttis=N,
        pares=TOTAL,
        posicoes_novas="uniforme no mesmo galpao",
        bootstrap=DRAWS,
        semente_bootstrap=1773,
        selecao="checkpoint_escolhido.json da campanha alfa1_c01",
        exploracao=False,
    )


def generate_input(n, g, seed):
    cfg, scenarios = configuration()
    assert scenarios["C"] == COUNTS
    cfg["slices"]["slice_req"]["embb"].update(ue_throughput=g, offered_mbps=g)
    a, b = traces(cfg, seed, n, N)
    c, order, pkts = inputs_for(cfg, COUNTS, a, b)
    np.testing.assert_array_equal(order, ORDER)
    return c, pkts


def radio_for(plan, name, n, *, positions=None):
    from channels.quadriga import QuadrigaChannels

    cfg = plan["config"]
    source = cfg["channel"].copy()
    if name == "novos":
        source.update(
            generation_mode="online",
            cache=False,
            directory=None,
            positions_dir=str(positions) if positions is not None else None,
        )
    else:
        os.environ["SIONNA_CHANNEL_DIR"] = plan["pasta"]
    base = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
    base.configure_radio(cfg["basestations"], cfg["radio"])
    base.configure_source(source, 250, N)
    base.episode_channels = base.read_mat_files(n - 1)[:, :, ORDER, :, :]
    base.validate_sampling(250, N)
    info = json.loads(base.source_json)
    assert (
        info["index"] == n
        and info["grid"] == "nr273"
        and info["model"] == "sionna"
    )
    if name == "novos":
        assert info["positions"] == (
            "posUEs" if positions is not None else "uniform"
        )
        assert info["origin"] == "memory"
        assert info["seed_channel"] == int(
            np.random.SeedSequence([10, n]).generate_state(3)[2]
        )
    else:
        with np.load(path_for(PARENT / "oracle", 6, n)) as d:
            assert base.source_json == str(d["channel_source_json"])

    # Ambas as políticas usam a mesma matriz H em memória. Cada TTI
    # recalcula o MCS com base nos PRBs atribuídos pelo método avaliado.
    class SharedChannel(QuadrigaChannels):
        def read_mat_files(self, episode):
            assert episode == n - 1
            for field in (
                "source_json",
                "sample_us",
                "trace_bandwidth_hz",
                "trace_carrier_hz",
                "trace_power_dbm",
                "trace_width_field_hz",
            ):
                setattr(self, field, getattr(base, field))
            return base.episode_channels

    return base, SharedChannel


def pair(folder, policy, radio, n, g, seed, config, pkts, steps=N):
    from avaliar_atrasos_local import evaluate
    from oracle_inter.avaliar import episode

    ch, shared = radio
    o_path = path_for(folder / "oracle", g, n)
    m_path = path_for(folder / "marlsafe", g, n)
    if o_path.exists():
        o = load(o_path)
    else:
        o, _ = episode(
            ch, config, n, seed, steps, g, packet_trace=pkts[:steps]
        )
        o.update(physical_ue_id=ORDER, cenario="C")
    assert str(o["channel_source_json"]) == ch.source_json
    np.testing.assert_array_equal(o["pkt_incoming"], pkts[:steps])
    np.testing.assert_array_equal(
        o["capacity_floors_units"], np.array([20 * g, 30 * 5]) * 250 * 40
    )
    np.testing.assert_array_equal(o["feasible_count"] == 0, o["outage_global"])
    if not o_path.exists() and steps == N:
        save(o_path, lambda f: np.savez_compressed(f, **o), True)
    if m_path.exists():
        m = load(m_path)
    else:
        # O adaptador espera sempre os 1000 TTIs, mesmo no teste curto.
        traffic = paired_traffic(
            n,
            dict(pkt_incoming=pkts, packet_bits=o["packet_bits"], tti_us=250),
        )
        with TemporaryDirectory(dir=folder) as tmp:
            evaluate(
                policy,
                n - 1,
                seed,
                0,
                steps,
                Path(tmp),
                rotate_rr=True,
                channel_class=shared,
                traffic_class=traffic,
                config_name=CONFIG,
                embb_target=g,
                embb_offer=g,
            )
            m = load(Path(tmp) / m_path.name)
        m.update(
            physical_ue_id=ORDER,
            cenario="C",
            channel_index=n,
            traffic_seed=seed,
        )
    if steps == N:
        check_pair(m, o)
    else:
        for k in (
            "physical_ue_id",
            "channel_source_json",
            "radio_json",
            "pkt_incoming",
            "slice_ue_assoc",
            "targets_mbps",
            "packet_bits",
            "deadline_us",
            "strict_deadline",
        ):
            np.testing.assert_array_equal(m[k], o[k], err_msg=k)
        np.testing.assert_allclose(m["inter_observed"][:, 3], 5 / g, atol=1e-6)
    rows = []
    diags = []
    for label, d in zip(LABELS, (m, o)):
        assert int(d["channel_index"]) == n and int(d["traffic_seed"]) == seed
        assert int(d["elapsed_steps"]) == steps and int(d["tti_us"]) == 250
        np.testing.assert_array_equal(d["physical_ue_id"], ORDER)
        for key in ("targets_mbps", "poisson_means_mbps"):
            np.testing.assert_array_equal(d[key], [g, 5, 0.1])
        row = dict(
            metodo=label, meta_embb=g, canal=n, semente=seed, **metrics(d)
        )
        diag = demand(d, g, n, label)
        assert np.isclose(
            diag["tti_capacidade_abaixo"] * 100 / steps,
            row["embb_viol_capacidade_pct"],
        )
        rows.append(row)
        diags.append(diag)
    if not m_path.exists() and steps == N:
        save(m_path, lambda f: np.savez_compressed(f, **m), True)
    return rows, diags


def interval_rows(rows, channels):
    """Cada sorteio retém as seis metas e os dois métodos do mesmo canal."""
    sample = np.random.default_rng(1773).integers(
        len(channels), size=(DRAWS, len(channels))
    )
    lookup = {
        (r["metodo"], int(r["meta_embb"]), int(r["canal"])): r for r in rows
    }
    assert len(lookup) == len(rows) == 2 * len(channels) * len(GOALS)
    results = []
    for g in GOALS:

        def vector(method, key):
            return np.array(
                [float(lookup[method, g, n][key]) for n in channels]
            )

        for metric, unit in (
            (KEY, "pp"),
            ("urllc_falhas_pct", "pp"),
            ("global_mbps", "Mbps"),
            ("urllc_atraso_buffer_ms", "ms"),
        ):
            series = []
            for method in LABELS:
                if metric == "urllc_falhas_pct":
                    a = vector(method, "urllc_falhas") * 100
                    b = vector(method, "urllc_elegiveis")
                else:
                    a = vector(method, metric)
                    b = np.ones_like(a)
                assert np.all(b > 0)
                series.append(
                    (a.sum() / b.sum(), a[sample].sum(1) / b[sample].sum(1))
                )
            (m, mb), (o, ob) = series
            low, high = np.quantile(mb - ob, [0.025, 0.975])
            results.append(
                dict(
                    meta_embb=g,
                    metrica=metric,
                    canais=len(channels),
                    marlsafe=m,
                    oracle_rr=o,
                    diferenca_menos_oracle=m - o,
                    unidade_diferenca=unit,
                    ic95_inf=low,
                    ic95_sup=high,
                )
            )
    return results


def traffic_sensitivity(root, rows):
    with (root / "referencias/por_canal.csv").open(encoding="utf8") as f:
        old = {
            (r["metodo"], int(r["meta_embb"]), int(r["canal"])): r
            for r in csv.DictReader(f)
        }
    assert len(old) == 120
    result = []
    for r in rows:
        label, g, n = r["metodo"], r["meta_embb"], r["canal"]
        a = old[label, g, n]
        assert (
            int(a["semente"]) == 20000 + n and int(r["semente"]) == 30000 + n
        )
        result.append(
            dict(
                metodo=label,
                meta_embb=g,
                canal=n,
                original_pct=float(a[KEY]),
                segunda_pct=r[KEY],
                variacao_pp=r[KEY] - float(a[KEY]),
                variacao_prazo_urllc_pp=r["urllc_falhas_pct"]
                - float(a["urllc_falhas_pct"]),
                variacao_vazao_mbps=r["global_mbps"] - float(a["global_mbps"]),
            )
        )
    return result


def save_group(folder, name, rows, diags):
    from graficos_ic import plot

    summary = report(folder, rows)
    table(folder / "demanda_embb.csv", diags)
    table(folder / "intervalos.csv", interval_rows(rows, BATCHES[name]))
    if name == "repeticao":
        table(
            folder / "mudanca_de_trafego.csv",
            traffic_sensitivity(PARENT, rows),
        )
    assert len(summary) == 12 and all(
        r["canais"] == len(BATCHES[name]) for r in summary
    )
    label = (
        "20 novos canais"
        if name == "novos"
        else "10 canais com nova semente de tráfego"
    )
    plot(folder, summary, xlabel=X_LABEL + "   ·   " + label)


def selected():
    assert read(PARENT / "estado.json")["etapa"] == "concluido"
    assert read(PARENT / "referencias/status.json")["concluidos"] == 60
    decision = read(PARENT / "treino/checkpoint_escolhido.json")
    assert decision["chosen"] == max(
        decision["validations"], key=lambda v: v["mean_reward"]
    )
    ck = Path(decision["chosen"]["checkpoint"]).resolve(strict=True)
    assert str(ck) == read(PARENT / "referencias/plano.json")["checkpoint"]
    return ck


def run(folder, wait, resume):
    if not __debug__:
        raise ValueError("Não desative as verificações do simulador.")
    if resume:
        old = read(folder / "estado.json")
        if old["etapa"] == "concluido":
            return
        import sys

        sys.path.insert(
            0,
            str(
                Path(sys.executable).parents[1]
                / "Lib/site-packages/ray/thirdparty_files"
            ),
        )
        import psutil

        if psutil.pid_exists(old["pid"]) and old["etapa"] != "interrompido":
            raise RuntimeError(
                "Confira o processo da campanha antes de retomar."
            )
    else:
        folder.mkdir(parents=True, exist_ok=False)
    count = 0

    def notify(stage, **fields):
        write_json(
            folder / "estado.json",
            dict(
                etapa=stage,
                atualizado=now(),
                pid=os.getpid(),
                pares_conferidos=count,
                total_pares=TOTAL,
                **fields,
            ),
        )

    try:
        plan = settings()
        if resume:
            assert read(folder / "plano.json") == plan
        else:
            write_json(folder / "plano.json", plan)
        notify("aguardando alfa1_c01")
        print(
            now(),
            "Plano verificado. Aguardando a conclusão de alfa1_c01.",
            flush=True,
        )
        while True:
            state = read(PARENT / "estado.json")
            if state["etapa"] == "concluido":
                break
            if state["etapa"] == "interrompido" or not wait:
                raise RuntimeError(
                    "A campanha de origem ainda não terminou com sucesso."
                )
            time.sleep(90)
        ck = selected()
        selection = folder / "checkpoint.json"
        if selection.exists():
            assert read(selection)["checkpoint"] == str(ck)
        else:
            write_json(selection, dict(checkpoint=str(ck), hora=now()))
        notify("carregando o checkpoint", checkpoint=str(ck))
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        policy = read_policies(ck)
        for name, channels in BATCHES.items():
            group = folder / name
            group.mkdir(exist_ok=True)
            rows = []
            diags = []
            for n in channels:
                seed = seed_for(name, n)
                notify("preparando canal", grupo=name, canal=n, semente=seed)
                radio = radio_for(plan, name, n)
                prev = None
                for g in GOALS:
                    notify(
                        "avaliando",
                        grupo=name,
                        canal=n,
                        semente=seed,
                        meta_embb=g,
                    )
                    config, packets = generate_input(n, g, seed)
                    if prev is not None:
                        np.testing.assert_array_equal(
                            packets[:, 20:], prev[:, 20:]
                        )
                        assert np.all(packets[:, :20] >= prev[:, :20])
                    prev = packets
                    if name == "repeticao":
                        with np.load(path_for(PARENT / "oracle", g, n)) as old:
                            assert not np.array_equal(
                                packets, old["pkt_incoming"]
                            )
                            assert (
                                str(old["channel_source_json"])
                                == radio[0].source_json
                            )
                    records, aux = pair(
                        group, policy, radio, n, g, seed, config, packets
                    )
                    rows.extend(records)
                    diags.extend(aux)
                    count += 1
                    print(now(), count, "/", TOTAL, name, n, g, flush=True)
                del radio
                gc.collect()
                report(group, rows)
                table(group / "demanda_embb.csv", diags)
                notify("canal concluido", grupo=name, canal=n, semente=seed)
            save_group(group, name, rows, diags)
        assert count == TOTAL
        notify("concluido", checkpoint=str(ck))
        print(now(), "Concluído", flush=True)
    except BaseException as exc:
        notify("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--aguardar", action="store_true")
    parser.add_argument("--retomar", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(
            json.dumps(
                dict(read(args.saida / "estado.json"), checagem=now()),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        run(args.saida.resolve(), args.aguardar, args.retomar)
