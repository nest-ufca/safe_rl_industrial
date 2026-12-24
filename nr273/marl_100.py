"""100 canais por requisito no cenário C. Não treina nem escolhe novos pesos.
python -B -u marl_100.py execucoes/marl_100_01 [--verificar | --status | --retomar]
Requer o Python do MARLSafe e o Numba usado por oracle_inter.escolha.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from marl_23 import GOALS, GROUPS, KEY, LABELS, N, audit, oracle_path, report
from marlsafe_c import CONFIG, check_pair, paired_traffic
from oracle_inter.avaliar import episode
from potencia_ic import ROOT, now, read, save, table, write_json
from referencias_ic import metrics, read_policies
from robustez_alfa1 import ORDER, generate_input, path_for, radio_for, settings
from varredura_c import load

BASE = ROOT / "execucoes/marl_23_01"
REF = BASE / "referencias"
OLD = GROUPS["originais"] + GROUPS["novos"]
NEW = list(range(121, 191))
TOTAL = len(GOALS) * len(NEW)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def previous():
    """Lê apenas os resultados já pareados da campanha concluída."""
    assert read(BASE / "estado.json")["etapa"] == "concluido"
    assert read(REF / "status.json")["concluidos"] == len(OLD) * len(GOALS)
    with (REF / "por_canal.csv").open(encoding="utf-8-sig") as stream:
        rows = [
            {
                k: (v if k == "metodo" else json.loads(v) if v else None)
                for k, v in r.items()
            }
            for r in csv.DictReader(stream)
        ]
    # O CSV consolidado possui duas colunas exclusivas do Oracle.
    # MARLSafe nao mede outage. Uma celula vazia nao e uma taxa de zero.
    for r in rows:
        if r["metodo"] == LABELS[0]:
            for key in ("outage_global_pct", "outage_urllc_pct"):
                value = r.pop(key, None)
                assert value is None
    keys = {(r["canal"], r["meta_embb"], r["metodo"]) for r in rows}
    assert len(rows) == len(keys) and keys == {
        (n, g, m) for n in OLD for g in GOALS for m in LABELS
    }
    assert all(
        r["ttis"] == N and r["semente"] == 20000 + r["canal"] for r in rows
    )
    return rows


def plan():
    ck = audit(BASE)
    assert read(REF / "checkpoint.json")["checkpoint"] == str(ck)
    assert len(set(OLD + NEW)) == 100 and set(OLD + NEW).isdisjoint(
        [*range(1, 71), *range(81, 101)]
    )
    assert GOALS == (10, 12, 14, 16, 18, 20, 22, 23) and N == 1000
    hashes = read(ROOT / "execucoes/oracle_escolha_01/plano.json")["codigo"]
    for name, h in hashes.items():
        if fingerprint(ROOT / name) != h:
            raise ValueError("Versão do piloto alterada em " + name)
    for name in (
        "marl_100.py",
        "marl_23.py",
        "robustez_alfa1.py",
        "channels/channel_source.py",
        "traffics/industrial.py",
        "avaliar_atrasos_local.py",
        "agents/marl_safe.py",
        "gerador_sionna/gerar.py",
    ):
        hashes[name] = fingerprint(ROOT / name)
    cfg = settings()["config"]
    cfg["channel"].update(
        generation_mode="online",
        cache=False,
        positions_dir=None,
        directory=None,
    )
    return dict(
        config=cfg,
        perfil="C",
        metas=list(GOALS),
        ttis=N,
        checkpoint=str(ck),
        pesos={
            name: fingerprint(ck / "policies" / name / "policy_state.pkl")
            for name in ("inter_slice_sched", "intra_slice_sched")
        },
        origem=str(REF),
        csv_origem_sha256=fingerprint(REF / "por_canal.csv"),
        codigo=hashes,
        canais_anteriores=OLD,
        canais_adicionais=NEW,
        canais_reservados=list(range(91, 101)),
        metodos=list(LABELS),
        treinamento=False,
        exploracao=False,
        atraso_tti=0,
        posicoes_adicionais="uniformes InF-DH, uma geometria por índice",
        pares_novos=TOTAL,
        pares_finais=800,
        semente_canal=10,
        semente_trafego="20000 + canal",
        oferta_embb_mbps_ue=list(GOALS),
        base_camadas=80,
        unidade_mbps=0.25,
        extensao="default_rng([20000+n,273,2]), 24 x 1000 x 20, primeiras 8 ou 12 camadas",
        bootstrap_pareado_por_canal=10000,
        semente_bootstrap=1773,
    )


def inputs(n):
    """Mesmas chegadas usadas na faixa 10–20 e na extensão de 22 e 23."""
    seed = 20000 + n
    prev = None
    base_cfg = base = extra = None
    for g in GOALS:
        if g <= 20:
            case, packets = generate_input(n, g, seed)
            if g == 20:
                base_cfg, base = case, packets
                req = case["slices"]["slice_req"]["embb"]
                assert (
                    req["paired_unit_mbps"] == 0.25
                    and req["paired_layers"] == 80
                )
                rng = np.random.default_rng([seed, 273, 2])
                extra = rng.poisson(
                    0.25 * 250 / (8 * req["packet_bytes"]), size=(24, N, 20)
                )
        else:
            assert (
                base_cfg is not None and base is not None and extra is not None
            )
            case = deepcopy(base_cfg)
            e = case["slices"]["slice_req"]["embb"]
            e.pop("paired_layers")
            e.pop("paired_unit_mbps")
            e.update(ue_throughput=g, offered_mbps=g)
            packets = base.copy()
            packets[:, :20] += extra[: 4 * (g - 20)].sum(axis=0)
        if prev is not None:
            np.testing.assert_array_equal(packets[:, 20:], prev[:, 20:])
            assert (packets[:, :20] >= prev[:, :20]).all() and (
                packets[:, :20] > prev[:, :20]
            ).any()
        yield g, case, packets
        prev = packets


def verify_inputs():
    # Reproduzir as chegadas em dois canais já medidos, sem simular decisões.
    for group, n in (("originais", 71), ("novos", 101)):
        for g, _, packets in inputs(n):
            with np.load(oracle_path(group, n, g), allow_pickle=False) as d:
                np.testing.assert_array_equal(d["pkt_incoming"], packets)
    print("Chegadas conferidas nos 16 casos de controle.", flush=True)


def paths(folder, n, g):
    return tuple(
        path_for(folder / k, g, n) for k in ("marlsafe", "oracle_escolha")
    )


def pair(
    folder,
    policies,
    radio,
    n,
    g,
    cfg,
    packets,
    *,
    positions="uniform",
    only_oracle=False,
):
    from avaliar_atrasos_local import evaluate

    mp, op = paths(folder, n, g)
    seed = 20000 + n
    if op.exists():
        o = load(op)
    else:
        o, _ = episode(
            radio[0], cfg, n, seed, N, g, packet_trace=packets, escolha=True
        )
        o.update(physical_ue_id=ORDER, cenario="C")
        if g > 20:
            o.update(
                extra_seed=np.array([seed, 273, 2]),
                extra_layers=(g - 20) * 4,
                extra_unit_mbps=0.25,
            )
    assert str(o["policy"]) == "oracle_inter_qos_escolha"
    assert int(o["nominal_actions_per_tti"]) == 1017225
    np.testing.assert_array_equal(o["pkt_incoming"], packets)
    np.testing.assert_array_equal(
        o["capacity_floors_units"], np.array([20 * g, 30 * 5]) * 250 * 40
    )
    np.testing.assert_array_equal(o["feasible_count"] == 0, o["outage_global"])
    after = (o["rr_cursor"] + o["rbs_per_slice"] * o["rr_used"]) % [20, 30, 50]
    np.testing.assert_array_equal(after[:-1], o["rr_cursor"][1:])
    np.testing.assert_array_equal(after[-1], o["rr_cursor_end"])
    if radio is not None:
        assert radio[0].source_json == str(o["channel_source_json"])
    info = json.loads(str(o["channel_source_json"]))
    assert (
        info["index"] == n
        and info["positions"] == positions
        and info["grid"] == "nr273"
    )
    assert info["seed_channel"] == int(
        np.random.SeedSequence([10, n]).generate_state(3)[2]
    )
    if not op.exists():
        save(op, lambda f: np.savez_compressed(f, **o), True)
    if only_oracle:
        return [
            dict(
                metodo=LABELS[1],
                meta_embb=g,
                canal=n,
                semente=seed,
                **metrics(o),
            )
        ]
    if mp.exists():
        m = load(mp)
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            evaluate(
                policies,
                n - 1,
                seed,
                0,
                N,
                Path(tmp),
                rotate_rr=True,
                channel_class=radio[1],
                traffic_class=paired_traffic(n, o),
                config_name=CONFIG,
                embb_target=g,
                embb_offer=g,
            )
            m = load(Path(tmp) / mp.name)
        m.update(
            physical_ue_id=ORDER,
            cenario="C",
            channel_index=n,
            traffic_seed=seed,
        )
    check_pair(m, o)
    rows = []
    for label, d in zip(LABELS, (m, o)):
        assert int(d["traffic_seed"]) == seed and int(d["channel_index"]) == n
        assert int(d["elapsed_steps"]) == N and int(d["tti_us"]) == 250
        np.testing.assert_array_equal(d["physical_ue_id"], ORDER)
        for k in ("targets_mbps", "poisson_means_mbps"):
            np.testing.assert_array_equal(d[k], [g, 5, 0.1])
        rows.append(
            dict(
                metodo=label, meta_embb=g, canal=n, semente=seed, **metrics(d)
            )
        )
    if not mp.exists():
        save(mp, lambda f: np.savez_compressed(f, **m), True)
    return rows


def intervals(folder, rows, channels):
    """Reamostrar canais, mantendo o par de métodos e as proporções por origem."""
    rng = np.random.default_rng(1773)
    groups = [
        np.array([n for n in channels if n in group], int)
        for group in (GROUPS["originais"], GROUPS["novos"], NEW)
    ]
    draws = np.hstack(
        [rng.choice(a, (10000, len(a))) for a in groups if len(a)]
    )
    lookup = {(r["canal"], r["meta_embb"], r["metodo"]): r for r in rows}
    assert len(lookup) == len(rows) == 2 * len(channels) * len(GOALS)
    result = []
    for g in GOALS:
        for key, unit in [
            (KEY, "pp"),
            ("urllc_violacao_tti_pct", "pp"),
            ("global_mbps", "Mbps"),
            ("urllc_atraso_buffer_ms", "ms"),
            ("urllc_falhas_pct", "pp"),
        ]:
            stats = []
            for label in LABELS:

                def vec(k):
                    a = np.zeros(max(channels) + 1)
                    a[channels] = [lookup[n, g, label][k] for n in channels]
                    return a

                if key == "urllc_falhas_pct":
                    a, b = 100 * vec("urllc_falhas"), vec("urllc_elegiveis")
                else:
                    a = vec(key)
                    b = np.ones_like(a)
                v = a[channels].sum() / b[channels].sum()
                w = a[draws].sum(1) / b[draws].sum(1)
                stats.append((v, w))
            (m, mw), (o, ow) = stats
            lo, hi = np.quantile(mw - ow, [0.025, 0.975])
            result.append(
                dict(
                    meta_embb=g,
                    canais=len(channels),
                    metrica=key,
                    marlsafe=m,
                    oracle_escolha=o,
                    diferenca=m - o,
                    unidade_diferenca=unit,
                    ic95_inf=lo,
                    ic95_sup=hi,
                )
            )
    table(folder / "intervalos.csv", result)


def campaign(out):
    fresh = out / "novos_70"
    fresh.mkdir(exist_ok=True)
    rows = []

    def status(stage, **kw):
        write_json(
            out / "estado.json",
            dict(
                etapa=stage,
                hora=now(),
                pid=os.getpid(),
                pares_novos=len(rows) // 2,
                total_novos=TOTAL,
                pares_anteriores=240,
                pares_conferidos=240 + len(rows) // 2,
                total_pares=800,
                **kw,
            ),
        )

    try:
        status("validando")
        p = plan()
        old = previous()
        if (out / "plano.json").exists():
            assert p == read(
                out / "plano.json"
            ), "Configuração ou checkpoint divergente"
        else:
            write_json(out / "plano.json", p)
        verify_inputs()
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        policies = read_policies(Path(p["checkpoint"]))
        print(now(), "Checkpoint", p["checkpoint"], flush=True)
        for n in NEW:
            status("preparando canal", canal=n)
            radio = None
            if not all(f.exists() for g in GOALS for f in paths(fresh, n, g)):
                radio = radio_for(p, "novos", n)
            for g, cfg, packets in inputs(n):
                status("avaliando", canal=n, meta=g)
                start = perf_counter()
                result = pair(fresh, policies, radio, n, g, cfg, packets)
                rows.extend(result)
                report(out, old + rows)
                status("par concluido", canal=n, meta=g)
                print(
                    now(),
                    len(rows) // 2,
                    "/",
                    TOTAL,
                    n,
                    g,
                    [round(r[KEY], 3) for r in result],
                    round(perf_counter() - start, 2),
                    "s",
                    flush=True,
                )
            del radio
            gc.collect()
            report(fresh, rows)
        status("gerando relatorios")
        for folder, part, channels in [
            (fresh, rows, NEW),
            (out, old + rows, OLD + NEW),
        ]:
            report(folder, part, True)
            intervals(folder, part, channels)
        assert len(rows) == 2 * TOTAL
        status("concluido")
        print(now(), "Concluído", flush=True)
    except BaseException as exc:
        status("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("verificar", "status", "retomar"):
        mode.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    out = args.saida.resolve()
    if not __debug__:
        raise RuntimeError("Execute sem -O")
    if args.status:
        print(
            json.dumps(
                dict(read(out / "estado.json"), checagem=now()),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.verificar:
        from oracle_inter.escolha import ChoiceOracle

        p = plan()
        print("Registros anteriores", len(previous()), "Pares novos", TOTAL)
        verify_inputs()
    else:
        import msvcrt

        if args.retomar:
            if read(out / "estado.json")["etapa"] == "concluido":
                raise SystemExit(0)
        else:
            out.mkdir(parents=True, exist_ok=False)
        with (out / "campanha.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            campaign(out)
