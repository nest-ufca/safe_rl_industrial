"""Treino MARLSafe e teste pareado com o Oracle-Escolha, cenário C.
python marl_23.py execucoes/marl_23_01 [--status | --verificar | --retomar]
"""
import argparse
import gc
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from campanha_c import run_child
from campanha_ic import progress, records
from potencia_ic import ROOT, now, read, save, table, write_json

TRAIN = "industrial_nr273_c_23"
GOALS = (10, 12, 14, 16, 18, 20, 22, 23)
LABELS = ("MARLSafe", "Oracle-Escolha")
GROUPS = {"originais": list(range(71, 81)), "novos": list(range(101, 121))}
KEY = "violacao_global_tti_pct"
N = 1000


def oracle_path(group, n, g):
    run = {22: "oracle_escolha_26_01", 23: "oracle_escolha_23_01"}.get(
        g, "oracle_escolha_01"
    )
    return (
        ROOT
        / "execucoes"
        / run
        / group
        / "oracle_escolha"
        / f"meta_{g}"
        / f"sim_{n}.npz"
    )


def schedule():
    from ambiente_c import condition, metas_de

    assert metas_de(TRAIN) == GOALS
    train = [condition(i, False, GOALS) for i in range(210)]
    valid = [condition(i, True, GOALS) for i in range(240)]
    assert (
        len(set(train)) == 210
        and [n for n, _ in train] == list(range(1, 71)) * 3
    )
    assert valid == [(n, g) for n in range(81, 91) for g in GOALS] * 3
    counts = Counter(g for _, g in train)
    assert sorted(counts.values()) == [26] * 6 + [27] * 2
    for e in range(3):
        assert set(
            Counter(g for _, g in train[70 * e : 70 * (e + 1)]).values()
        ) == {8, 9}
    return train, valid


def preflight():
    from robustez_alfa1 import settings

    from channels.channel_source import interpreter
    from traffics.industrial import IndustrialTraffic

    config = yaml.safe_load(
        (ROOT / "env_config" / (TRAIN + ".yml")).read_text(
            encoding="utf-8-sig"
        )
    )
    radio = settings()
    assert radio["config"]["radio"] == config["radio"]
    for n in [*range(1, 71), *range(81, 91)]:
        (ROOT / config["channel"]["positions_dir"] / f"sim_{n}.mat").resolve(
            strict=True
        )
    req = config["slices"]["slice_req"]
    assert (
        req["embb"]["oferta_igual_meta"]
        and config["simulation"]["max_number_steps"] == N
    )
    assert [req[s]["number_ues"] for s in ("embb", "urllc", "mmtc")] == [
        20,
        30,
        50,
    ]
    members = np.repeat(np.eye(3, dtype=np.int8), [20, 30, 50], axis=1)
    prev = None
    for g in GOALS:
        req["embb"].update(offered_mbps=g, ue_throughput=g)
        src = IndustrialTraffic(100, np.random.default_rng(20081), tti_us=250)
        trace = np.stack([src.step(members, req, t, 80) for t in range(32)])
        if prev is not None:
            assert (trace[:, :20] >= prev[:, :20]).all()
            np.testing.assert_array_equal(trace[:, 20:], prev[:, 20:])
        prev = trace
    for group, channels in GROUPS.items():
        for n in channels:
            for g in GOALS:
                oracle_path(group, n, g).resolve(strict=True)
    train, valid = schedule()
    return dict(
        config=TRAIN,
        metas=list(GOALS),
        epocas=3,
        ttis=N,
        semente=10,
        treino_por_meta={
            str(g): sum(goal == g for _, goal in train) for g in GOALS
        },
        treino=len(train),
        validacao=len(valid),
        validar_a_cada=70,
        grupos_teste=GROUPS,
        comparacoes=240,
        gerador=str(interpreter()),
        criterio="maior retorno médio das 3 validações",
        recompensa="MARLSafe original",
    )


def audit(out):
    folder = out / "treino"
    split = read(folder / "divisao.json")
    assert (
        split["metas_embb"] == list(GOALS)
        and split["validation_episodes"] == 80
    )
    for name, expected in zip(("treino", "validacao"), schedule()):
        rows = records(out, name)
        assert [(r["canal"], r["meta_embb"]) for r in rows] == expected
        for i, r in enumerate(rows):
            assert r["passos"] == N and r["oferta_embb"] == r["meta_embb"]
            assert r["semente"] == (
                10 + i if name == "treino" else 20000 + r["canal"]
            )
    decision = read(folder / "checkpoint_escolhido.json")
    assert sorted(r["training_episodes"] for r in decision["validations"]) == [
        70,
        140,
        210,
    ]
    assert decision["chosen"] == max(
        decision["validations"], key=lambda x: x["mean_reward"]
    )
    return Path(decision["chosen"]["checkpoint"]).resolve(strict=True)


def report(folder, rows, final=False):
    from referencias_ic import aggregate

    summary = aggregate(rows, methods=LABELS)
    for filename, data in (("por_canal", rows), ("resumo", summary)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        table(
            folder / (filename + ".csv"),
            [{k: r.get(k) for k in fields} for r in data],
        )
    pairs = []
    for g in sorted({r["meta_embb"] for r in rows}):
        m, o = [r for r in summary if r["meta_embb"] == g]
        assert m["canais"] == o["canais"]
        pairs.append(
            dict(
                meta_embb=g,
                canais=m["canais"],
                marlsafe_pct=m[KEY],
                oracle_escolha_pct=o[KEY],
                diferenca_pp=m[KEY] - o[KEY],
                marlsafe_urllc_pct=m["urllc_violacao_tti_pct"],
                oracle_urllc_pct=o["urllc_violacao_tti_pct"],
            )
        )
    table(folder / "comparacao.csv", pairs)
    if final:
        from graficos_ic import plot

        assert len(pairs) == 8 and len({r["canais"] for r in pairs}) == 1
        plot(
            folder,
            summary,
            xlabel=f"Oferta e meta eMBB (Mbps/UE)   ·   {pairs[0]['canais']} canais",
        )


def evaluate_one(folder, policies, radio, group, n, g):
    from avaliar_atrasos_local import evaluate
    from marlsafe_c import CONFIG, check_pair, paired_traffic
    from referencias_ic import metrics
    from varredura_c import ORDER, load

    ref = load(oracle_path(group, n, g))
    assert str(ref["policy"]) == "oracle_inter_qos_escolha"
    assert (
        int(ref["channel_index"]) == n
        and int(ref["traffic_seed"]) == 20000 + n
    )
    np.testing.assert_array_equal(ref["targets_mbps"], [g, 5, 0.1])
    np.testing.assert_array_equal(ref["physical_ue_id"], ORDER)
    dest = folder / group / "marlsafe" / f"meta_{g}" / f"sim_{n}.npz"
    if dest.is_file():
        m = load(dest)
    else:
        assert radio[0].source_json == str(ref["channel_source_json"])
        with TemporaryDirectory(dir=folder) as tmp:
            evaluate(
                policies,
                n - 1,
                20000 + n,
                0,
                N,
                Path(tmp),
                rotate_rr=True,
                channel_class=radio[1],
                traffic_class=paired_traffic(n, ref),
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
    check_pair(m, ref)
    np.testing.assert_array_equal(m["poisson_means_mbps"], [g, 5, 0.1])
    pair = [
        dict(
            metodo=name, meta_embb=g, canal=n, semente=20000 + n, **metrics(d)
        )
        for name, d in zip(LABELS, (m, ref))
    ]
    if not dest.exists():
        save(dest, lambda f: np.savez_compressed(f, **m), True)
    return pair


def compare(out, ck):
    import torch
    from referencias_ic import read_policies
    from robustez_alfa1 import radio_for, settings

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = settings()
    folder = out / "referencias"
    folder.mkdir(exist_ok=True)
    stamp = folder / "checkpoint.json"
    if stamp.exists():
        assert read(stamp)["checkpoint"] == str(ck)
    else:
        write_json(stamp, dict(checkpoint=str(ck)))
    policies = read_policies(ck)
    rows = []
    cases = sorted(
        (i / len(ns), group, n)
        for group, ns in GROUPS.items()
        for i, n in enumerate(ns)
    )
    for _, group, n in cases:
        radio = None
        if any(
            not (
                folder / group / "marlsafe" / f"meta_{g}" / f"sim_{n}.npz"
            ).is_file()
            for g in GOALS
        ):
            radio = radio_for(
                p, "novos" if group == "novos" else "repeticao", n
            )
        for g in GOALS:
            rows.extend(evaluate_one(folder, policies, radio, group, n, g))
            report(folder, rows)
            write_json(
                folder / "status.json",
                dict(
                    estado="avaliando",
                    hora=now(),
                    concluidos=len(rows) // 2,
                    total=240,
                    canal=n,
                    meta=g,
                ),
            )
            print(now(), len(rows) // 2, "/ 240", n, g, flush=True)
        del radio
        gc.collect()
    for group, channels in GROUPS.items():
        report(
            folder / group, [r for r in rows if r["canal"] in channels], True
        )
    assert len(rows) == 480
    report(folder, rows, True)
    write_json(
        folder / "status.json",
        dict(estado="concluido", hora=now(), concluidos=240, total=240),
    )


def run(out):
    def state(phase, **extra):
        write_json(
            out / "estado.json",
            dict(
                etapa=phase,
                atualizado=now(),
                pid=os.getpid(),
                treino_total=210,
                validacao_total=240,
                comparacoes=240,
                **extra,
            ),
        )
        print(now(), phase, flush=True)

    try:
        state("verificacao")
        p = preflight()
        if (out / "plano.json").exists():
            assert read(out / "plano.json") == p
        else:
            write_json(out / "plano.json", p)
        train = out / "treino"
        if not train.exists():
            state("treino")
            run_child(
                out,
                "simu_marl_industrial.py",
                ["--config", TRAIN, "--train-output", train],
                "treino.log",
            )
        elif not (train / "checkpoint_escolhido.json").is_file():
            from retomar_treino_c import archive_and_align, inspect_checkpoint

            root, ck, start, keep, replay = inspect_checkpoint(out, TRAIN)
            backup = archive_and_align(out, keep)
            state(
                "treino",
                episodios_restaurados=start,
                copia=str(backup),
                replay_salvo=replay,
            )
            run_child(
                out,
                "marl_23.py",
                [out, "--restaurar-ray", root, ck, start],
                "treino.log",
            )
        ck = audit(out)
        state("comparacao", checkpoint=str(ck))
        run_child(out, "marl_23.py", [out, "--comparar", ck], "comparacao.log")
        assert read(out / "referencias/status.json")["concluidos"] == 240
        state("concluido", checkpoint=str(ck))
    except BaseException as exc:
        state("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("status", "verificar", "retomar"):
        mode.add_argument("--" + flag, action="store_true")
    mode.add_argument("--restaurar-ray", nargs=3)
    mode.add_argument("--comparar", type=Path)
    args = parser.parse_args()
    out = args.saida.resolve()
    if not __debug__:
        raise RuntimeError("Mantenha as verificações habilitadas")
    if args.status:
        progress(out)
    elif args.verificar:
        print(preflight())
    elif args.restaurar_ray:
        from retomar_treino_c import fit

        root, ck, start = args.restaurar_ray
        fit(out, Path(root), Path(ck), int(start))
    elif args.comparar:
        compare(out, args.comparar)
    else:
        import msvcrt

        if args.retomar:
            if read(out / "estado.json")["etapa"] == "concluido":
                sys.exit(0)
        else:
            out.mkdir(parents=True, exist_ok=False)
        with (out / "campanha.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            run(out)
