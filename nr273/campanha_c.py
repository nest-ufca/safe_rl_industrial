"""Treino multimetas e comparação pareada com a varredura do Oracle em C.
python campanha_c.py execucoes/treino_c01
python campanha_c.py execucoes/treino_c01 --status
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from campanha_ic import progress, records
from potencia_ic import ROOT, now, read, write_json

GOALS = (6, 8, 10, 12, 14, 16)


def run_child(out, script, args, log):
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONUTF8="1",
        RAY_USAGE_STATS_ENABLED="0",
        PYTHONHASHSEED="10",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
        MPLBACKEND="Agg",
    )
    env.pop("SIONNA_CHANNEL_DIR", None)
    with (out / log).open("a", encoding="utf8") as stream:
        subprocess.run(
            [sys.executable, "-B", "-u", str(ROOT / script), *map(str, args)],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def audit(out):
    train, valid = (records(out, s) for s in ("treino", "validacao"))
    assert [r["canal"] for r in train] == list(range(1, 71)) * 3
    assert all(sum(r["meta_embb"] == g for r in train) == 35 for g in GOALS)
    assert [r["semente"] for r in train] == list(range(10, 220))
    assert [(r["canal"], r["meta_embb"]) for r in valid] == [
        (n, g) for n in range(81, 91) for g in GOALS
    ] * 3
    assert all(r["semente"] == 20000 + r["canal"] for r in valid)
    assert all(r["passos"] == 1000 for r in train + valid)
    decision = read(out / "treino/checkpoint_escolhido.json")
    assert sorted(r["training_episodes"] for r in decision["validations"]) == [
        70,
        140,
        210,
    ]
    assert decision["chosen"] == max(
        decision["validations"], key=lambda r: r["mean_reward"]
    )
    return Path(decision["chosen"]["checkpoint"]).resolve(strict=True)


def run(out, oracle, only_comparison):
    if not __debug__:
        raise RuntimeError("Mantenha as verificações habilitadas")
    if not only_comparison:
        out.mkdir(parents=True, exist_ok=False)

    def state(phase, **kwargs):
        write_json(
            out / "estado.json",
            dict(
                etapa=phase,
                atualizado=now(),
                pid=os.getpid(),
                treino_total=210,
                validacao_total=180,
                comparacoes=60,
                **kwargs,
            ),
        )
        print(now(), phase, flush=True)

    phase = "preparação"
    try:
        from marlsafe_c import plan_for

        plan = read(oracle / "plano.json")
        assert plan_for(Path(plan["referencia"])) == plan
        for n in plan["canais"]:
            for g in GOALS:
                f = (
                    Path(plan["referencia"]) / "C"
                    if g == 8
                    else oracle / f"meta_{g}"
                )
                (f / f"sim_{n}.npz").resolve(strict=True)
        if not only_comparison:
            phase = "treino"
            state(phase)
            run_child(
                out,
                "simu_marl_industrial.py",
                [
                    "--config",
                    "industrial_nr273_c_treino",
                    "--train-output",
                    out / "treino",
                ],
                "treino.log",
            )
        phase = "auditoria do treino"
        state(phase)
        ck = audit(out)
        phase = "comparação"
        state(phase, checkpoint=str(ck))
        args = [
            out / "referencias",
            "--checkpoint",
            ck,
            "--oracle",
            oracle,
            "--modo",
            "retreinado",
        ]
        if (out / "referencias/plano.json").exists():
            args.append("--retomar")
        run_child(out, "marlsafe_c.py", args, "comparacao.log")
        res = read(out / "referencias/status.json")
        assert res["estado"] == "concluido" and res["concluidos"] == 60
        state("concluido", checkpoint=str(ck))
    except BaseException as exc:
        state("interrompido", fase_erro=phase, erro=repr(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saida", type=Path)
    p.add_argument(
        "--oracle", type=Path, default=ROOT / "execucoes/varredura_c01"
    )
    p.add_argument("--status", action="store_true")
    p.add_argument("--apenas-comparacao", action="store_true")
    args = p.parse_args()
    if args.status:
        progress(args.saida.resolve(strict=True))
    else:
        run(
            args.saida.resolve(),
            args.oracle.resolve(strict=True),
            args.apenas_comparacao,
        )
