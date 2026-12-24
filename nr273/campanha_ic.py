"""Treino novo, validação e teste pareado. Acompanhamento sob demanda com --status."""
import argparse
import csv
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(out, phase):
    path = out / "treino" / (phase + ".jsonl")
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf8").splitlines()
        if line.endswith("}")
    ]


def progress(out):
    state = read(out / "estado.json")
    state["checagem"] = now()
    for phase in ("treino", "validacao"):
        data = records(out, phase)
        state[phase] = len(data)
        if data:
            state["ultimo_" + phase] = data[-1]
    more = out / "referencias" / "status.json"
    if more.is_file():
        state["referencias"] = read(more)
    print(json.dumps(state, ensure_ascii=False, indent=2))


def state(out, phase, **kw):
    path = out / "estado.json"
    tmp = out / "estado.tmp"
    tmp.write_text(
        json.dumps(dict(etapa=phase, atualizado=now(), **kw), indent=2),
        encoding="utf8",
    )
    tmp.replace(path)
    print(now(), phase, flush=True)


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
    )
    with (out / log).open("x", encoding="utf8") as f:
        subprocess.run(
            [sys.executable, "-B", "-u", str(ROOT / script), *map(str, args)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def export(out, ck, choice):
    folder = out / "referencias"
    rows = list(
        csv.DictReader((folder / "por_canal.csv").open(encoding="utf8"))
    )
    expected = {
        (m, c, g)
        for m in ("MARLSafe", "Oracle-RR")
        for c in range(81, 101)
        for g in (6, 8, 10, 11, 12, 13, 14, 16)
    }
    assert (
        len(rows) == len(expected)
        and {(r["metodo"], int(r["canal"]), int(r["meta_embb"])) for r in rows}
        == expected
    )
    assert len(list(folder.glob("meta_*/*/sim_*.npz"))) == 320
    assert len(list(folder.glob("*.png"))) == 5
    temp = out / "referencias_helio.tmp"
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ck.rglob("*")):
            if p.is_file():
                z.write(p, "checkpoint/" + p.relative_to(ck).as_posix())
        for pattern in ("*.png", "*.csv"):
            for p in sorted(folder.glob(pattern)):
                z.write(p, "resultados/" + p.name)
        config = read(folder / "plano.json")
        config.pop("pasta")
        config["checkpoint"] = "checkpoint"
        config["validacoes"] = [
            {k: v for k, v in row.items() if k != "checkpoint"}
            for row in choice["validations"]
        ]
        config["iteracao_escolhida"] = choice["chosen"]["iteration"]
        z.writestr("resultados/plano.json", json.dumps(config, indent=2))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(out / "referencias_helio.zip")


def run(out, channels, wait_pid=None, config_name="industrial_ic"):
    if not __debug__:
        raise RuntimeError("Execute com as verificações habilitadas")
    out.mkdir(exist_ok=False, parents=True)
    phase = "preparando canais"
    try:
        state(out, phase)
        if wait_pid and not (channels / "sim_100.mat").is_file():
            # Aguarda a saída do gerador local uma vez, sem laço de consulta.
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"Get-Process -Id {int(wait_pid)} -ErrorAction SilentlyContinue | Wait-Process -ErrorAction SilentlyContinue",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        for i in range(1, 101):
            (channels / f"sim_{i}.mat").resolve(strict=True)
        phase = "treino"
        state(
            out, phase, episodios=210, validacoes=3, teste="sim_81 a sim_100"
        )
        run_child(
            out,
            "simu_marl_industrial.py",
            [
                "--config",
                config_name,
                "--channel-dir",
                channels,
                "--train-output",
                out / "treino",
            ],
            "treino.log",
        )
        phase = "auditoria do treino"
        state(out, phase)
        train = records(out, "treino")
        val = records(out, "validacao")
        assert [x["canal"] for x in train] == list(
            range(1, 71)
        ) * 3, "Divisão de treino divergente"
        assert [x["canal"] for x in val] == list(
            range(71, 81)
        ) * 3, "Divisão de validação divergente"
        assert all(x["passos"] == 1000 for x in train + val)
        assert all(x["semente"] == 20000 + x["canal"] for x in val)
        choice = read(out / "treino" / "checkpoint_escolhido.json")
        assert sorted(
            x["training_episodes"] for x in choice["validations"]
        ) == [
            70,
            140,
            210,
        ]
        assert choice["chosen"] == max(
            choice["validations"], key=lambda item: item["mean_reward"]
        )
        ck = Path(choice["chosen"]["checkpoint"]).resolve(strict=True)
        phase = "referencias"
        state(out, phase, checkpoint=str(ck), pares=160)
        run_child(
            out,
            "referencias_ic.py",
            [
                out / "referencias",
                "--checkpoint",
                ck,
                "--canais",
                channels,
                "--config",
                config_name,
            ],
            "referencias.log",
        )
        phase = "pacote"
        export(out, ck, choice)
        state(
            out,
            "concluido",
            checkpoint=str(ck),
            pares=160,
            pacote="referencias_helio.zip",
        )
    except BaseException as exc:
        state(out, "interrompido", fase=phase, erro=repr(exc))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saida", type=Path)
    p.add_argument(
        "--canais",
        type=Path,
        help="Pasta InF-DH contendo os 100 arquivos .mat.",
    )
    p.add_argument(
        "--status",
        action="store_true",
        help="Consulta única, sem repetir nem executar o treino.",
    )
    p.add_argument(
        "--aguardar-gerador",
        type=int,
        help="PID do gerador já iniciado no Windows",
    )
    p.add_argument(
        "--config",
        choices=["industrial_ic", "industrial_nr273"],
        default="industrial_ic",
    )
    a = p.parse_args()
    if a.status:
        progress(a.saida.resolve(strict=True))
    elif not a.canais:
        p.error("Informe --canais para iniciar.")
    else:
        run(
            a.saida.resolve(),
            a.canais.resolve(strict=True),
            a.aguardar_gerador,
            a.config,
        )
