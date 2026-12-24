"""Cenário C para a IC. Avalia sem treino e sem os diretórios de pilotos."""
import argparse
import csv
import gc
import json
from pathlib import Path

import yaml
from marl_100 import (
    GOALS,
    LABELS,
    NEW,
    OLD,
    N,
    inputs,
    intervals,
    pair,
    report,
)
from potencia_ic import ROOT, table
from robustez_alfa1 import radio_for

TESTE = [*OLD, *NEW]
POSICOES = range(71, 81)


def conferir(linhas):
    """Exige o desenho completo antes de calcular os ICs da campanha."""
    vistos = set()
    for r in linhas:
        chave = r["canal"], r["meta_embb"], r["metodo"]
        if chave in vistos:
            raise ValueError(f"Registro duplicado {chave}")
        if r["ttis"] != N or r["semente"] != 20000 + r["canal"]:
            raise ValueError(f"Duração ou semente incorreta em {chave}")
        vistos.add(chave)
    if vistos != {(n, g, m) for n in TESTE for g in GOALS for m in LABELS}:
        raise ValueError("Esperados 100 canais, oito metas e os dois métodos.")


def ler(arquivo):
    with arquivo.open(encoding="utf-8-sig", newline="") as f:
        return [
            {
                k: v if k == "metodo" else json.loads(v) if v else None
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def consolidar(saida, linhas):
    conferir(linhas)
    report(saida, linhas, final=True)
    intervals(saida, linhas, TESTE)
    print("800 pares conferidos. Gráficos e intervalos em", saida)


def simular(args, canais, metas):
    import torch
    from referencias_ic import read_policies

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = ROOT / "env_config/industrial_nr273_c_23.yml"
    plano = {"config": yaml.safe_load(config.read_text(encoding="utf-8-sig"))}
    pasta = args.referencia.resolve()
    for n in canais:
        if n in POSICOES:
            (pasta / "posicoes" / f"sim_{n}.mat").resolve(strict=True)
    politicas = None if args.so_oracle else read_policies(pasta / "checkpoint")
    linhas = []
    for n in canais:
        pos = pasta / "posicoes" if n in POSICOES else None
        print(f"Gerando canal {n}", flush=True)
        radio = radio_for(plano, "novos", n, positions=pos)
        for g, cfg, pacotes in inputs(n):
            if g not in metas:
                continue
            par = pair(
                args.saida,
                politicas,
                radio,
                n,
                g,
                cfg,
                pacotes,
                positions="posUEs" if pos else "uniform",
                only_oracle=args.so_oracle,
            )
            linhas.extend(par)
            if args.so_oracle:
                table(args.saida / "por_canal.csv", linhas)
            else:
                report(args.saida, linhas)
            for r in par:
                print(
                    f"Canal {n} | {g} Mbps/UE | {r['metodo']} | "
                    f"{r['violacao_global_tti_pct']:.3f}% dos TTIs com violação",
                    flush=True,
                )
            if g == max(metas):
                break
        del radio
        gc.collect()
    if args.todos and not args.so_oracle:
        consolidar(args.saida, linhas)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saida", type=Path, help="Pasta nova para os resultados.")
    p.add_argument("--referencia", type=Path, default=ROOT / "referencia")
    modo = p.add_mutually_exclusive_group(required=True)
    modo.add_argument(
        "--recalcular",
        action="store_true",
        help="Refaz os gráficos e ICs do CSV sem abrir o checkpoint.",
    )
    modo.add_argument(
        "--canais",
        type=int,
        nargs="+",
        help="Use 191 em diante para desenvolvimento.",
    )
    modo.add_argument(
        "--todos", action="store_true", help="Os 100 canais e as oito metas."
    )
    p.add_argument("--metas", type=int, nargs="+", choices=GOALS)
    p.add_argument(
        "--so-oracle", action="store_true", help="Dispensa o checkpoint."
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Execute sem -O para preservar as verificações dos episódios.")
    if a.metas and not a.canais or a.recalcular and a.so_oracle:
        p.error(
            "Use --metas com --canais. --recalcular exige os dois métodos."
        )
    canais = a.canais or TESTE
    metas = a.metas or GOALS
    if len(set(canais)) != len(canais) or len(set(metas)) != len(metas):
        p.error("Informe canais e metas sem repetições.")
    if any(n not in POSICOES and not 101 <= n <= 2**31 - 1 for n in canais):
        p.error(
            "Na avaliação, use 71 a 80 ou 101 em diante. Separe treino e reserva."
        )
    if a.saida.exists():
        p.error(
            "A saída já existe. Escolha outro nome para preservar os resultados."
        )
    dados = None
    if a.recalcular:
        dados = ler(a.referencia / "resultados/por_canal.csv")
        conferir(dados)
    a.saida.mkdir(parents=True)
    if dados is not None:
        consolidar(a.saida, dados)
    else:
        simular(a, canais, metas)


if __name__ == "__main__":
    main()
