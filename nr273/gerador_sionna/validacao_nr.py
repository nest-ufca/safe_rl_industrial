"""Gera apenas os canais de validação, com o mesmo sorteio da grade de 100."""
import argparse
import json
from pathlib import Path

import gerar
import numpy as np
import torch
from scipy.io import loadmat, whosmat


def small(path):
    m = loadmat(
        path, variable_names=["configChannel", "posUEs", "velUEs", "losUEs"]
    )
    c = m["configChannel"][0, 0]
    return m, {k: c[k].item() for k in c.dtype.names if c[k].size == 1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "origem", type=Path, help="Pasta InF-DH de validação de 100 recursos."
    )
    p.add_argument(
        "saida", type=Path, help="Raiz separada para os canais de 273 PRBs."
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if (args.saida / "InF-DH").resolve() == args.origem.resolve():
        raise ValueError("Use um diretório exclusivo para nr273")
    for i in range(71, 81):
        req = gerar.Request(
            "DH", i, seed=10, positions=args.origem, grid="nr273"
        )
        pair, old = small(args.origem / f"sim_{i}.mat")
        if (
            old["numOfRBs"] != 100
            or old["seedChannel"] != req.seeds()[2]
            or old["scenarioType"] != "InF-DH"
        ):
            raise ValueError("Origem diferente do plano de validação")
        target = gerar.destination(args.saida, req)
        if not target.exists():
            report = gerar.generate(args.saida, req)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        result, current = small(target)
        if ("H", (1, 4, 100, 273, 1001), "single") not in whosmat(target):
            raise ValueError(f"Forma inválida em {target}")
        for key in ("posUEs", "velUEs", "losUEs"):
            np.testing.assert_array_equal(pair[key], result[key], err_msg=key)
        for key in (
            "realization",
            "seedChannel",
            "seedVelocity",
            "seedMaster",
            "scenarioType",
            "carrierFreq",
            "bandwidth",
            "ttiDuration",
            "numOfTTIs",
            "sionnaVersion",
        ):
            if current[key] != old[key]:
                raise ValueError(f"{target} difere em {key}")
        if current["gridProfile"] != "nr273" or current["widthRB"] != 360000:
            raise ValueError(f"Grade incorreta em {target}")
        print("Conferido", i, flush=True)
    print("Canais de validação prontos.", flush=True)


if __name__ == "__main__":
    main()
