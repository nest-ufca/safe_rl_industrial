"""Teste de integração sem tráfego ou treino. Cada arquivo é temporário."""
import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
from gerar import Request, generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python-marl", type=Path, required=True)
    p.add_argument(
        "--projeto", type=Path, default=Path(__file__).resolve().parent.parent
    )
    p.add_argument(
        "--posicoes", type=Path, help="Diretório com sim_1.mat do hall_2."
    )
    p.add_argument(
        "--completo",
        action="store_true",
        help="Verificar 1.000 TTIs em cada perfil.",
    )
    args = p.parse_args()
    py = args.python_marl.resolve(strict=True)
    project = args.projeto.resolve(strict=True)
    if not (project / "channels" / "quadriga.py").is_file():
        p.error("Informe a pasta do simulador de rádio em --projeto.")
    validator = Path(__file__).resolve().with_name("validar_marl.py")
    torch.set_num_threads(2)
    steps = 1000 if args.completo else 16
    for scenario in ("SH", "DH"):
        with tempfile.TemporaryDirectory(prefix="nest_inf_") as tmp:
            req = Request(scenario, 1, positions=args.posicoes, steps=steps)
            out = generate(Path(tmp), req)
            subprocess.run(
                [
                    str(py),
                    "-B",
                    str(validator),
                    out["arquivo"],
                    "--projeto",
                    str(project),
                    "--passos",
                    str(steps),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
