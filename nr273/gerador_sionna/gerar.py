"""Traços industriais 3GPP InF-SH/DH para o leitor MAT do simulador MARLSafe."""
import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

if __package__:
    from . import grade
else:
    import grade

FC = 6_000_000_000.0
BW = 100_000_000.0
NB = 100
DT = 0.00025
NUE = 100
SPEED_KMH = 3.0
BS = np.array([0.0, 13.2, 10.0])
UE_HEIGHT = 1.5
HALL = (68.4, 13.2, 10.0)
BEARING = -30.0
DOWNTILT = 12.0
# Centros de sub-bandas simétricos em torno da portadora.
FREQ = grade.offsets(grade.LEGACY)
SIONNA_VERSION = "2.2.1"
TR_VERSION = "19.2"


@dataclass(frozen=True)
class Request:
    scenario: str
    index: int
    seed: int = 10
    steps: int = 1000
    users: int = NUE
    chunk: int = 64
    positions: Path | None = None
    grid: str = grade.LEGACY

    def __post_init__(self):
        grade.count(self.grid)
        if self.scenario not in ("SH", "DH"):
            raise ValueError("Escolha SH ou DH.")
        if not (1 <= self.index <= 2**31 - 1 and 0 <= self.seed < 2**32):
            raise ValueError(
                "O índice começa em 1 e a semente deve caber em 32 bits."
            )
        if not (
            1 <= self.steps <= 1000
            and 1 <= self.users <= NUE
            and 1 <= self.chunk <= 1001
        ):
            raise ValueError("Dimensão ou bloco temporal inválido.")

    def seeds(self):
        # O mesmo índice reproduz geometria e velocidades, inclusive entre SH e DH.
        seq = np.random.SeedSequence([self.seed, self.index])
        return tuple(map(int, seq.generate_state(3)))


def geometry(req):
    seed_pos, seed_vel, _ = req.seeds()
    if req.positions is None:
        pos = np.random.default_rng(seed_pos).uniform(
            [0, 0, UE_HEIGHT],
            [HALL[0], HALL[1], UE_HEIGHT],
            size=(req.users, 3),
        )
    else:
        f = req.positions / f"sim_{req.index}.mat"
        arr = loadmat(f, variable_names=["posUEs"]).get("posUEs")
        if arr is None or arr.shape != (3, req.users) or not np.isrealobj(arr):
            raise ValueError(
                f"{f} precisa conter posUEs com forma (3, {req.users}) em metros."
            )
        pos = np.ascontiguousarray(arr.T, dtype=np.float64)
    if (
        not np.isfinite(pos).all()
        or (pos < 0).any()
        or (pos > HALL).any()
        or not np.allclose(pos[:, 2], UE_HEIGHT, rtol=0, atol=1e-5)
    ):
        raise ValueError(
            "Posições incompatíveis com hall_2 ou altura de UE inválida."
        )
    # Direções lineares que mantêm o segmento dentro da área durante o episódio.
    rng = np.random.default_rng(seed_vel)
    v = np.zeros_like(pos)
    pending = np.arange(req.users)
    for _ in range(100):
        theta = rng.uniform(-np.pi, np.pi, size=len(pending))
        v[pending, :2] = np.stack([np.cos(theta), np.sin(theta)], axis=1) * (
            SPEED_KMH / 3.6
        )
        end = pos[pending] + v[pending] * DT * req.steps
        pending = pending[((end < 0) | (end > HALL)).any(axis=1)]
        if not len(pending):
            return pos, v
    raise RuntimeError(
        "Falha ao sortear direções de movimento dentro do galpão."
    )


# Densidade, tamanho e altura efetiva dos obstáculos, conforme os dois padrões InF.
CLUTTER = {"SH": (0.20, 10.0, 2.0), "DH": (0.60, 2.0, 6.0)}


def cir(req, pos, vel):
    if version("sionna-no-rt") != SIONNA_VERSION:
        raise RuntimeError(
            "Use o ambiente isolado especificado em requirements.txt."
        )
    import torch
    from sionna.phy import config
    from sionna.phy.channel.tr38901 import InF, PanelArray
    from sionna.phy.channel.tr38901.channel_coefficients import (
        ChannelCoefficientsGenerator,
    )

    # Mesmo princípio usado na Pesquisa DOC. Dividir o cálculo do passo 11
    # preserva os raios e fases, sem chamar novamente o sorteio do canal.
    class TimeBlocks(ChannelCoefficientsGenerator):
        def _step_11(self, phi, topology, k_factor, rays, t, c_ds):
            evaluate = super()._step_11
            for start in range(0, t.numel(), req.chunk):
                stop = min(t.numel(), start + req.chunk)
                part, delay = evaluate(
                    phi, topology, k_factor, rays, t[start:stop], c_ds
                )
                if start == 0:
                    merged = part.new_empty((*part.shape[:-1], t.numel()))
                    delays = delay
                elif not torch.equal(delay, delays):
                    raise RuntimeError(
                        "O conjunto de percursos mudou entre blocos."
                    )
                merged[..., start:stop] = part
            return merged, delays

    device = "cpu"
    config.device = device
    config.seed = req.seeds()[2]
    common = dict(
        polarization="single",
        polarization_type="V",
        carrier_frequency=FC,
        device=device,
    )
    tx = PanelArray(
        num_rows_per_panel=2,
        num_cols_per_panel=2,
        antenna_pattern="38.901",
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
        **common,
    )
    rx = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        antenna_pattern="omni",
        **common,
    )
    density, size, height = CLUTTER[req.scenario]
    model = InF(
        carrier_frequency=FC,
        bs_array=tx,
        ut_array=rx,
        direction="downlink",
        factory_scenario=req.scenario,
        hall_dimensions=HALL,
        clutter_density=density,
        clutter_size=size,
        clutter_height=height,
        enable_pathloss=True,
        enable_shadow_fading=True,
        spec_version=TR_VERSION,
        device=device,
    )
    if req.chunk < req.steps + 1:
        # API interna limitada à versão fixada e coberta pelo teste de equivalência.
        model._cir_sampler = TimeBlocks(
            model._scenario.carrier_frequency,
            tx,
            rx,
            subclustering=True,
            precision=model.precision,
            device=model.device,
        )

    def batch(x):
        return torch.as_tensor(
            x, dtype=torch.float32, device=device
        ).unsqueeze(0)

    model.set_topology(
        ut_loc=batch(pos),
        bs_loc=batch(BS[None, :]),
        ut_orientations=batch(np.zeros_like(pos)),
        bs_orientations=batch(np.deg2rad([[BEARING, DOWNTILT, 0.0]])),
        ut_velocities=batch(vel),
    )
    a, tau = model(num_time_samples=req.steps + 1, sampling_frequency=1 / DT)
    los = model._scenario.los[0, 0].detach().cpu().numpy().copy()
    return a, tau, los


def frequency_response(a, tau, grid=grade.LEGACY):
    # Mesmo cálculo de cir_to_ofdm_channel(normalize=False), em lotes de UEs.
    # [1,UE,1,1,4,caminhos,tempo] -> [1,4,UE,frequencia,tempo]
    import torch

    if (
        a.ndim != 7
        or tuple(a.shape[:5]) != (1, a.shape[1], 1, 1, 4)
        or tuple(tau.shape) != (1, a.shape[1], 1, a.shape[5])
    ):
        raise ValueError("Formato de CIR incompatível.")
    f = torch.as_tensor(grade.offsets(grid), dtype=torch.float64)
    users = a.shape[1]
    h = np.empty(
        (1, 4, users, len(f), a.shape[-1]), dtype=np.complex64, order="F"
    )
    for j in range(0, users, 5):
        sl = slice(j, j + 5)
        angles = (
            -2
            * torch.pi
            * tau[0, sl, 0, :].double()[:, None, :]
            * f[None, :, None]
        )
        taps = torch.polar(torch.ones_like(angles), angles).to(a.dtype)
        # Uma soma coerente dos percursos por frequência, sem normalizar o ganho.
        out = torch.matmul(taps[:, None, :, :], a[0, sl, 0, 0])
        h[0, :, sl, :, :] = out.transpose(0, 1).detach().numpy()
    return h


def metadata(req):
    density, size, height = CLUTTER[req.scenario]
    seed_pos, seed_vel, seed_radio = req.seeds()
    return dict(
        schemaVersion=2 if req.grid == grade.NR else 1,
        **(grade.nr_metadata() if req.grid == grade.NR else {}),
        channelModel="Sionna PHY",
        sionnaVersion=SIONNA_VERSION,
        tr38901Version=TR_VERSION,
        numpyVersion=version("numpy"),
        scipyVersion=version("scipy"),
        torchVersion=version("torch"),
        scenarioType="InF-" + req.scenario,
        arrangeUEs="hall-2",
        hallDimensionsM=HALL,
        clutterDensity=density,
        clutterSizeM=size,
        clutterHeightM=height,
        posBS=BS[:, None],
        heightBS=BS[2],
        heightUEs=UE_HEIGHT,
        numOfBSs=1,
        numOfUEs=req.users,
        carrierFreq=FC,
        bandwidth=BW,
        numOfRBs=grade.count(req.grid),
        numTotalOfRBs=grade.count(req.grid),
        widthRB=grade.WIDTH_HZ if req.grid == grade.NR else BW / NB,
        frequencyOffsetsHz=grade.offsets(req.grid),
        numOfTxAntEle=4,
        numOfTxAntEleVer=2,
        numOfTxAntEleHor=2,
        numOfRxAntEle=1,
        numOfRxAntEleVer=1,
        numOfRxAntEleHor=1,
        wavelengthFactor=0.5,
        arrayTypeBS="38.901",
        arrayTypeUE="omni",
        rotYDegBS=DOWNTILT,
        rotZDegBS=BEARING,
        ttiDuration=DT,
        numOfTTIs=req.steps,
        speedUE=SPEED_KMH,
        trackUE="linear",
        samplingFrequencyHz=1 / DT,
        pathlossEnabled=True,
        shadowFadingEnabled=True,
        normalization=False,
        txPowerBS=20.0,
        noiseDensity=-174,
        noiseFigure=9,
        powerAppliedToH=False,
        noiseAppliedToH=False,
        seedMaster=req.seed,
        realization=req.index,
        seedPositions=seed_pos,
        seedVelocity=seed_vel,
        seedChannel=seed_radio,
        timeBlock=req.chunk,
        positionSource="posUEs" if req.positions else "uniform",
    )


def destination(root, req):
    return root / ("InF-" + req.scenario) / f"sim_{req.index}.mat"


def build(req):
    """Um episódio na memória, comum ao modo online e ao exportador MATLAB."""
    pos, vel = geometry(req)
    import torch

    with torch.inference_mode():
        a, tau, los = cir(req, pos, vel)
        h = frequency_response(a, tau, req.grid)
        del a, tau
    if h.shape != (
        1,
        4,
        req.users,
        grade.count(req.grid),
        req.steps + 1,
    ) or los.shape != (req.users,):
        raise ValueError("Dimensões de saída incorretas.")
    for start in range(0, req.steps + 1, 32):
        block = h[..., start : start + 32]
        if not np.isfinite(block).all() or not np.all(
            np.any(block != 0, axis=(0, 1, 3, 4))
        ):
            raise ValueError(
                "Coeficientes nulos ou não finitos para algum UE."
            )
    return dict(
        H=h,
        posUEs=pos.T,
        velUEs=vel.T,
        losUEs=los[None, :],
        configChannel=metadata(req),
    )


def generate(root, req):
    dest = destination(root, req)
    if dest.exists():
        raise FileExistsError(f"Arquivo preservado: {dest}")
    data = build(req)
    h, los = data["H"], data["losUEs"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publicação exclusiva: dois processos concorrentes nunca sobrescrevem um traço.
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, prefix=".sionna-", suffix=".tmp", delete=False
    ) as tmp:
        name = Path(tmp.name)
    try:
        savemat(
            name,
            data,
            appendmat=False,
            format="5",
            do_compression=False,
            long_field_names=True,
        )
        with name.open("r+b") as saved:
            os.fsync(saved.fileno())
        if os.name == "nt":
            os.rename(name, dest)
        else:
            os.link(name, dest)
    finally:
        name.unlink(missing_ok=True)
    return dict(
        arquivo=str(dest),
        forma=list(h.shape),
        los=int(los.sum()),
        nlos=int((~los).sum()),
        tamanho_bytes=dest.stat().st_size,
        seed_canal=req.seeds()[2],
    )


def main():
    arg = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    arg.add_argument(
        "--saida",
        type=Path,
        required=True,
        help="Pasta principal. Cria subpastas InF-SH ou InF-DH.",
    )
    arg.add_argument(
        "--cenario",
        required=True,
        choices=("SH", "DH", "ambos"),
        help="Obstáculos esparsos ou densos.",
    )
    arg.add_argument(
        "--inicio", type=int, default=1, help="Número do primeiro sim_N."
    )
    arg.add_argument(
        "--quantidade", type=int, default=1, help="Realizações por cenário."
    )
    arg.add_argument("--seed", type=int, default=10, help="Semente mestre.")
    arg.add_argument(
        "--posicoes", type=Path, help="Pasta com sim_N.mat que contêm posUEs."
    )
    arg.add_argument(
        "--bloco",
        type=int,
        default=64,
        help="Amostras de Doppler processadas por bloco.",
    )
    arg.add_argument(
        "--threads", type=int, default=2, help="Threads de CPU do PyTorch."
    )
    arg.add_argument(
        "--grade",
        choices=[grade.LEGACY, grade.NR],
        default=grade.LEGACY,
        help="legacy100 usa 100 sub-bandas. nr273 usa PRBs de 360 kHz.",
    )
    args = arg.parse_args()
    if args.quantidade < 1 or args.threads < 1:
        arg.error("A quantidade e o número de threads devem ser positivos.")
    scenarios = ("SH", "DH") if args.cenario == "ambos" else (args.cenario,)
    reqs = [
        Request(
            scenario=s,
            index=i,
            seed=args.seed,
            chunk=args.bloco,
            positions=args.posicoes,
            grid=args.grade,
        )
        for i in range(args.inicio, args.inicio + args.quantidade)
        for s in scenarios
    ]
    for req in reqs:
        path = destination(args.saida, req)
        if path.exists():
            arg.error(
                f"O destino já existe: {path}. Escolha outro índice ou outra pasta."
            )
        if args.posicoes:
            geometry(req)
    import torch

    torch.set_num_threads(args.threads)
    for req in reqs:
        print(
            json.dumps(generate(args.saida, req), ensure_ascii=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
