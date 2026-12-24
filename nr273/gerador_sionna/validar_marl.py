"""Leitura de um traço do Sionna pelo ambiente Python já usado no MARLSafe."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def validate(path, steps):
    from channels.quadriga import QuadrigaChannels

    if path.parent.name not in (
        "InF-SH",
        "InF-DH",
    ) or not path.stem.startswith("sim_"):
        raise ValueError(
            "Esperado um arquivo InF-SH/sim_N.mat ou InF-DH/sim_N.mat."
        )
    n = int(path.stem[4:])
    if n < 1 or path.name != f"sim_{n}.mat":
        raise ValueError("Nome de traço inválido.")
    os.environ["QUADRIGA_CHANNEL_DIR"] = str(path.parent)
    cfg = loadmat(path, variable_names=["configChannel"], simplify_cells=True)[
        "configChannel"
    ]
    assert (
        cfg["channelModel"] == "Sionna PHY"
        and cfg["scenarioType"] == path.parent.name
    )
    assert cfg["numOfTTIs"] == steps and cfg["realization"] == n
    channel = QuadrigaChannels(100, 1, np.array([100]))
    channel.configure_radio(
        dict(
            bandwidths=[100000000],
            num_available_rbs=[100],
            carrier_frequencies=[6000000000],
        ),
        dict(
            mode="matched",
            precoder="mrt",
            tx_dbm=20,
            density_dbm_hz=-174,
            noise_figure_db=9,
            mcs_block_bits=640,
            mcs_bler_target=0.10,
        ),
    )
    h = channel.read_mat_files(n - 1)
    channel.episode_channels = h
    channel.validate_sampling(250, steps)
    assert h.shape == (1, 4, 100, 100, steps + 1)
    assert channel.trace_width_field_hz == channel.link.width == 1e6
    assert np.isfinite(h).all()
    assert np.any(h[..., 0] != h[..., -1])
    for t in [0, steps - 1]:
        # Grade sintética 1 recurso/UE apenas para exercitar o leitor e o MCS.
        mask = np.eye(100)[None, :, :]
        se = channel.calc_spectral_eff(mask, t)
        assert (
            se.shape == mask.shape
            and np.all(np.isfinite(se))
            and np.all(se >= 0)
        )
        assert np.all(se[mask == 0] == 0) and np.all(
            channel.mcs_history[-1] >= -1
        )
        assert np.any(se > 0)
    print(
        f"Leitura e MCS OK | {path.parent.name} | H={h.shape} | {channel.sample_us} us | {channel.trace_bandwidth_hz/1e6:g} MHz"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arquivo", type=Path)
    p.add_argument(
        "--projeto", type=Path, default=Path(__file__).resolve().parent.parent
    )
    p.add_argument("--passos", type=int, default=1000)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Execute sem -O para manter as verificações.")
    sys.path.insert(0, str(args.projeto.resolve(strict=True)))
    validate(args.arquivo.resolve(strict=True), args.passos)
