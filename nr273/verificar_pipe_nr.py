"""Valida o protocolo binário do Sionna antes da retomada, sem treinar."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from scipy.io import loadmat

from channels.channel_source import ChannelSource, _Worker

root = Path(__file__).resolve().parent
cfg = yaml.safe_load(
    (root / "env_config/industrial_nr273_c_treino.yml").read_text(
        encoding="utf8"
    )
)
source = ChannelSource.parse(cfg["channel"], root)
assert source.online and not source.cache
worker = _Worker()
with patch.object(
    worker,
    "_transfer",
    side_effect=[EOFError("teste de interrupção proposital"), "ok"],
) as f:
    assert (
        worker.run(index=51) == "ok"
        and f.call_count == 2
        and f.call_args_list[0] == f.call_args_list[1]
    )

for i in (51, 71):
    h, meta, _ = source.load(i)
    assert (
        h.shape == (1, 4, 100, 273, 1001)
        and np.isfinite(h).all()
        and np.any(h)
    )
    if i == 71:
        old = loadmat(
            root.parent
            / "canais_sionna/ic_nr273_dh_20261221/InF-DH/sim_71.mat",
            variable_names=["H"],
        )["H"]
        assert np.array_equal(h, old), "O canal gerado diverge da referência"
        del old
    print("Canal", i, "conferido", h.nbytes, flush=True)
    del h
print("Transferência validada", flush=True)
