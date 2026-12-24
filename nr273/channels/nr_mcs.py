"""Adaptação local de MCS por UE, PDSCH tabela 2 e EESM do 5G-LENA.

A meta de BLER seleciona o MCS. Não são sorteados erros ou retransmissões.
"""
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

# TS 38.214, tabela 5.1.3.1-2. Eficiências nominais na grade abstrata.
EFFICIENCY = np.array(
    [
        0.2344,
        0.3770,
        0.6016,
        0.8770,
        1.1758,
        1.4766,
        1.6953,
        1.9141,
        2.1602,
        2.4063,
        2.5703,
        2.7305,
        3.0293,
        3.3223,
        3.6094,
        3.9023,
        4.2129,
        4.5234,
        4.8164,
        5.1152,
        5.3320,
        5.5547,
        5.8906,
        6.2266,
        6.5703,
        6.9141,
        7.1602,
        7.4063,
    ]
)
EFFICIENCY.flags.writeable = False
UNSCHEDULED = -2
OUTAGE = -1
TABLE = (
    Path(__file__).resolve().parents[1] / "diagnostico_mcs" / "limiares.csv"
)
TABLE_SHA256 = (
    "61ba853469ce85e995dbfba15ecf8760f0e3d8982bb5c7b6e96e7b34e5077a71"
)


@lru_cache(maxsize=6)
def parameters(bits, target):
    """Limiar de SNR linear e beta para cada MCS. Arquivo versionado por conteúdo."""
    text = TABLE.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != TABLE_SHA256:
        raise ValueError("Tabela de MCS diferente da versão validada")
    rows = [
        r
        for r in csv.DictReader(text.splitlines())
        if int(r["bloco_ref_bits"]) == bits and float(r["alvo_bler"]) == target
    ]
    if [int(r["mcs"]) for r in rows] != list(range(28)):
        raise ValueError("Bloco ou BLER sem curvas completas de MCS")
    return tuple(
        (int(r["mcs"]), 10.0 ** (float(r["limiar_db"]) / 10), float(r["beta"]))
        for r in reversed(rows)
    )


def choose(snr, ue, n_ues, bits, target):
    """Um MCS por UE para os recursos alocados, agrupados por UE em ordem crescente."""
    curves = parameters(bits, target)
    snr = np.asarray(snr, dtype=float)
    ue = np.asarray(ue)
    result = np.full(n_ues, UNSCHEDULED, dtype=np.int8)
    if (
        snr.shape != ue.shape
        or ue.ndim != 1
        or not np.all(np.isfinite(snr) & (snr >= 0))
    ):
        raise ValueError("SNR linear e índices de UE incompatíveis")
    if not len(ue):
        return result
    if (
        ue.dtype.kind not in "iu"
        or ue[0] < 0
        or ue[-1] >= n_ues
        or (ue[1:] < ue[:-1]).any()
    ):
        raise ValueError("Índices de UE inválidos ou fora de ordem")
    starts = np.r_[0, np.flatnonzero(ue[1:] != ue[:-1]) + 1]
    users = ue[starts]
    sizes = np.diff(np.r_[starts, len(ue)])
    low = np.minimum.reduceat(snr, starts)
    shifted = snr - np.repeat(low, sizes)
    chosen = np.full(len(users), OUTAGE, dtype=np.int8)
    # Os limiares podem se inverter em MCS vizinhos. Testar do maior para o menor.
    for k, threshold, beta in curves:
        # Subtrair o mínimo antes da exponencial evita underflow em SNR elevada.
        mean_exp = np.add.reduceat(np.exp(-shifted / beta), starts) / sizes
        effective = low - beta * np.log(mean_exp)
        chosen[(chosen == OUTAGE) & (effective >= threshold)] = k
        if chosen.min() >= 0:
            break
    result[users] = chosen
    return result


def efficiency(indices):
    """Nenhum bit abaixo do primeiro limiar ou sem recursos."""
    return np.where(indices >= 0, EFFICIENCY[np.maximum(indices, 0)], 0.0)
