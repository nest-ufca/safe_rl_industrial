"""TBS de PDSCH, TS 38.214 §5.1.3.2, tabela MCS 2, uma camada e um TB por UE."""
from bisect import bisect_left
from math import ceil, floor, log2

import numpy as np
from gerador_sionna.grade import DATA_RE, PRBS

# Taxas nominais (x1024) da tabela 5.1.3.1-2. Não arredondar a eficiência.
QM = (2,) * 5 + (4,) * 6 + (6,) * 9 + (8,) * 8
R1024 = (
    120,
    193,
    308,
    449,
    602,
    378,
    434,
    490,
    553,
    616,
    658,
    466,
    517,
    567,
    616,
    666,
    719,
    772,
    822,
    873,
    682.5,
    711,
    754,
    797,
    841,
    885,
    916.5,
    948,
)
# Valores de TBS em bits para N_info pequeno, tabela 5.1.3.2-1.
SMALL = (
    *range(24, 193, 8),
    208,
    224,
    240,
    256,
    272,
    288,
    304,
    320,
    336,
    352,
    368,
    384,
    408,
    432,
    456,
    480,
    504,
    528,
    552,
    576,
    608,
    640,
    672,
    704,
    736,
    768,
    808,
    848,
    888,
    928,
    984,
    1032,
    1064,
    1128,
    1160,
    1192,
    1224,
    1256,
    1288,
    1320,
    1352,
    1416,
    1480,
    1544,
    1608,
    1672,
    1736,
    1800,
    1864,
    1928,
    2024,
    2088,
    2152,
    2216,
    2280,
    2408,
    2472,
    2536,
    2600,
    2664,
    2728,
    2792,
    2856,
    2976,
    3104,
    3240,
    3368,
    3496,
    3624,
    3752,
    3824,
)


def quantize(info, r1024):
    if info <= 0:
        return 0
    if info <= 3824:
        step = 1 << max(3, floor(log2(info)) - 6)
        n = max(24, step * floor(info / step))
        return SMALL[bisect_left(SMALL, n)]
    step = 1 << (floor(log2(info - 24)) - 5)
    # Nos empates o arredondamento da norma sobe, inclusive nos múltiplos pares.
    n = max(3840, step * floor((info - 24) / step + 0.5))
    blocks = ceil((n + 24) / (3816 if r1024 <= 256 else 8424))
    return 8 * blocks * ceil((n + 24) / (8 * blocks)) - 24


def _lookup():
    # Índices -2 (sem PRBs) e -1 (sem MCS viável) têm capacidade zero.
    table = np.zeros((30, PRBS + 1), dtype=np.int64)
    for m, (qm, r) in enumerate(zip(QM, R1024)):
        for n in range(1, PRBS + 1):
            table[m + 2, n] = quantize(n * DATA_RE * qm * r / 1024, r)
    table.flags.writeable = False
    return table


TBS = _lookup()


def bits(indices, prbs):
    """Aplica a quantização uma vez ao total de PRBs do UE, sem somar TBs por PRB."""
    indices, prbs = np.asarray(indices), np.asarray(prbs)
    if (
        indices.dtype.kind not in "iu"
        or prbs.dtype.kind not in "iu"
        or np.any((indices < -2) | (indices > 27))
        or np.any((prbs < 0) | (prbs > PRBS))
    ):
        raise ValueError("Índice de MCS ou quantidade de PRBs inválidos")
    return TBS[indices.astype(np.intp, copy=False) + 2, prbs]
