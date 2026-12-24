"""Grade comum ao gerador (Python 3.11) e ao simulador (Python 3.10)."""
import numpy as np

LEGACY = "legacy100"
NR = "nr273"
PRBS = 273
SCS_HZ = 30_000
SUBCARRIERS = 12
WIDTH_HZ = SCS_HZ * SUBCARRIERS
USED_HZ = PRBS * WIDTH_HZ
SYMBOLS = 7
SLOT_SYMBOLS = 14
DMRS_RE = 6
DATA_RE = SUBCARRIERS * SYMBOLS - DMRS_RE
NOMINAL_HZ = 100_000_000
TTI_US = 250


def count(grid):
    if grid not in (LEGACY, NR):
        raise ValueError("Grade desconhecida. Use legacy100 ou nr273.")
    return PRBS if grid == NR else 100


def offsets(grid):
    n = count(grid)
    if grid == NR:
        # Uma amostra complexa no centro de cada PRB. Grade simétrica na portadora.
        return (np.arange(n, dtype=np.float64) - (n - 1) / 2) * WIDTH_HZ
    return ((np.arange(n, dtype=np.float64) + 0.5) / n - 0.5) * NOMINAL_HZ


def nr_metadata():
    return dict(
        gridProfile=NR,
        subcarrierSpacingHz=SCS_HZ,
        subcarriersPerPRB=SUBCARRIERS,
        occupiedBandwidthHz=USED_HZ,
        ofdmSymbolsPerTTI=SYMBOLS,
        ofdmSymbolsPerSlot=SLOT_SYMBOLS,
        cyclicPrefix="normal",
        samplesPerPRB=1,
    )
