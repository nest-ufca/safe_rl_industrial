"""Oracle NR com as mesmas três ações intra-slice do MARLSafe em cada slice."""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from gerador_sionna.grade import DATA_RE, PRBS
from numba import njit

from channels import nr_mcs, nr_tbs

from .model import SCALE, Oracle


def _round_rows(weights, quota):
    """Mesmas duas normalizações e mesmo desempate de agents.common, por linha."""
    active = np.flatnonzero(weights[-1])
    w = np.ascontiguousarray(weights[:, active])
    # Se há demanda e SE positiva, o suporte é o mesmo em toda cota positiva.
    if not len(active) or np.any(w <= 0):
        raise ValueError("Pesos incompatíveis com uma cota positiva")
    w = quota * w / w.sum(axis=1, keepdims=True)
    whole = np.floor(quota * w / w.sum(axis=1, keepdims=True)).astype(np.int32)
    extra = quota - whole.sum(axis=1, keepdims=True)
    order = np.argsort(w, axis=1)[:, ::-1]
    whole[np.arange(len(w))[:, None], order] += np.arange(len(active)) < extra
    return active, whole


def plans(counts, bands, cursor, se, backlog, recent):
    """[ação, cota, UE] e indicação de uso efetivo do RR (inclusive fallback)."""
    sizes = np.zeros((3, bands + 1, len(se)), np.int32)
    rotates = np.ones((3, bands + 1, 3), bool)
    q = np.arange(1, bands + 1, dtype=np.int64)[:, None]
    start = 0
    for s, n in enumerate(counts):
        sl = slice(start, start + n)
        sizes[:, 1:, sl] = q // n + ((np.arange(n) - cursor[s]) % n < q % n)
        available = np.minimum(se[sl] * DATA_RE * q / n, backlog[sl])
        if available[-1].any():
            known = recent[sl] > 0
            pf = np.divide(
                available,
                recent[sl],
                out=np.zeros_like(available),
                where=known,
            )
            high = 2 * np.maximum(1.0, pf.max(axis=1, keepdims=True))
            pf = np.where((~known) & (available > 0), high, pf)
            for a, weights in ((1, pf), (2, available)):
                active, rounded = _round_rows(weights, q)
                dest = sizes[a, 1:, sl]
                dest.fill(0)
                dest[:, active] = rounded
                rotates[a, 1:, s] = False
        start += n
    return sizes, rotates


@njit(cache=True)
def _capacity(snr, i, first, length, curves, table):
    """Mesmo EESM de nr_mcs.choose com limites min/max antes de calcular exp."""
    low = high = snr[i, first]
    for j in range(first + 1, first + length):
        low = min(low, snr[i, j])
        high = max(high, snr[i, j])
    for k in range(len(curves)):
        threshold, beta = curves[k, 1], curves[k, 2]
        if high < threshold:
            continue
        if low < threshold:
            total = 0.0
            for j in range(first, first + length):
                total += math.exp(-(snr[i, j] - low) / beta)
            if low - beta * math.log(total / length) < threshold:
                continue
        return table[int(curves[k, 0]) + 2, length] * SCALE
    return 0


@njit(cache=True)
def _score(snr, state, alloc, start, stop, left, curves, table):
    pending, partial, size, late, due = state
    cap = delivered = served = missed = 0
    for i in range(start, stop):
        n = alloc[i]
        if n == 0:
            missed += due[i]
            continue
        bits = _capacity(snr, i, left, n, curves, table)
        left += n
        used = min(bits, pending[i] * size[i] - partial[i])
        completed = (partial[i] + used) // size[i]
        cap += bits
        delivered += completed * size[i]
        served += used
        missed += due[i] - min(due[i], max(0, completed - late[i]))
    return cap, delivered, served, missed


@njit(cache=True)
def _edges(snr, state, sizes, bounds, curves, table, floor, a, b, c):
    # eMBB começa em 0. mMTC termina em B. Para ambos a cota fixa o intervalo.
    bands = snr.shape[1]
    results = np.empty((2, bands + 1, 6), np.int64)
    for side in range(2):
        s = 2 * side
        for q in range(bands + 1):
            first = 0 if s == 0 else bands - q
            best = (np.int64(9223372036854775807), 0, 0)
            for mode in range(3):
                cap, done, used, miss = _score(
                    snr,
                    state,
                    sizes[mode, q],
                    bounds[s],
                    bounds[s + 1],
                    first,
                    curves,
                    table,
                )
                cost = (
                    (max(0, floor - cap) * b + miss * a) * c
                    if s == 0
                    else miss * a * b
                )
                key = (cost, -done, -used)
                if key < best:
                    best = key
                    results[side, q] = (cap, done, used, miss, mode, cost)
    return results


@njit(cache=True)
def _middle(
    snr, state, sizes, bounds, curves, table, floor, grid, cost, order, sides
):
    # Aplicar a mesma prioridade de model.select. Tenta proteger o URLLC primeiro.
    # O segundo passe só é necessário quando nenhuma ação o protege.
    last = np.int64(9223372036854775807)
    best = (last, last, last, 0, 0, 0, 0)
    winner = np.zeros(5, np.int64)
    feasible = 0
    upper = np.zeros((3, snr.shape[1] + 1), np.int64)
    for mode in range(3):
        for q in range(snr.shape[1] + 1):
            for i in range(bounds[1], bounds[2]):
                upper[mode, q] += table[-1, sizes[mode, q, i]] * SCALE
    for protect in (True, False):
        for j in order:
            if protect and cost[j] > best[2]:
                break
            e, u, m = grid[j]
            ok = False
            for mode in range(3):
                if protect and upper[mode, u] < floor:
                    continue
                cap, done, used, miss = _score(
                    snr,
                    state,
                    sizes[mode, u],
                    bounds[1],
                    bounds[2],
                    e,
                    curves,
                    table,
                )
                short = max(0, floor - cap)
                if protect and (miss or short):
                    continue
                ok = True
                key = (
                    miss,
                    short,
                    cost[j],
                    -(sides[0, e, 1] + done + sides[1, m, 1]),
                    -(sides[0, e, 2] + used + sides[1, m, 2]),
                    j,
                    mode,
                )
                if key < best:
                    best = key
                    winner[:] = (cap, done, used, miss, mode)
            if protect and ok and cost[j] == 0:
                feasible += 1
        if best[0] != last:
            return best[5], winner, feasible, not protect
        if len(order) < len(grid):
            # Sem solução com custo zero. Ampliar para a grade inteira.
            return 0, winner, 0, True
    raise ValueError("Grade de cotas vazia")


@dataclass(frozen=True)
class Choice:
    quotas: np.ndarray
    per_ue: np.ndarray
    capacity: np.ndarray
    delivered: np.ndarray
    served: np.ndarray
    due: np.ndarray
    missed: np.ndarray
    feasible: int  # triplas distintas que admitem ao menos uma escolha viável
    outage_urllc: bool
    actions: np.ndarray
    next_cursor: np.ndarray
    used_rr: np.ndarray

    @property
    def outage_global(self):
        return self.feasible == 0


class ChoiceOracle(Oracle):
    """O estado das heurísticas só muda ao confirmar o serviço executado."""

    def __init__(
        self, counts, bands, embb_mbps, urllc_mbps, block=640, bler=0.1
    ):
        super().__init__(counts, bands, embb_mbps, urllc_mbps, block, bler)
        self.bounds = np.r_[self.starts, self.counts.sum()].astype(np.int64)
        self.curves = np.ascontiguousarray(
            nr_mcs.parameters(block, bler), dtype=float
        )
        self.se = np.ones(self.bounds[-1])
        self.backlog = np.zeros_like(self.se)
        self.history = deque([np.zeros_like(self.se)], maxlen=10)

    def observe(self, obs, schedule, efficiency):
        assigned = schedule[0]
        counts = assigned.sum(axis=1)
        np.divide(
            np.einsum("ij,ij->i", assigned, efficiency[0]),
            counts,
            out=self.se,
            where=counts > 0,
        )
        self.backlog = obs["buffer_bits"].copy()
        self.history.appendleft(obs["served_bits"].copy())

    def solve(self, snr, state, cursor):
        snr = np.ascontiguousarray(snr, dtype=np.float64)
        cursor = np.asarray(cursor)
        if (
            snr.shape != (self.bounds[-1], self.bands)
            or not np.isfinite(snr).all()
            or snr.min() < 0
            or cursor.shape != (3,)
            or cursor.dtype.kind not in "iu"
            or np.any(cursor < 0)
            or np.any(cursor >= self.counts)
        ):
            raise ValueError("Canal ou cursor inconsistente")
        arrays = (
            state.pending,
            state.partial,
            state.size,
            state.late,
            state.due,
        )
        if any(
            v.shape != self.se.shape
            or v.dtype.kind not in "iu"
            or np.any(v < 0)
            for v in arrays
        ):
            raise ValueError("Estado das filas inconsistente")
        fifo = tuple(np.ascontiguousarray(v, dtype=np.int64) for v in arrays)
        if (
            (fifo[1] >= fifo[2]).any()
            or (fifo[3] + fifo[4] > fifo[0]).any()
            or ((fifo[0] == 0) & (fifo[1] != 0)).any()
        ):
            raise ValueError("Estado inválido da FIFO")
        due = np.add.reduceat(fifo[4], self.starts)
        e, u = self.floors
        a, b, c = max(1, e), max(1, int(due[0])), max(1, int(due[2]))
        if 3 * a * b * c >= 2**63 - 1:
            raise OverflowError("Déficits não representáveis em int64")
        sizes, rr = plans(
            self.counts,
            self.bands,
            cursor,
            self.se,
            self.backlog,
            np.mean(self.history, axis=0),
        )
        inp = snr, fifo, sizes, self.bounds, self.curves, nr_tbs.TBS
        sides = _edges(*inp, e, a, b, c)
        cost = sides[0, self.quotas[:, 0], 5] + sides[1, self.quotas[:, 2], 5]
        # Basta pesquisar as cotas sem déficit quando há solução global.
        order = np.flatnonzero(cost == 0)
        if len(order) == 0:
            order = np.argsort(cost, kind="stable")
        j, middle, count, outage_u = _middle(
            *inp, u, self.quotas, cost, order, sides
        )
        if outage_u and len(order) < len(cost):
            j, middle, count, outage_u = _middle(
                *inp,
                u,
                self.quotas,
                cost,
                np.argsort(cost, kind="stable"),
                sides,
            )
        quotas = self.quotas[j].copy()
        res = np.array(
            [sides[0, quotas[0], :5], middle, sides[1, quotas[2], :5]]
        )
        actions = res[:, 4].astype(np.int8)
        rotates = rr[actions, quotas, np.arange(3)] & (quotas > 0)
        after = (cursor + rotates * quotas) % self.counts
        per_ue = np.concatenate(
            [
                sizes[actions[s], quotas[s], lo:hi]
                for s, (lo, hi) in enumerate(zip(self.bounds, self.bounds[1:]))
            ]
        )
        return Choice(
            quotas,
            per_ue,
            *res[:, :3].T,
            due,
            res[:, 3],
            count,
            outage_u,
            actions,
            after,
            rotates,
        )
