"""Busca exaustiva de cotas de um TTI. Ordem dos slices: eMBB, URLLC, mMTC."""

from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

import numpy as np
from gerador_sionna import grade

from channels import nr_mcs, nr_tbs

SLICES = ("embb", "urllc", "mmtc")
TTI_US = 250
# Unidade interna de 1/40 bit. No NR o TBS inteiro é multiplicado por 40.
SCALE = 40


@dataclass(frozen=True)
class State:
    """Estado logo após as chegadas e antes do serviço, por UE."""

    pending: np.ndarray  # inclui a mensagem parcialmente servida
    partial: np.ndarray  # progresso na primeira mensagem, em 1/40 bit
    size: np.ndarray  # 1/40 bit por mensagem
    late: np.ndarray  # mensagens já atrasadas ainda à frente na FIFO
    due: np.ndarray  # última oportunidade de entrega neste TTI


def snapshot(ues, arrivals):
    """Lê as filas sem antecipar as chegadas seguintes nem alterar o relógio."""
    if ues.tti_us != TTI_US:
        raise ValueError("O Oracle requer TTI de 250 µs")
    arrivals = np.asarray(arrivals)
    if (
        arrivals.shape != ues.pkt_sizes.shape
        or arrivals.dtype.kind not in "iu"
        or (arrivals < 0).any()
    ):
        raise ValueError("Esperadas chegadas inteiras não negativas por UE")
    windows = (ues.deadline_us - ues.strict.astype(int)) // TTI_US
    if (windows < 1).any():
        raise ValueError("O prazo deve permitir ao menos um TTI")
    now = ues.step_index
    pending = arrivals.astype(np.int64)
    partial, late, due = np.zeros((3, len(arrivals)), dtype=np.int64)
    for i, q in enumerate(ues.buffers):
        if q.bits + arrivals[i] * q.size > q.limit:
            raise ValueError(
                "Overflow na admissão. O modelo exige buffer suficiente."
            )
        pending[i] += q.pending
        partial[i] = round(q.partial * SCALE)
        last_birth = now + 1 - windows[i]
        for birth, count in q.batches:
            if birth > last_birth:
                break
            if birth == last_birth:
                due[i] += count
            else:
                late[i] += count
        if last_birth == now:
            due[i] += arrivals[i]
    return State(pending, partial, ues.pkt_sizes * SCALE, late, due)


def rate_floor(mbps, users):
    """Capacidade mínima total do slice em unidades de 1/40 bit por TTI."""
    value = Decimal(str(mbps)) * int(users) * TTI_US * SCALE
    if (
        not value.is_finite()
        or value < 0
        or value != int(value)
        or value > 2**52
    ):
        raise ValueError(
            "Use uma meta não negativa com até quatro casas decimais"
        )
    return int(value)


@dataclass(frozen=True)
class Decision:
    quotas: np.ndarray
    per_ue: np.ndarray
    capacity: np.ndarray  # por slice, 1/40 bit
    delivered: np.ndarray  # por slice, 1/40 bit de pacotes completos
    served: np.ndarray  # por slice, 1/40 bit de serviço, inclusive parcial
    due: np.ndarray
    missed: np.ndarray
    feasible: int  # quantas cotas atendem a todos
    feasible_urllc: int  # quantas cotas atendem ao URLLC

    @property
    def outage_global(self):
        return self.feasible == 0

    @property
    def outage_urllc(self):
        return self.feasible_urllc == 0


def select(capacity, delivered, served, missed, due, floors):
    """Linhas = candidatas, colunas = slices. Mantém empates até o fim."""
    e, u = floors
    short_e = np.maximum(0, e - capacity[:, 0])
    short_u = np.maximum(0, u - capacity[:, 1])
    ok_u = (missed[:, 1] == 0) & (short_u == 0)
    ok_all = ok_u & (short_e == 0) & (missed[:, 0] == 0) & (missed[:, 2] == 0)

    if ok_all.any():
        keep = ok_all.copy()
    else:
        if ok_u.any():
            keep = ok_u.copy()
        else:
            # Minimizar as perdas urgentes antes do déficit de taxa do URLLC.
            keep = missed[:, 1] == missed[:, 1].min()
            keep &= short_u == short_u[keep].min()
        # Soma de três déficits relativos. Denominador comum evita empates
        # falsos por ponto flutuante. O caso de denominador zero tem déficit zero.
        a, b, c = max(1, e), max(1, int(due[0])), max(1, int(due[2]))
        dtype = object if 3 * a * b * c > np.iinfo(np.int64).max else np.int64
        cost = (
            short_e.astype(dtype) * b * c
            + missed[:, 0].astype(dtype) * a * c
            + missed[:, 2].astype(dtype) * a * b
        )
        keep &= cost == cost[keep].min()

    for values in (delivered.sum(axis=1), served.sum(axis=1)):
        keep &= values == values[keep].max()
    return int(np.flatnonzero(keep)[0]), int(ok_all.sum()), int(ok_u.sum())


@lru_cache(maxsize=8)
def triples(bands):
    """Cada partição inteira aparece uma única vez, inclusive as cotas zero."""
    e, u = np.triu_indices(bands + 1)
    grid = np.column_stack((e, u - e, bands - u)).astype(np.int32)
    grid.flags.writeable = False
    return grid


class _RRPlan:
    """Geometria RR comum aos TTIs com o mesmo cursor. Não armazena o canal."""

    def __init__(self, bands, s, n, cursor):
        # Os extremos têm apenas B+1 intervalos distintos. A posição do
        # intervalo central depende de duas cotas, inclusive a do eMBB.
        if s == 1:
            left, quota = triples(bands)[:, :2].T
        else:
            quota = np.arange(bands + 1, dtype=np.int32)
            left = np.zeros_like(quota) if s == 0 else bands - quota
        users = np.arange(n, dtype=np.int32)
        rr = (users - cursor) % n
        sizes = quota[:, None] // n + (rr < quota[:, None] % n)
        first = (
            left[:, None] + np.cumsum(sizes, axis=1, dtype=np.int32) - sizes
        )
        # Mesma faixa do mesmo UE em várias candidatas exige apenas um MCS.
        base = bands + 1
        code = (users * base + first) * base + sizes
        self.nr273 = bands == grade.PRBS
        code[sizes == 0] = 0
        keys, inverse = np.unique(code.ravel(), return_inverse=True)
        self.mapping = inverse.reshape(code.shape).astype(np.int32)
        self.users = keys // (base * base)
        self.length = keys % base
        self.group = np.repeat(np.arange(len(keys)), self.length)
        ends = self.length.cumsum()
        self.frequency = (keys // base % base + self.length - ends)[
            self.group
        ] + np.arange(ends[-1])
        self.user_rb = self.users[self.group]

    def evaluate(self, snr, state, sl, block, bler):
        # Cada grupo é um par (UE, intervalo). O grupo zero é a alocação vazia.
        idx = nr_mcs.choose(
            snr[sl][self.user_rb, self.frequency],
            self.group,
            len(self.length),
            block,
            bler,
        )
        if self.nr273:
            cap = nr_tbs.bits(idx, self.length) * SCALE
        else:
            cap = (
                np.rint(10000 * nr_mcs.efficiency(idx)).astype(np.int64)
                * self.length
            )
        i = sl.start + self.users
        size = state.size[i]
        part = state.partial[i]
        used = np.minimum(cap, state.pending[i] * size - part)
        completed = (part + used) // size
        rescued = np.clip(completed - state.late[i], 0, state.due[i])
        # Sem recursos, nenhum pacote é concluído, mesmo se houver progresso prévio.
        return tuple(
            x[self.mapping].sum(axis=1)
            for x in (cap, completed * size, used, rescued)
        )


@lru_cache(maxsize=128)
def _plan(bands, s, n, cursor):
    return _RRPlan(bands, s, n, cursor)


class Oracle:
    """Decisão pura. O chamador avança o cursor somente depois de aplicar a cota."""

    def __init__(
        self, counts, bands, embb_mbps, urllc_mbps, block=640, bler=0.1
    ):
        counts = np.asarray(counts)
        if (
            counts.shape != (3,)
            or counts.dtype.kind not in "iu"
            or counts.min() < 1
            or counts.max() > 100
            or not isinstance(bands, (int, np.integer))
            or not (1 <= bands <= 100 or bands == grade.PRBS)
        ):
            raise ValueError(
                "Esperados três slices não vazios e de 1 a 100 recursos ou 273 PRBs"
            )
        self.counts = counts.astype(np.int32)
        self.bands = int(bands)
        self.starts = np.r_[0, self.counts.cumsum()[:-1]]
        self.floors = (
            rate_floor(embb_mbps, counts[0]),
            rate_floor(urllc_mbps, counts[1]),
        )
        self.block = block
        self.bler = bler
        self.quotas = triples(self.bands)

    def solve(self, snr, state, cursor):
        snr = np.asarray(snr)
        cursor = np.asarray(cursor)
        if (
            snr.shape != (self.counts.sum(), self.bands)
            or cursor.shape != (3,)
            or cursor.dtype.kind not in "iu"
            or (cursor < 0).any()
            or (cursor >= self.counts).any()
        ):
            raise ValueError("SNR ou cursor RR incompatível com a grade")
        if not np.all(np.isfinite(snr) & (snr >= 0)):
            raise ValueError("A SNR precisa ser linear, finita e não negativa")
        if any(
            x.shape != (len(snr),) or x.dtype.kind not in "iu" or (x < 0).any()
            for x in (
                state.pending,
                state.partial,
                state.size,
                state.late,
                state.due,
            )
        ):
            raise ValueError("Estado da FIFO inválido")
        if (
            (state.partial >= state.size).any()
            or (state.late + state.due > state.pending).any()
            or ((state.pending == 0) & (state.partial != 0)).any()
        ):
            raise ValueError("Progresso ou prazos inconsistentes")
        due = np.add.reduceat(state.due, self.starts)
        capacity, delivered, served, rescued = np.empty(
            (4, len(self.quotas), 3), dtype=np.int64
        )
        for s, (start, count) in enumerate(zip(self.starts, self.counts)):
            plan = _plan(self.bands, s, int(count), int(cursor[s]))
            values = plan.evaluate(
                snr, state, slice(start, start + count), self.block, self.bler
            )
            for dest, src in zip(
                (capacity, delivered, served, rescued), values
            ):
                dest[:, s] = src if s == 1 else src[self.quotas[:, s]]
        missed = due - rescued
        k, feasible, feasible_u = select(
            capacity, delivered, served, missed, due, self.floors
        )
        quotas = self.quotas[k].copy()
        per_ue = np.concatenate(
            [
                q // n + ((np.arange(n) - start) % n < q % n)
                for q, n, start in zip(quotas, self.counts, cursor)
            ]
        ).astype(np.int32)
        return Decision(
            quotas,
            per_ue,
            capacity[k].copy(),
            delivered[k].copy(),
            served[k].copy(),
            due,
            missed[k].copy(),
            feasible,
            feasible_u,
        )
