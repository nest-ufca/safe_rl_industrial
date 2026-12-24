"""FIFO industrial com relógio em µs, serviço em bits e chegadas em bit/s."""
from collections import deque

import numpy as np

from .ues import UEs

# Um registro por grupo de mensagens com os mesmos instantes e desfecho.
# t0 e t1 são fronteiras de passo. A entrega no passo da chegada dura 1 passo.
DELIVERED, OVERFLOW, EXPIRED, PENDING = 1, 2, 3, 4
EVENT = np.dtype(
    [
        ("ue", "i4"),
        ("t0", "i4"),
        ("t1", "i4"),
        ("status", "i1"),
        ("count", "i8"),
    ]
)


def positive_int(x, name):
    if isinstance(x, bool) or not np.isfinite(x) or x <= 0 or int(x) != x:
        raise ValueError(f"{name} precisa ser um inteiro positivo")
    return int(x)


class PacketQueue:
    """Fila FIFO. Só a primeira mensagem pode ter serviço parcial."""

    def __init__(self, ue, packet_bits, limit_bits, max_steps, events):
        self.ue = ue
        self.size = positive_int(packet_bits, "packet_bits")
        self.limit = positive_int(limit_bits, "limit_bits")
        self.max_steps = positive_int(max_steps, "max_steps")
        if self.size > self.limit:
            raise ValueError("O pacote não cabe na fila")
        self.events = events
        self.batches = deque()
        self.partial = 0.0
        self.pending = 0
        self.birth_sum = 0

    @property
    def bits(self):
        return self.pending * self.size - self.partial

    def _remove(self, count, stop, status):
        while count:
            birth, available = self.batches[0]
            n = min(count, available)
            if n == available:
                self.batches.popleft()
            else:
                self.batches[0] = (birth, available - n)
            self.pending -= n
            self.birth_sum -= birth * n
            self.events.append((self.ue, birth, stop, status, n))
            count -= n

    def advance(self, t, incoming, capacity):
        if (
            incoming < 0
            or int(incoming) != incoming
            or not np.isfinite(capacity)
            or capacity < 0
        ):
            raise ValueError("Número de mensagens ou capacidade inválida")
        # Chegadas antes do serviço. Nunca há admissão parcial.
        admitted = min(
            int(incoming), int((self.limit - self.bits) // self.size)
        )
        overflow = int(incoming) - admitted
        if overflow:
            self.events.append((self.ue, t, t, OVERFLOW, overflow))
        if admitted:
            self.batches.append((t, admitted))
            self.pending += admitted
            self.birth_sum += t * admitted

        # A capacidade ociosa se perde. Progresso é exclusivo da mensagem em curso.
        used = min(float(capacity), self.bits)
        progress = self.partial + used
        sent = min(self.pending, int((progress + 1e-9) // self.size))
        self._remove(sent, t + 1, DELIVERED)
        self.partial = (
            max(0.0, progress - sent * self.size) if self.pending else 0.0
        )

        expired, wasted = 0, 0.0
        if self.batches and t + 1 - self.batches[0][0] >= self.max_steps:
            expired = self.batches[0][1]
            wasted = self.partial
            self._remove(expired, t + 1, EXPIRED)
            self.partial = 0.0
        age_steps = (
            (t + 1 - self.birth_sum / self.pending) if self.pending else 0.0
        )
        return (
            sent,
            used,
            overflow,
            expired,
            wasted,
            self.bits,
            age_steps,
            self.pending,
        )


class TimedUEs(UEs):
    """Cenário industrial estático. A composição dos slices segue IndustrialAssociation."""

    def __init__(self, number, tti_us, ue_config, requirements):
        self.tti_us = positive_int(tti_us, "tti_us")
        self.embb_arrival_model = requirements["embb"].get(
            "arrival_model", "poisson_mbps"
        )
        self.urllc_arrival_model = requirements["urllc"].get(
            "arrival_model", "poisson_mbps"
        )
        self.mmtc_arrival_model = requirements["mmtc"].get(
            "arrival_model", "poisson_mbps"
        )
        self.poisson_means_mbps = np.array(
            [
                requirements[name].get(
                    "offered_mbps", requirements[name].get("ue_throughput", 0)
                )
                for name in ("embb", "urllc", "mmtc")
            ],
            dtype=float,
        )
        self.mmtc_probability = requirements["mmtc"].get(
            "active_probability", 0.5
        )
        self.urllc_period_us = requirements["urllc"].get("period_us", 0)
        self.urllc_phase_counts = np.asarray(
            requirements["urllc"].get("phase_counts", []), dtype=int
        )
        self.max_number_ues = number
        self.buffer_bytes = positive_int(
            ue_config["buffer_bytes"], "buffer_bytes"
        )
        self.max_age_us = positive_int(
            ue_config["max_age_ms"] * 1000, "max_age_us"
        )
        if self.max_age_us % self.tti_us:
            raise ValueError(
                "A expiração deve coincidir com uma fronteira de passo"
            )
        step_limit = self.max_age_us // self.tti_us
        sizes, deadlines, strict = [], [], []
        for name in ("embb", "urllc", "mmtc"):
            req = requirements[name]
            n = positive_int(req["number_ues"], "number_ues")
            sizes += [
                positive_int(req["packet_bytes"], "packet_bytes") * 8
            ] * n
            deadlines += [
                positive_int(req["latency"] * 1000, "deadline_us")
            ] * n
            if not isinstance(req["strict_deadline"], bool):
                raise ValueError("strict_deadline deve ser booleano")
            strict += [req["strict_deadline"]] * n
        if len(sizes) != number or max(deadlines) >= self.max_age_us:
            raise ValueError(
                "Verifique o número de UEs e a expiração em relação aos prazos"
            )
        self.pkt_sizes = np.array(sizes, dtype=np.int64)
        self.deadline_us = np.array(deadlines, dtype=np.int64)
        self.strict = np.array(strict, dtype=bool)
        self.max_buffer_latencies = np.full(number, step_limit)
        self.max_buffer_pkts = self.buffer_bytes * 8 // self.pkt_sizes
        self.events = []
        self.buffers = [
            PacketQueue(
                i, size, self.buffer_bytes * 8, step_limit, self.events
            )
            for i, size in enumerate(sizes)
        ]
        self.step_index = 0
        self.residual = np.zeros(number)

    def update_ues(self, *args, **kwargs):
        raise NotImplementedError(
            "A associação industrial é fixa durante o episódio"
        )

    def get_pkt_throughputs(
        self,
        sched_decision,
        spectral_efficiencies,
        bandwidth,
        num_available_rbs,
        pkt_sizes,
    ):
        """Capacidade sem arredondamento, em equivalentes de pacote por passo."""
        rate = (float(bandwidth) / num_available_rbs) * np.sum(
            sched_decision * spectral_efficiencies, axis=1
        )
        return rate * self.tti_us / (1e6 * pkt_sizes)

    def step(
        self,
        sched_decision,
        traffics,
        spectral_efficiencies,
        bandwidths,
        num_available_rbs,
        *,
        transport_bits=None,
    ):
        rate = np.asarray(traffics, dtype=float)
        if rate.shape != self.residual.shape or not np.all(
            np.isfinite(rate) & (rate >= 0)
        ):
            raise ValueError("Taxas oferecidas inválidas")
        if not np.all(
            np.isfinite(spectral_efficiencies) & (spectral_efficiencies >= 0)
        ):
            raise ValueError("Eficiência espectral inválida")
        if transport_bits is not None:
            capacity = np.asarray(transport_bits)
            if (
                capacity.shape != self.pkt_sizes.shape
                or capacity.dtype.kind not in "iu"
                or np.any(capacity < 0)
                or np.any(capacity % 8)
                or len(sched_decision) != 1
                or np.any((capacity > 0) & (sched_decision[0].sum(1) == 0))
            ):
                raise ValueError("TBS inválido para a alocação do TTI")
            packets = capacity / self.pkt_sizes
        else:
            packets = np.zeros(self.max_number_ues)
            for b in range(len(sched_decision)):
                packets += self.get_pkt_throughputs(
                    sched_decision[b],
                    spectral_efficiencies[b],
                    bandwidths[b],
                    num_available_rbs[b],
                    self.pkt_sizes,
                )
            capacity = packets * self.pkt_sizes
        # A fonte produz mensagens inteiras. O saldo ainda não entrou na fila.
        source = rate * self.tti_us / 1e6
        total = self.residual + source
        arrivals = np.floor((total + 1e-9) / self.pkt_sizes).astype(np.int64)
        self.residual = np.maximum(total - arrivals * self.pkt_sizes, 0.0)
        rows = [
            q.advance(self.step_index, int(a), c)
            for q, a, c in zip(self.buffers, arrivals, capacity)
        ]
        sent, used, overflow, expired, wasted, backlog, age, pending = map(
            np.asarray, zip(*rows)
        )
        self.step_index += 1
        return {
            "source_bits": source,
            "source_residual_bits": self.residual.copy(),
            "pkt_incoming": arrivals,
            "pkt_throughputs": packets,
            "capacity_bits": capacity,
            "served_bits": used,
            "pkt_effective_thr": sent,
            "buffer_occupancies": backlog / (8 * self.buffer_bytes),
            "buffer_bits": backlog,
            "pending_pkts": pending,
            "buffer_latencies": age * self.tti_us / 1000,
            "dropped_pkts": overflow + expired,
            "overflow_pkts": overflow,
            "expired_pkts": expired,
            "expired_partial_bits": wasted,
        }

    def export(self):
        # Fotografar pendências sem interromper a fila ou duplicá-las em nova leitura.
        pending = [
            (q.ue, born, self.step_index, PENDING, count)
            for q in self.buffers
            for born, count in q.batches
        ]
        return {
            "clock_version": 1,
            "embb_arrival_model": self.embb_arrival_model,
            "urllc_arrival_model": self.urllc_arrival_model,
            "mmtc_arrival_model": self.mmtc_arrival_model,
            "poisson_means_mbps": self.poisson_means_mbps.copy(),
            "mmtc_active_probability": self.mmtc_probability,
            "urllc_period_us": self.urllc_period_us,
            "urllc_phase_counts": self.urllc_phase_counts.copy(),
            "tti_us": self.tti_us,
            "packet_bits": self.pkt_sizes.copy(),
            "max_age_us": self.max_age_us,
            "buffer_bytes": self.buffer_bytes,
            "deadline_us": self.deadline_us.copy(),
            "strict_deadline": self.strict.copy(),
            "packet_events": np.array(self.events + pending, dtype=EVENT),
            "elapsed_steps": self.step_index,
        }
