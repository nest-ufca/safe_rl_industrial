"""Métricas de mensagem na saída da fila, com censura da janela final."""
import numpy as np

from sixg_radio_mgmt.sixg_radio_mgmt.timed_ues import (
    DELIVERED,
    EXPIRED,
    OVERFLOW,
    PENDING,
)

SLICES = ("embb", "urllc", "mmtc")


def packet_metrics(data):
    """Conta por UE e por coorte de nascimento. As falhas incluem os descartes."""
    if int(data["clock_version"]) != 1:
        raise ValueError("Versão de histórico desconhecida")
    step_us = int(data["tti_us"])
    steps = int(data["elapsed_steps"])
    members = data["slice_ue_assoc"]
    arrivals = data["pkt_incoming"]
    if (
        steps < 1
        or members.shape[0] != steps
        or not np.all(members == members[0])
    ):
        raise ValueError("Esperada associação industrial fixa no episódio")
    events = data["packet_events"]
    ue, start, stop, status, count = (events[k] for k in events.dtype.names)
    if (
        np.any(start < 0)
        or np.any(start >= steps)
        or np.any(stop < start)
        or np.any(stop > steps)
        or np.any(count <= 0)
        or np.any(~np.isin(status, [DELIVERED, OVERFLOW, EXPIRED, PENDING]))
    ):
        raise ValueError("Evento inválido")
    totals = np.zeros_like(arrivals, dtype=np.int64)
    np.add.at(totals, (start, ue), count)
    if not np.array_equal(totals, arrivals):
        raise ValueError(
            "As mensagens registradas não coincidem com as chegadas"
        )
    # Para prazo estrito, a igualdade só é proibida quando cai na fronteira.
    windows = (
        data["deadline_us"] - data["strict_deadline"].astype(np.int64)
    ) // step_us
    eligible = start + windows[ue] <= steps
    delivered = status == DELIVERED
    on_time = delivered & ((stop - start) <= windows[ue])
    result = {}
    for name, by_ue in zip(SLICES, members[0]):
        chosen = by_ue[ue].astype(bool)
        closed = chosen & eligible
        denominator = int(count[closed].sum())
        failed = int(count[closed & ~on_time].sum())
        result[name + "_elegiveis"] = denominator
        result[name + "_falhas"] = failed
        result[name + "_falhas_pct"] = (
            100 * failed / denominator if denominator else None
        )
        result[name + "_censuradas"] = int(count[chosen & ~eligible].sum())
        # Contabilidade de todas as mensagens (inclusive as censuradas).
        for label, mask in (
            ("entregues_no_prazo", on_time),
            ("entregues_tarde", delivered & ~on_time),
            ("expiradas", status == EXPIRED),
            ("overflow", status == OVERFLOW),
            ("pendentes", status == PENDING),
        ):
            result[name + "_" + label] = int(count[chosen & mask].sum())
        selected = chosen & delivered
        result[name + "_tempo_entrega_ms"] = (
            float(
                np.average(
                    stop[selected] - start[selected], weights=count[selected]
                )
                * step_us
                / 1000
            )
            if selected.any()
            else None
        )
    return result


def aggregate_packets(rows):
    """Reunir numeradores e denominadores, sem fazer a média de percentuais."""
    result = {}
    for name in SLICES:
        for label in (
            "falhas",
            "elegiveis",
            "censuradas",
            "entregues_no_prazo",
            "entregues_tarde",
            "expiradas",
            "overflow",
            "pendentes",
        ):
            key = name + "_" + label
            result[key] = sum(row[key] for row in rows)
        n = result[name + "_elegiveis"]
        result[name + "_falhas_pct"] = (
            100 * result[name + "_falhas"] / n if n else None
        )
        key = name + "_tempo_entrega_ms"
        counts = [
            r[name + "_entregues_no_prazo"] + r[name + "_entregues_tarde"]
            for r in rows
        ]
        result[key] = (
            sum((r[key] or 0) * n for r, n in zip(rows, counts)) / sum(counts)
            if sum(counts)
            else None
        )
    return result
