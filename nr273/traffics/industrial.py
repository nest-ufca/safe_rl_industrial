import numpy as np

from sixg_radio_mgmt import Traffic


class IndustrialTraffic(Traffic):
    """Tráfego industrial. A interface comum representa toda oferta em bit/s."""

    def __init__(
        self,
        max_number_ues: int,
        rng: np.random.Generator | None = None,
        root_path: str = "",
        *,
        urllc_trace_bps: np.ndarray | None = None,
        tti_us: int | None = None,
    ) -> None:
        super().__init__(
            max_number_ues, rng if rng is not None else np.random.default_rng()
        )
        self.urllc_trace_bps = urllc_trace_bps
        self.tti_us = tti_us
        self._packet_rng = {}
        self.last_mmtc_active = None
        self._phases = None

    def _stream(self, name):
        # O salto 1, após os sorteios legados de eMBB e URLLC, preserva o
        # URLLC do cenário A anterior. Os saltos não avançam o RNG compartilhado.
        if name not in self._packet_rng:
            jumps = {"urllc": 1, "embb": 2, "mmtc": 3}[name]
            self._packet_rng[name] = np.random.Generator(
                self.rng.bit_generator.jumped(jumps)
            )
        return self._packet_rng[name]

    def _periodic(self, req, t, packet_bits):
        period = req["period_us"]
        if not np.isfinite(period) or period <= 0 or period % self.tti_us:
            raise ValueError(
                "period_us precisa ser múltiplo positivo de tti_us"
            )
        steps = int(period / self.tti_us)
        if self._phases is None:
            n = req["number_ues"]
            counts = req.get("phase_counts")
            if counts is None:
                phases = np.arange(n) % steps
            else:
                counts = np.asarray(counts)
                if (
                    counts.shape != (steps,)
                    or counts.dtype.kind not in "iu"
                    or (counts < 0).any()
                    or counts.sum() != n
                ):
                    raise ValueError(
                        "phase_counts deve distribuir todos os UEs pelas fases"
                    )
                phases = np.repeat(np.arange(steps), counts)
            # Um UE conserva a fase no episódio. A permutação evita associar
            # sistematicamente as primeiras fases aos primeiros índices de canal.
            self._phases = self._stream("urllc").permutation(phases)
        return (self._phases == t % steps) * (packet_bits * 1e6 / self.tti_us)

    def _rates(self, name, req, t):
        n = req["number_ues"]
        model = req.get("arrival_model", "poisson_mbps")
        if model not in ("poisson_mbps", "poisson_packets") and not (
            name == "urllc" and model == "periodic"
        ):
            raise ValueError(
                f"Modelo de chegada desconhecido em {name}: {model}"
            )
        offered = float(req.get("offered_mbps", req["ue_throughput"]))
        if not np.isfinite(offered) or offered < 0:
            raise ValueError(f"Oferta inválida em {name}")
        # Mantém os sorteios legados na ordem histórica, inclusive para um
        # traço ou perfil periódico. Só poisson_mbps entrega esses valores.
        layers = (
            req.get("paired_layers")
            if name == "embb" and model == "poisson_packets"
            else None
        )
        if layers is not None:
            unit = float(req["paired_unit_mbps"])
            if (
                not isinstance(layers, int)
                or not 1 <= layers <= 100
                or not np.isfinite(unit)
                or unit <= 0
            ):
                raise ValueError("Parâmetros inválidos de pareamento")
            levels = round(offered / unit)
            if levels > layers or not np.isclose(
                levels * unit, offered, rtol=0, atol=1e-10
            ):
                raise ValueError(
                    "Para outra oferta remova paired_layers ou use múltiplos de paired_unit_mbps"
                )
        # O fluxo compartilhado consome os mesmos números para as três ofertas.
        legacy = self.rng.poisson(
            2 * unit if layers is not None else offered, n
        )
        if name == "urllc" and self.urllc_trace_bps is not None:
            row = self.urllc_trace_bps[t]
            if row.shape != (n,):
                raise ValueError(
                    "A largura do traço deve coincidir com o número de UEs URLLC"
                )
            return row
        if model == "poisson_mbps":
            return legacy * 1e6
        if (
            self.tti_us is None
            or not np.isfinite(self.tti_us)
            or self.tti_us <= 0
        ):
            raise ValueError("A geração por pacotes requer tti_us positivo")
        size = req["packet_bytes"]
        if (
            isinstance(size, bool)
            or not np.isfinite(size)
            or size <= 0
            or int(size) != size
        ):
            raise ValueError("packet_bytes deve ser um inteiro positivo")
        packet_bits = 8 * int(size)
        if model == "periodic":
            return self._periodic(req, t, packet_bits)
        mean_packets = offered * self.tti_us / packet_bits
        if layers is None:
            counts = self._stream(name).poisson(mean_packets, n)
        else:
            parts = self._stream(name).poisson(
                unit * self.tti_us / packet_bits, (layers, n)
            )
            counts = parts[:levels].sum(axis=0)
        return counts * (packet_bits * 1e6 / self.tti_us)

    def step(
        self,
        slice_ue_assoc: np.ndarray,
        slice_req: dict,
        step_number: int,
        episode_number: int,
    ) -> np.ndarray:
        traffic_per_ue = np.zeros(self.max_number_ues)
        start = 0
        for name in ("embb", "urllc", "mmtc"):
            req = slice_req[name]
            n = req["number_ues"]
            if name == "mmtc":
                p = req["active_probability"]
                if not 0 <= p <= 1:
                    raise ValueError(
                        "Probabilidade de atividade mMTC inválida"
                    )
                self.last_mmtc_active = self.rng.random(n) >= 1.0 - p
            rates = self._rates(name, req, step_number)
            if name == "mmtc":
                # Sorteia para todos e aplica a máscara. Alterar p preserva os
                # sorteios dos UEs que continuam ativos nas duas execuções.
                rates = rates * self.last_mmtc_active
            traffic_per_ue[start : start + n] = rates
            start += n
        return traffic_per_ue
