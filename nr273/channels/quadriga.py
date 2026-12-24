from typing import Optional

import numpy as np

from channels import nr_mcs
from channels.channel_source import ChannelSource
from channels.radio import Link, dbm_to_w
from sixg_radio_mgmt import Channel


class QuadrigaChannels(Channel):
    def __init__(
        self,
        max_number_ues: int,
        max_number_basestations: int,
        num_available_rbs: np.ndarray,
        rng: np.random.Generator = np.random.default_rng(),
        root_path: str = "",
        scenario_name: str = "",
    ) -> None:
        super().__init__(
            max_number_ues, max_number_basestations, num_available_rbs, rng
        )
        self.thermal_noise_power = 10e-14
        self.transmission_power = 0.1  # 0.1 Watts = 20 dBm
        self.link = None
        self.transport_bits = None
        self.mcs_history = []
        self.sample_us = None
        self.episode_number = -1
        self.episode_channels = np.empty([])
        self.source = ChannelSource()
        self.source_json = None
        self.source_root = root_path or "."

    def configure_source(self, config, tti_us, steps):
        self.source = ChannelSource.parse(config, self.source_root)
        self.source.validate(self.link, self.max_number_ues, tti_us, steps)
        self.episode_number = -1

    def configure_radio(self, base, radio):
        if self.max_number_basestations != 1:
            raise ValueError("O modelo MISO industrial requer uma estação")
        self.link = Link.from_yaml(base, radio)
        self.transport_bits = None
        self.mcs_history.clear()
        self.transmission_power = dbm_to_w(self.link.tx_dbm)
        self.thermal_noise_power = self.link.noise_per_resource

    def radio_export(self):
        if self.link is None:
            return {}
        data = dict(
            radio_json=self.link.stamp(),
            noise_resource_w=self.link.noise_per_resource,
            power_resource_w=self.link.power_per_resource,
            width_resource_hz=self.link.width,
            trace_bandwidth_hz=self.trace_bandwidth_hz,
            trace_carrier_hz=self.trace_carrier_hz,
            trace_sample_us=self.sample_us,
            trace_tx_dbm=self.trace_power_dbm,
            trace_width_field_hz=self.trace_width_field_hz,
        )
        if self.source_json is not None:
            data["channel_source_json"] = self.source_json
        if self.link.mcs_block_bits is not None:
            data["mcs_per_ue"] = np.asarray(
                self.mcs_history, dtype=np.int8
            ).reshape(-1, self.max_number_ues)
        return data

    def step(
        self,
        step_number: int,
        episode_number: int,
        mobilities: np.ndarray,
        sched_decision: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.episode_number != episode_number:
            self.mcs_history.clear()
            self.episode_channels = self.read_mat_files(episode_number)
            self.episode_number = episode_number

        if sched_decision is not None:
            return self.calc_spectral_eff(sched_decision, step_number)
        else:
            spectral_efficiencies = [
                np.ones((self.max_number_ues, self.num_available_rbs[i]))
                for i in np.arange(self.max_number_basestations)
            ]
        return np.array(spectral_efficiencies)

    def calc_spectral_eff(
        self, sched_decision: np.ndarray, step_number: int
    ) -> np.ndarray:
        if self.link is not None:
            # O resultado guarda somente os recursos de fato alocados.
            u, b = np.nonzero(sched_decision[0])
            h = self.episode_channels[0, :, u, b, step_number]
            out = np.zeros_like(sched_decision, dtype=float)
            if self.link.mcs_block_bits is None:
                out[0, u, b] = self.link.efficiency(h)
            else:
                # Adaptação local com H(t), independente do atraso do inter-slice.
                indices = self.link.allocated_mcs(h, u, self.max_number_ues)
                out[0, u, b] = nr_mcs.efficiency(indices[u])
                self.mcs_history.append(indices)
                if self.link.nr273:
                    from channels.nr_tbs import bits

                    self.transport_bits = bits(
                        indices, np.bincount(u, minlength=self.max_number_ues)
                    )
            return out
        # Compatibilidade bit a bit com os YAML sem a seção radio.
        x = self.episode_channels.shape
        allocated_rbs_channels = np.zeros(
            (1, self.max_number_ues, x[3]), dtype="complex"
        )
        for u in range(x[2]):
            for rb in range(x[3]):
                channel_herm = self.episode_channels[
                    :, :, u, rb, step_number
                ].conj()
                channel_norm = np.linalg.norm(channel_herm)
                w = channel_herm / channel_norm
                aux = np.dot(
                    self.episode_channels[:, :, u, rb, step_number], w.conj().T
                )
                allocated_rbs_channels[0, u, rb] = aux[0, 0]

        # Sum transmitter and receiver antennas, and changing dimensions to
        # B x U x R to match sched_decision dimensions. After multiplying
        # with sched_decision, we obtain the channels only in the allocated RB
        allocated_rbs_channels = allocated_rbs_channels * sched_decision

        allocated_rbs_rsrp = np.power(np.abs(allocated_rbs_channels), 2)
        spectral_efficiencies = np.log2(
            1
            + (
                (self.transmission_power / self.num_available_rbs[0])
                * allocated_rbs_rsrp
                / self.thermal_noise_power
            )
        )
        return spectral_efficiencies

    def read_mat_files(self, episode: int) -> np.ndarray:
        h, config, self.source_json = self.source.load(int(episode) + 1)
        self.sample_us = float(config["ttiDuration"]) * 1e6
        self.trace_bandwidth_hz = float(config["bandwidth"])
        self.trace_carrier_hz = float(config["carrierFreq"])
        self.trace_power_dbm = float(config["txPowerBS"])
        self.trace_width_field_hz = float(config["widthRB"])
        if self.link is not None:
            if h.ndim != 5 or h.shape[:2] != (1, 4) or not np.iscomplexobj(h):
                raise ValueError("Esperada resposta complexa 4 Tx e 1 Rx")
            self.link.validate_trace(
                self.trace_bandwidth_hz, self.trace_carrier_hz, h.shape[3]
            )
            if (
                self.link.nr273
                and self.trace_width_field_hz != self.link.width
            ):
                raise ValueError("Largura de PRB incompatível com o rádio")
            for field, value in (
                ("numOfTxAntEle", 4),
                ("numOfRxAntEle", 1),
                ("numOfRBs", h.shape[3]),
                ("numTotalOfRBs", h.shape[3]),
                ("numOfUEs", h.shape[2]),
            ):
                if config[field] != value:
                    raise ValueError(f"Metadado incompatível: {field}")
        if (
            h.ndim != 5
            or h.shape[0] != 1
            or h.shape[2] != self.max_number_ues
            or h.shape[3] != self.num_available_rbs[0]
        ):
            raise ValueError(
                f"Dimensões de H incompatíveis no episódio {episode}: {h.shape}"
            )
        return h

    def validate_sampling(self, tti_us, steps):
        if not np.isclose(self.sample_us, tti_us, atol=1e-6, rtol=0):
            raise ValueError(
                f"Canal com intervalo de {self.sample_us} µs e simulador com {tti_us} µs"
            )
        if self.episode_channels.shape[-1] < steps:
            raise ValueError("A série de canal é mais curta que o episódio")
