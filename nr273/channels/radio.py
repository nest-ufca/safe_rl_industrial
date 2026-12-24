"""Orçamento de uma estação, um fluxo MISO, potência total uniforme e ruído por recurso."""
import json
from dataclasses import asdict, dataclass

import numpy as np
from gerador_sionna import grade

from channels import nr_mcs


def dbm_to_w(value):
    return 10.0 ** ((float(value) - 30.0) / 10.0)


def gain(h, mode="mrt"):
    """Entrada complexa com o eixo das antenas de transmissão na última posição."""
    h = np.asarray(h)
    norm2 = np.sum(h.real**2 + h.imag**2, axis=-1)
    if mode == "mrt":
        # h é uma linha. O vetor de transmissão é h^H / ||h|| e |h w|² = ||h||².
        return norm2
    if mode == "legacy":
        numer = np.abs(np.sum(h * h, axis=-1)) ** 2
        return np.divide(
            numer,
            norm2,
            out=np.zeros_like(numer, dtype=float),
            where=norm2 > 0,
        )
    raise ValueError("Precodificador desconhecido")


@dataclass(frozen=True)
class Link:
    bandwidth_hz: float
    resources: int
    carrier_hz: float
    mode: str
    precoder: str
    tx_dbm: float
    density_dbm_hz: float
    noise_figure_db: float
    fixed_noise_w: float | None = None
    ceiling_bps_hz: float | None = None

    mcs_block_bits: int | None = None
    mcs_bler_target: float | None = None

    @property
    def nr273(self):
        return self.resources == grade.PRBS

    def __post_init__(self):
        if self.nr273 and (
            self.mode != "matched"
            or self.bandwidth_hz != grade.NOMINAL_HZ
            or self.mcs_block_bits is None
        ):
            raise ValueError("nr273 requer 100 MHz, grade matched e MCS ativo")
        if self.mcs_block_bits is not None or self.mcs_bler_target is not None:
            if self.ceiling_bps_hz is not None:
                raise ValueError("Não combine teto de Shannon e MCS")
            nr_mcs.parameters(self.mcs_block_bits, self.mcs_bler_target)
        if self.mode not in ("matched", "abstract"):
            raise ValueError("mode deve ser matched ou abstract")
        if self.precoder not in ("mrt", "legacy"):
            raise ValueError("Precodificador desconhecido")
        if (
            self.resources < 1
            or int(self.resources) != self.resources
            or self.bandwidth_hz <= 0
            or self.carrier_hz <= 0
        ):
            raise ValueError(
                "Banda, portadora e quantidade de recursos devem ser positivas"
            )
        if not np.isfinite(
            [
                self.bandwidth_hz,
                self.carrier_hz,
                self.tx_dbm,
                self.density_dbm_hz,
                self.noise_figure_db,
            ]
        ).all():
            raise ValueError("Parâmetro de rádio não finito")
        if self.noise_figure_db < 0:
            raise ValueError("Figura de ruído negativa")
        for x in (self.fixed_noise_w, self.ceiling_bps_hz):
            if x is not None and (not np.isfinite(x) or x <= 0):
                raise ValueError("Limite ou potência de ruído inválidos")
        if self.mode == "matched" and self.fixed_noise_w is not None:
            raise ValueError(
                "Ruído fixo só é admitido para comparação no modelo abstrato"
            )

    @classmethod
    def from_yaml(cls, base, radio):
        return cls(
            float(base["bandwidths"][0]),
            int(base["num_available_rbs"][0]),
            float(base["carrier_frequencies"][0]),
            **radio,
        )

    @property
    def width(self):
        return (
            grade.WIDTH_HZ
            if self.nr273
            else self.bandwidth_hz / self.resources
        )

    @property
    def power_per_resource(self):
        return dbm_to_w(self.tx_dbm) / self.resources

    @property
    def noise_per_resource(self):
        if self.fixed_noise_w is not None:
            return self.fixed_noise_w
        return (
            dbm_to_w(self.density_dbm_hz + self.noise_figure_db) * self.width
        )

    def snr(self, h):
        return gain(h, self.precoder) * (
            self.power_per_resource / self.noise_per_resource
        )

    def allocated_mcs(self, h, ue, n_ues):
        return nr_mcs.choose(
            self.snr(h), ue, n_ues, self.mcs_block_bits, self.mcs_bler_target
        )

    def efficiency(self, h):
        if self.mcs_block_bits is not None:
            raise ValueError(
                "Para MCS use allocated_mcs com os recursos de cada UE"
            )
        sinr = self.snr(h)
        se = np.log1p(sinr) / np.log(2)
        if self.ceiling_bps_hz is not None:
            se = np.minimum(se, self.ceiling_bps_hz)
        return se

    def validate_trace(self, bw, fc, n):
        if self.mode == "matched" and not np.isclose(
            self.bandwidth_hz, bw, rtol=0, atol=1e-6
        ):
            raise ValueError(
                "A banda efetiva difere da banda do traço no modo matched"
            )
        if n != self.resources or not np.isclose(
            self.carrier_hz, fc, atol=1e-6, rtol=0
        ):
            raise ValueError("Grade ou portadora incompatível com o traço")

    def stamp(self):
        fields = asdict(self)
        if self.nr273:
            fields.update(
                grade_profile=grade.NR,
                occupied_hz=grade.USED_HZ,
                scs_hz=grade.SCS_HZ,
                symbols=grade.SYMBOLS,
                dmrs_re=grade.DMRS_RE,
                data_re=grade.DATA_RE,
                layers=1,
                tbs="38.214-5.1.3.2",
            )
        if self.mcs_block_bits is None:
            # Mantém a assinatura dos históricos Shannon existentes.
            fields.pop("mcs_block_bits")
            fields.pop("mcs_bler_target")
        else:
            fields["mcs_table"] = "pdsch_table2_eesm_v1"
            fields["mcs_thresholds_sha256"] = nr_mcs.TABLE_SHA256
        return json.dumps(fields, sort_keys=True, allow_nan=False)
