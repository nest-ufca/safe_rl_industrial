"""Fonte do canal industrial. O Python do MARLSafe nunca importa o Sionna."""
import atexit
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import yaml
from gerador_sionna import grade
from scipy.io import loadmat

PROJECT = Path(__file__).resolve().parents[1]


def shape(grid):
    return (1, 4, 100, grade.count(grid), 1001)


SHAPE = shape(grade.LEGACY)


def interpreter():
    exe = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if os.environ.get("SIONNA_PYTHON"):
        candidates = [Path(os.environ["SIONNA_PYTHON"]).expanduser()]
    else:
        candidates = [
            PROJECT / "gerador_sionna" / ".venv" / exe,
            PROJECT.parent / ".venvs" / "sionna_industrial" / exe,
        ]
    for path in candidates:
        if path.is_file():
            return path.absolute()
    raise FileNotFoundError(
        "Defina SIONNA_PYTHON com o caminho do Python do gerador. Consulte gerador_sionna/README.md."
    )


class _Worker:
    """Apenas um processo por interpretador local, reutilizado entre resets do ambiente."""

    def __init__(self):
        self.proc = None
        self.lock = Lock()

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        proc.stdout.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def run(self, **request):
        # Nova tentativa com os mesmos parâmetros e semente se o pipe fechar.
        for attempt in range(2):
            try:
                return self._transfer(**request)
            except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
                if attempt:
                    raise
                print(
                    f"Reiniciando gerador do canal {request.get('index')} após {exc!r}",
                    flush=True,
                )

    def _transfer(self, **request):
        with self.lock:
            python = interpreter()
            if (
                self.proc is None
                or self.proc.poll() is not None
                or self.proc.args[0] != str(python)
            ):
                self.close()
                # O Python do Ray pode ter dependências incompatíveis com o gerador.
                env = os.environ.copy()
                for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
                    env.pop(key, None)
                self.proc = subprocess.Popen(
                    [
                        str(python),
                        "-B",
                        "-u",
                        str(PROJECT / "gerador_sionna" / "worker.py"),
                    ],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            try:
                proc = self.proc
                proc.stdin.write(
                    (json.dumps(request, default=str) + "\n").encode("ascii")
                )
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise EOFError(
                        f"O gerador Sionna terminou sem resposta. Verifique {python} e requirements.txt."
                    )
                info = json.loads(line)
                if info["kind"] == "error":
                    raise RuntimeError("Sionna: " + info["message"])
                if info["kind"] == "file" and request["cache_root"]:
                    return None
                if (
                    info["kind"] != "memory"
                    or tuple(info["shape"]) != shape(request["grid"])
                    or info["dtype"] != "complex64"
                    or request["cache_root"]
                ):
                    raise ValueError("Resposta inesperada do gerador Sionna.")
                h = np.empty(
                    shape(request["grid"]), dtype=np.complex64, order="F"
                )
                dest = memoryview(h.ravel(order="F")).cast("B")
                offset = 0
                while offset < h.nbytes:
                    received = proc.stdout.readinto(
                        dest[offset : offset + 65536]
                    )
                    if not received:
                        raise EOFError(
                            f"Transmissão de H incompleta: {offset}/{h.nbytes} bytes"
                        )
                    offset += received
                return h, info["config"]
            except BaseException:
                self.close()
                raise


_worker = _Worker()
atexit.register(_worker.close)


def location(root, value):
    return (Path(root) / Path(value).expanduser()).resolve()


@dataclass(frozen=True)
class ChannelSource:
    model: str = "quadriga"
    generation_mode: str = "offline"
    scenario: str = "InF-DH"
    seed: int = 10
    cache: bool = False
    directory: Path | None = None
    positions_dir: Path | None = None
    grid: str = grade.LEGACY

    @classmethod
    def parse(cls, cfg, root):
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict) or set(cfg) - set(
            cls.__dataclass_fields__
        ):
            raise ValueError(
                "Seção channel inválida. Campos aceitos: "
                + ", ".join(cls.__dataclass_fields__)
            )
        cfg = cfg.copy()
        for key in ("directory", "positions_dir"):
            if cfg.get(key) is not None:
                if not isinstance(cfg[key], str) or not cfg[key].strip():
                    raise ValueError(
                        f"channel.{key} deve ser uma pasta ou null."
                    )
                cfg[key] = location(root, cfg[key])
        obj = cls(**cfg)
        grade.count(obj.grid)
        if obj.grid == grade.NR and obj.model != "sionna":
            raise ValueError("A grade nr273 requer canais Sionna.")
        if obj.model not in ("quadriga", "sionna"):
            raise ValueError("channel.model deve ser quadriga ou sionna.")
        if obj.generation_mode not in ("offline", "online") or (
            obj.model == "quadriga" and obj.online
        ):
            raise ValueError(
                "Use offline para quadriga e offline ou online para sionna."
            )
        if obj.scenario not in ("InF-SH", "InF-DH"):
            raise ValueError("channel.scenario deve ser InF-SH ou InF-DH.")
        if type(obj.seed) is not int or not 0 <= obj.seed < 2**32:
            raise ValueError(
                "channel.seed deve ser um inteiro de 0 a 4294967295."
            )
        if type(obj.cache) is not bool or (obj.cache and not obj.online):
            raise ValueError(
                "channel.cache deve ser true ou false. Apenas online admite true."
            )
        return obj

    @property
    def online(self):
        return self.generation_mode == "online"

    @property
    def directory_env(self):
        return (
            "SIONNA_CHANNEL_DIR"
            if self.model == "sionna"
            else "QUADRIGA_CHANNEL_DIR"
        )

    def folder(self):
        override = os.environ.get(self.directory_env)
        path = (
            Path(override).expanduser().resolve()
            if override
            else self.directory
        )
        if self.model == "quadriga":
            return path or PROJECT / "channels" / "quadriga_channels"
        path = path or PROJECT / "canais_sionna"
        if path.name in ("InF-DH", "InF-SH"):
            if path.name != self.scenario:
                raise ValueError(f"Perfil incompatível com a pasta {path}.")
            return path
        return path / self.scenario

    def validate(self, link, users, tti_us, steps):
        if self.model == "sionna" and (
            link is None
            or link.mode != "matched"
            or link.bandwidth_hz != 1e8
            or link.carrier_hz != 6e9
            or link.resources != grade.count(self.grid)
            or users != 100
            or tti_us != 250
            or not 1 <= steps <= 1000
        ):
            raise ValueError(
                "O gerador Sionna requer radio.mode matched, 100 MHz, 6 GHz, grade coerente (legacy100 ou nr273), 100 UEs e até 1000 TTIs de 250 µs. Veja industrial_sionna.yml."
            )

    def _verify_channel(self, index, file, cached, h, c, mat):
        expected = dict(
            channelModel="Sionna PHY",
            scenarioType=self.scenario,
            realization=index,
            seedMaster=self.seed,
            bandwidth=1e8,
            carrierFreq=6e9,
            ttiDuration=0.00025,
            widthRB=grade.WIDTH_HZ if self.grid == grade.NR else 1e6,
            numOfTTIs=1000,
        )
        if self.grid == grade.NR:
            expected.update(
                grade.nr_metadata(),
                schemaVersion=2,
                numOfRBs=grade.PRBS,
                numTotalOfRBs=grade.PRBS,
                powerAppliedToH=False,
                noiseAppliedToH=False,
            )
            if not np.array_equal(
                c.get("frequencyOffsetsHz"), grade.offsets(grade.NR)
            ):
                raise ValueError(
                    "Centros de PRB incorretos ou ausentes no traço nr273"
                )
        if cached:
            expected.update(
                sionnaVersion="2.2.1",
                tr38901Version="19.2",
                positionSource="posUEs" if self.positions_dir else "uniform",
            )
        for key, value in expected.items():
            if c.get(key) != value:
                raise ValueError(
                    f"{file or 'Sionna'}: {key}={c.get(key)!r}, esperado {value!r}. Confira a pasta, a semente e as posições."
                )
        if h.shape != shape(self.grid) or h.dtype != np.complex64:
            raise ValueError("H do Sionna tem dimensões ou tipo incorretos.")
        if self.positions_dir and file is not None:
            assert mat is not None
            orig = loadmat(
                self.positions_dir / file.name, variable_names=["posUEs"]
            )
            if not np.array_equal(mat["posUEs"], orig["posUEs"]):
                raise ValueError(
                    "As posições salvas divergem de channel.positions_dir."
                )

    def load(self, index):
        if not 1 <= index <= 2**31 - 1:
            raise ValueError("Índice de canal inválido.")
        cached = self.online and self.cache
        file = (
            None
            if self.online and not cached
            else self.folder() / f"sim_{index}.mat"
        )
        created = self.online and (not cached or not file.exists())
        mat = h = c = None
        if created:
            pair = _worker.run(
                scenario=self.scenario[4:],
                grid=self.grid,
                index=index,
                seed=self.seed,
                positions=self.positions_dir,
                cache_root=file.parent.parent if cached and file else None,
            )
            if not cached:
                h, c = pair
        if file is not None:
            if not file.is_file():
                raise FileNotFoundError(
                    f"Canal ausente em {file}. Confira channel.directory ou {self.directory_env}."
                )
            mat = loadmat(
                file, variable_names=["H", "configChannel", "posUEs"]
            )
            if "configChannel" not in mat:
                raise ValueError(f"Metadados ausentes em {file}")
            meta = mat["configChannel"][0, 0]
            c = {
                k: meta[k].item()
                for k in meta.dtype.names
                if meta[k].size == 1
            }
            if (
                self.grid == grade.NR
                and "frequencyOffsetsHz" in meta.dtype.names
            ):
                c["frequencyOffsetsHz"] = meta["frequencyOffsetsHz"].reshape(
                    -1
                )
            h = mat["H"]
        assert h is not None and c is not None
        if self.model == "sionna":
            self._verify_channel(index, file, cached, h, c, mat)
        origin = (
            "memory"
            if file is None
            else "cache_write"
            if created
            else "cache_hit"
            if cached
            else "file"
        )
        info = dict(
            model=self.model,
            generation_mode=self.generation_mode,
            index=index,
            origin=origin,
            file=str(file) if file else None,
        )
        if self.model == "sionna":
            info.update(
                scenario=self.scenario,
                seed=self.seed,
                seed_channel=c["seedChannel"],
                positions=c["positionSource"],
                sionna_version=c["sionnaVersion"],
            )
        if self.grid == grade.NR:
            info["grid"] = self.grid
        return h, c, json.dumps(info, sort_keys=True)


def prepare_config(root, name, override, indices):
    """Mesmo contrato de linha de comando para treinamento e avaliação."""
    path = Path(root) / "env_config" / (name + ".yml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    source = ChannelSource.parse(cfg.get("channel"), root)
    if override is not None:
        if source.online and not source.cache:
            raise ValueError(
                "O modo online sem cache dispensa a pasta de canais. Remova o argumento da pasta."
            )
        os.environ[source.directory_env] = str(override.resolve())
    if source.online:
        directory = source.folder() if source.cache else None
    else:
        directory = source.folder()
        for i in indices:
            (directory / f"sim_{i}.mat").resolve(strict=True)
    return path, directory
