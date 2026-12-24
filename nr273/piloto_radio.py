"""Lote pareado de validação. Uso: python -B piloto_radio.py PASTA_DO_PILOTO_ANTERIOR DESTINO_NOVO"""
import gc
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(PYTHONUTF8="1", RAY_USAGE_STATS_ENABLED="0")

HERE = Path(__file__).resolve().parent
DELAYS = (0, 1, 5, 10)
LOADS = ("baixa", "media", "alta")
BRIDGE = ("mrt20", "mrt35", "ruido100", "banda10")
SIMS = range(71, 76)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def configs():
    for name in LOADS + BRIDGE:
        new = name in LOADS
        cfg = yaml.safe_load(
            (
                HERE
                / "env_config"
                / ("industrial.yml" if new else "legado.yml")
            ).read_text(encoding="utf8")
        )
        cfg["simulation"].update(
            simu_name=f"radio_{name}", hist_root_path="simu_results_radio/"
        )
        if new:
            cfg["slices"]["slice_req"]["embb"]["offered_mbps"] = {
                "baixa": 2,
                "media": 4,
                "alta": 6,
            }[name]
        else:
            use_trace = name == "banda10"
            cfg["radio"] = dict(
                mode="matched" if use_trace else "abstract",
                precoder="mrt",
                tx_dbm=20 if name == "mrt20" else 35,
                density_dbm_hz=-174,
                noise_figure_db=9,
            )
            if name in ("mrt20", "mrt35"):
                cfg["radio"]["fixed_noise_w"] = 1e-13
            if use_trace:
                cfg["basestations"]["bandwidths"] = [10000000]
        yield name, cfg


def worker(ref, out, i):
    import avaliar_atrasos_local as av
    from metricas_tti import aggregate_packets

    ck = Path(read(ref / "checkpoint_escolhido.json")["chosen"]["checkpoint"])
    assert ck.name == "checkpoint_000272"
    av.torch.set_num_threads(1)
    av.torch.set_num_interop_threads(1)
    policies = av.Policy.from_checkpoint(str(ck))
    for p in policies.values():
        assert not p.get_initial_state() and p.config["normalize_actions"]
        assert all(
            a.is_identity()
            for a in p.agent_connectors[av.ObsPreprocessorConnector]
        )
    queues = [(BRIDGE[i], 0)] + [(load, DELAYS[i]) for load in LOADS]
    for name, d in queues:
        av.ROOT = out / name
        dest = out / name / f"delay_{d}"
        dest.mkdir()
        shutil.copyfile(
            av.ROOT / "env_config/industrial.yml", dest / "industrial.yml"
        )
        rows = []
        for n in SIMS:
            print(stamp(), name, d, n, flush=True)
            rec = av.evaluate(
                policies, n - 1, n - 56, d, 1000, dest, rotate_rr=True
            )
            with np.load(dest / f"sim_{n}.npz") as a:
                assert (
                    "radio_json" in a
                    and a["trace_bandwidth_hz"] == 1e7
                    and a["tti_us"] == 250
                )
                np.testing.assert_array_equal(
                    a["rbs_per_slice"].sum(1), np.full(1000, 100)
                )
                np.testing.assert_array_equal(
                    a["pkt_incoming"].sum(0),
                    a["pkt_effective_thr"].sum(0)
                    + a["dropped_pkts"].sum(0)
                    + a["pending_pkts"][-1],
                )
                assert not a["source_residual_bits"].any()
                if name in BRIDGE:
                    with np.load(
                        ref / f"cenario_a/delay_0/sim_{n}.npz"
                    ) as old:
                        np.testing.assert_array_equal(
                            a["pkt_incoming"], old["pkt_incoming"]
                        )
            rows.append(rec)
            metrics = [r["metrics"] for r in rows]
            agg = {
                k: float(np.mean(v))
                if (v := [m[k] for m in metrics if m[k] is not None])
                else None
                for k in metrics[0]
            }
            agg.update(aggregate_packets(metrics))
            tmp = dest / "resumo.tmp"
            tmp.write_text(
                json.dumps(
                    dict(
                        profile=name,
                        delay_tti=d,
                        rr_mode="rotating",
                        checkpoint=str(ck),
                        episodes=rows,
                        aggregate=agg,
                        updated=stamp(),
                    ),
                    allow_nan=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            tmp.replace(dest / "resumo.json")
            gc.collect()


def verified_status(out, updated, channels):
    expected = {(p, d) for p in LOADS for d in DELAYS} | {
        (p, 0) for p in BRIDGE
    }
    counts = 0
    for p, d in expected:
        folder = out / p / f"delay_{d}"
        r = read(folder / "resumo.json")
        assert (r["profile"], r["delay_tti"]) == (p, d)
        assert [
            (e["channel"], e["seed"], e["steps"]) for e in r["episodes"]
        ] == [(n, n - 56, 1000) for n in SIMS]
        assert {a.name for a in folder.glob("sim_*.npz")} == {
            f"sim_{n}.npz" for n in SIMS
        }
        counts += len(r["episodes"])
    assert counts == len(list(out.glob("*/delay_*/sim_*.npz")))
    return dict(
        updated=updated,
        profiles=len(expected),
        episodes=counts,
        channel_71_75=True,
        paired=True,
        channels=channels,
    )


def run(ref, out):
    assert read(ref / "divisao.json")["validation_channels"] == [71, 80]
    out.mkdir(parents=True, exist_ok=False)
    for name, cfg in configs():
        p = out / name / "env_config"
        p.mkdir(parents=True)
        (p / "industrial.yml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )
    jobs = []
    for i in range(4):
        with (out / f"exec_{i}.log").open("x", encoding="utf8") as log:
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(Path(__file__).resolve()),
                        str(ref),
                        str(out),
                        str(i),
                    ],
                    cwd=HERE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            )
    codes = [p.wait() for p in jobs]
    if any(codes):
        raise RuntimeError(f"Falha de execução {codes}")
    for n in SIMS:
        prev = None
        for name in LOADS:
            for d in DELAYS:
                with np.load(out / name / f"delay_{d}/sim_{n}.npz") as a:
                    x = a["pkt_incoming"]
                    if not d:
                        if prev is not None:
                            np.testing.assert_array_equal(
                                x[:, 30:], prev[:, 30:]
                            )
                            assert (x[:, :30] >= prev[:, :30]).all()
                        prev = x
                    else:
                        np.testing.assert_array_equal(x, prev)
    record = verified_status(out, stamp(), os.environ["QUADRIGA_CHANNEL_DIR"])
    (out / "status.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(record)


if __name__ == "__main__":
    ref = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    os.environ.setdefault(
        "QUADRIGA_CHANNEL_DIR", read(ref / "divisao.json")["channel_dir"]
    )
    if len(sys.argv) == 4:
        worker(ref, out, int(sys.argv[3]))
    else:
        run(ref, out)
