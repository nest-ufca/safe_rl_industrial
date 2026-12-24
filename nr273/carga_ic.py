"""Piloto NR273. Reaproveita os canais e as chegadas dos UEs mantidos."""
import argparse
import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from potencia_ic import (
    CHANNELS,
    ROOT,
    N,
    measure,
    now,
    read,
    save,
    table,
    write_json,
)

SERVICES = ("embb", "urllc", "mmtc")
ORIGINAL = [30, 40, 30]
BASE = "Original"


def configuration():
    cfg = yaml.safe_load(
        (ROOT / "env_config/industrial_nr273.yml").read_text(encoding="utf8")
    )
    exp = yaml.safe_load(
        (ROOT / "env_config/cargas_nr273.yml").read_text(encoding="utf8")
    )
    cfg["radio"]["tx_dbm"] = exp["tx_dbm"]
    req = cfg["slices"]["slice_req"]
    req["embb"]["ue_throughput"] = exp["meta_embb"]
    assert [req[s]["number_ues"] for s in SERVICES] == ORIGINAL
    assert [req[s]["offered_mbps"] for s in SERVICES] == [14, 5, 0.1]
    assert [req[s]["arrival_model"] for s in SERVICES] == [
        "poisson_packets"
    ] * 3
    assert (
        cfg["simulation"]["tti_us"] == 250
        and cfg["simulation"]["max_number_steps"] == N
    )
    assert cfg["basestations"]["num_available_rbs"] == [273]
    assert (
        cfg["channel"]["grid"] == "nr273"
        and cfg["channel"]["generation_mode"] == "offline"
    )
    for name, counts in exp["cenarios"].items():
        if not name.isalnum() or name == BASE:
            raise ValueError("Identificador de cenário inválido")
        order_for(counts)
    return cfg, exp["cenarios"]


def order_for(counts):
    """Índices físicos originais, em ordem de serviço. O RR usa índices locais."""
    e, u, m = counts
    if (
        any(type(x) is not int or x < 1 for x in counts)
        or e > 30
        or u > 40
        or e + u + m != 100
    ):
        raise ValueError(
            "Apenas migrações de eMBB/URLLC para mMTC com 100 UEs"
        )
    # Mantém primeiro os 30 mMTC originais e acrescenta os migrados.
    return np.r_[0:e, 30 : 30 + u, 70:100, e:30, 30 + u : 70]


def traces(cfg, seed, index, steps):
    """A mesma realização de pacotes para cada par (UE físico, serviço)."""
    from traffics.industrial import IndustrialTraffic

    req = cfg["slices"]["slice_req"]
    generator = IndustrialTraffic(100, np.random.default_rng(seed), tti_us=250)
    members = np.repeat(np.eye(3, dtype=np.int8), ORIGINAL, axis=1)
    sizes = np.repeat([req[s]["packet_bytes"] * 8 for s in SERVICES], ORIGINAL)
    original = np.empty((steps, 100), dtype=np.int64)
    for t in range(steps):
        bps = generator.step(members, req, t, index - 1)
        original[t] = np.rint(bps * 250 / 1e6 / sizes).astype(np.int64)
    # Uma realização independente para os novos dispositivos mMTC, por ID.
    rng = np.random.default_rng([seed, 273, 1])
    m = req["mmtc"]
    active = rng.random((steps, 70)) < m["active_probability"]
    extra = active * rng.poisson(
        m["offered_mbps"] * 250 / (8 * m["packet_bytes"]), active.shape
    )
    return original, extra


def inputs_for(cfg, counts, original, extra):
    order = order_for(counts)
    scenario = deepcopy(cfg)
    for s, n in zip(SERVICES, counts):
        scenario["slices"]["slice_req"][s]["number_ues"] = n
    arrivals = original[:, order].copy()
    first = counts[0] + counts[1] + ORIGINAL[2]
    arrivals[:, first:] = extra[:, order[first:]]
    return scenario, order, arrivals


def summarize(rows):
    from metricas_tti import aggregate_packets

    result = []
    for label in dict.fromkeys(r["cenario"] for r in rows):
        group = [r for r in rows if r["cenario"] == label]
        assert len(set(r["canal"] for r in group)) == len(group)
        entry = {
            k: group[0][k]
            for k in (
                "cenario",
                "n_embb",
                "n_urllc",
                "n_mmtc",
                "recursos",
                "tx_dbm",
                "meta_embb",
                "oferta_nominal_mbps",
            )
        }
        t = sum(r["ttis"] for r in group)
        bad = sum(r["ttis_com_violacao"] for r in group)
        entry.update(
            canais=len(group),
            ttis=t,
            ttis_com_violacao=bad,
            violacao_global_tti_pct=100 * bad / t,
            canais_ate_10pct=sum(
                r["violacao_global_tti_pct"] <= 10 for r in group
            ),
        )
        entry.update(aggregate_packets(group))
        for k in group[0]:
            if k not in entry and k not in ("canal", "semente"):
                values = [r[k] for r in group if r[k] is not None]
                entry[k] = math.fsum(values) / len(values) if values else None
        entry["falhas_global_pacotes_pct"] = (
            100
            * sum(entry[s + "_falhas"] for s in SERVICES)
            / sum(entry[s + "_elegiveis"] for s in SERVICES)
        )
        result.append(entry)
    return result


def plot(out, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    labels = [
        r["cenario"] + "\n" + "/".join(str(r["n_" + s]) for s in SERVICES)
        for r in summary
    ]
    for ax, (field, title) in zip(
        axes.flat,
        [
            ("violacao_global_tti_pct", "TTIs com alguma violação (%)"),
            ("embb_falhas_pct", "Pacotes eMBB fora do prazo (%)"),
            ("urllc_falhas_pct", "Pacotes URLLC fora do prazo (%)"),
            ("global_mbps", "Vazão efetiva global (Mbps)"),
        ],
    ):
        vals = [r[field] for r in summary]
        bars = ax.bar(
            labels,
            vals,
            color=[
                "#67768a" if r["cenario"] == BASE else "#007368"
                for r in summary
            ],
            width=0.65,
        )
        if field == "violacao_global_tti_pct":
            ax.axhline(10, color="#ad4b13", linestyle="--", lw=1)
        ax.bar_label(
            bars,
            labels=[
                format(v, ".4f" if "urllc" in field else ".2f").replace(
                    ".", ","
                )
                for v in vals
            ],
            padding=3,
        )
        ax.set_ylim(
            0,
            max(
                max(vals) * 1.2,
                12 if field == "violacao_global_tti_pct" else 0.0001,
            ),
        )
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"Oracle-RR   |   273 PRBs   ·   {summary[0]['tx_dbm']} dBm   ·   eMBB de {summary[0]['meta_embb']} Mbps/UE",
        fontsize=16,
        weight="bold",
    )
    fig.supxlabel(
        "Usuários eMBB / URLLC / mMTC por cenário   ·   10 canais por ponto",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2)
    save(
        out / "cargas.png",
        lambda f: fig.savefig(f, format="png", dpi=170),
        True,
    )
    plt.close(fig)


def run(out, channels, reference, resume):
    from oracle_inter.avaliar import episode

    from channels.quadriga import QuadrigaChannels

    if not __debug__:
        raise RuntimeError("Execute com verificações habilitadas")
    cfg, scenarios = configuration()
    power = cfg["radio"]["tx_dbm"]
    req = cfg["slices"]["slice_req"]
    goal = req["embb"]["ue_throughput"]
    os.environ["SIONNA_CHANNEL_DIR"] = str(channels)
    stamps = {}
    for n in CHANNELS:
        st = (channels / f"sim_{n}.mat").stat()
        stamps[str(n)] = [st.st_size, st.st_mtime_ns]
    plan = dict(
        config=cfg,
        cenarios=scenarios,
        canais=list(CHANNELS),
        pasta=str(channels),
        arquivos=stamps,
        sementes=[20000 + n for n in CHANNELS],
        passos=N,
        metodo="Oracle-RR",
        referencia=str(reference) if reference else None,
        emparelhamento="UE físico e serviço. Novos mMTC por SeedSequence([semente,273,1])",
    )
    if reference:
        prev = read(reference / "plano.json")
        assert (
            prev["config"]["channel"] == cfg["channel"]
            and prev["arquivos"] == stamps
        )
        assert prev["config"]["basestations"] == cfg["basestations"]
        assert prev["sementes"] == plan["sementes"] and prev["passos"] == N
        assert power in prev["potencias_dbm"] and goal in prev["metas_embb"]
        prior = deepcopy(prev["config"])
        prior["slices"]["slice_req"]["embb"]["ue_throughput"] = goal
        prior["radio"]["tx_dbm"] = power
        assert prior == cfg
    if resume:
        if read(out / "plano.json") != plan:
            raise ValueError(
                "Canais ou plano mudaram desde a execução anterior"
            )
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "plano.json", plan)
    paths = {
        (s, n): out / s / f"sim_{n}.npz" for n in CHANNELS for s in scenarios
    }
    done = {k for k, path in paths.items() if path.is_file()}
    rows = []

    def status(state, **kwargs):
        write_json(
            out / "status.json",
            dict(
                estado=state,
                hora=now(),
                pid=os.getpid(),
                concluidos=len(done),
                total=len(paths),
                **kwargs,
            ),
        )

    try:
        status("preparando")
        print(
            now(),
            len(paths),
            "episódios planejados. Salvos",
            len(done),
            flush=True,
        )
        ch = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
        ch.configure_radio(cfg["basestations"], cfg["radio"])
        ch.configure_source(cfg["channel"], 250, N)
        for n in CHANNELS:
            seed = 20000 + n
            original, extra = traces(cfg, seed, n, N)
            raw = None
            if any((s, n) not in done for s in scenarios):
                raw = ch.read_mat_files(n - 1)
                ch.episode_channels = raw
                ch.validate_sampling(250, N)
                ch.episode_channels = None
            cases = {BASE: ORIGINAL, **scenarios} if reference else scenarios
            for label, counts in cases.items():
                config, order, arrivals = inputs_for(
                    cfg, counts, original, extra
                )
                if label == BASE:
                    path = (
                        reference
                        / f"meta_{goal}"
                        / f"{power}dBm"
                        / f"sim_{n}.npz"
                    )
                else:
                    path = paths[label, n]
                    if (label, n) not in done:
                        status("avaliando", canal=n, cenario=label)
                        # Reordena somente a dimensão de UE. Cada amostra segue seu UE.
                        ch.episode_channels = raw[:, :, order, :, :]
                        data, _ = episode(
                            ch, config, n, seed, N, goal, packet_trace=arrivals
                        )
                        ch.episode_channels = None
                        data.update(physical_ue_id=order, cenario=label)
                        save(
                            path,
                            lambda f: np.savez_compressed(f, **data),
                            True,
                        )
                        del data
                with np.load(path, allow_pickle=False) as archive:
                    d = dict(archive)
                if label != BASE:
                    np.testing.assert_array_equal(d["physical_ue_id"], order)
                    assert str(d["cenario"]) == label
                if raw is not None:
                    assert str(d["channel_source_json"]) == ch.source_json
                np.testing.assert_array_equal(d["pkt_incoming"], arrivals)
                np.testing.assert_array_equal(
                    d["slice_ue_assoc"][0].sum(1), counts
                )
                np.testing.assert_array_equal(
                    d["feasible_count"] == 0, d["outage_global"]
                )
                e, u, m = counts
                row = dict(
                    cenario=label,
                    n_embb=e,
                    n_urllc=u,
                    n_mmtc=m,
                    oferta_nominal_mbps=round(
                        e * 14
                        + u * 5
                        + m * 0.1 * req["mmtc"]["active_probability"],
                        6,
                    ),
                    **measure(d, n, power, goal, seed, 273),
                )
                rows.append(row)
                del d
                if label != BASE:
                    done.add((label, n))
                    table(out / "por_canal.csv", rows)
                    table(out / "resumo.csv", summarize(rows))
                    status("avaliando", ultimo_canal=n, ultimo_cenario=label)
                    print(
                        now(),
                        len(done),
                        "/",
                        len(paths),
                        label,
                        "canal",
                        n,
                        flush=True,
                    )
            del raw
        result = summarize(rows)
        assert len(done) == len(paths) and all(
            r["canais"] == len(CHANNELS) for r in result
        )
        plot(out, result)
        status("concluido")
    except BaseException as exc:
        status("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--canais", type=Path, required=True)
    parser.add_argument(
        "--referencia",
        type=Path,
        help="Resultados NR273 com 30/40/30 já calculados",
    )
    parser.add_argument("--retomar", action="store_true")
    args = parser.parse_args()
    run(
        args.saida.resolve(),
        args.canais.resolve(strict=True),
        args.referencia.resolve(strict=True) if args.referencia else None,
        args.retomar,
    )
