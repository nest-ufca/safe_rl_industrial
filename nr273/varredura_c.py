"""Oracle-RR, cenário C. Ex.: python varredura_c.py execucoes/varredura_c01
Use --retomar com a mesma saída para reaproveitar os episódios completos.
A referência de 8 Mbps/UE é lida diretamente do piloto, sem modificá-lo.
"""
import argparse
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
from carga_ic import SERVICES, configuration, order_for, summarize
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

GOALS = tuple(range(6, 17, 2))
BASE = 8
COUNTS = [20, 30, 50]
ORDER = order_for(COUNTS)


def plan_for(ref):
    cfg, scenarios = configuration()
    pilot = read(ref / "plano.json")
    assert (
        pilot["config"] == cfg
        and scenarios["C"] == pilot["cenarios"]["C"] == COUNTS
    )
    assert pilot["passos"] == N and pilot["canais"] == list(CHANNELS)
    assert pilot["sementes"] == [20000 + n for n in CHANNELS]
    assert cfg["radio"]["tx_dbm"] == 30 and pilot["metodo"] == "Oracle-RR"
    req = cfg["slices"]["slice_req"]
    assert (
        req["embb"]["ue_throughput"] == BASE
        and req["embb"]["offered_mbps"] == 14
    )
    for s, count in zip(SERVICES, COUNTS):
        req[s]["number_ues"] = count
    stamps = {}
    for n in CHANNELS:
        name = f"sim_{n}"
        st = (Path(pilot["pasta"]) / (name + ".mat")).stat()
        assert [st.st_size, st.st_mtime_ns] == pilot["arquivos"][str(n)]
        st = (ref / "C" / (name + ".npz")).stat()
        stamps[str(n)] = [st.st_size, st.st_mtime_ns]
    return dict(
        config=cfg,
        cenario="C",
        metas_embb=list(GOALS),
        referencia=str(ref),
        meta_reutilizada=BASE,
        historicos=stamps,
        arquivos=pilot["arquivos"],
        canais=list(CHANNELS),
        pasta=pilot["pasta"],
        metodo=pilot["metodo"],
        passos=N,
        sementes=pilot["sementes"],
        physical_ue_id=ORDER.tolist(),
    )


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def audit(d, n, goal, original):
    assert (
        str(d["cenario"]) == "C" and str(d["policy"]) == "oracle_inter_qos_rr"
    )
    np.testing.assert_array_equal(d["physical_ue_id"], ORDER)
    np.testing.assert_array_equal(d["slice_ue_assoc"][0].sum(1), COUNTS)
    np.testing.assert_array_equal(
        d["capacity_floors_units"], np.array([20 * goal, 30 * 5]) * 250 * 40
    )
    np.testing.assert_array_equal(d["feasible_count"] == 0, d["outage_global"])
    if original is not None:
        for key in (
            "channel_source_json",
            "radio_json",
            "packet_bits",
            "deadline_us",
            "strict_deadline",
            "pkt_incoming",
            "slice_ue_assoc",
        ):
            np.testing.assert_array_equal(d[key], original[key])
    row = measure(d, n, 30, goal, 20000 + n, 273)
    return dict(
        cenario="C",
        n_embb=20,
        n_urllc=30,
        n_mmtc=50,
        oferta_nominal_mbps=432.5,
        **row,
    )


def report(out, results):
    rows = [results[k] for k in sorted(results)]
    summary = []
    for goal in GOALS:
        group = [r for r in rows if r["meta_embb"] == goal]
        if group:
            summary.extend(summarize(group))
    table(out / "por_canal.csv", rows)
    table(out / "resumo.csv", summary)
    return summary


def plot(out, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7), sharex=True)
    panels = [
        ("violacao_global_tti_pct", "TTIs com alguma violação (%)", "#115b72"),
        ("global_mbps", "Vazão efetiva global (Mbps)", "#007665"),
        ("embb_falhas_pct", "Pacotes eMBB fora do prazo (%)", "#944810"),
        ("urllc_falhas_pct", "Pacotes URLLC fora do prazo (%)", "#6d4182"),
    ]
    for ax, (key, title, color) in zip(axes.flat, panels):
        y = [r[key] for r in summary]
        if key == "violacao_global_tti_pct":
            ax.axhspan(0, 10, color="#e1f2e9")
            ax.axhline(10, color="#398063", lw=1, ls="--")
        ax.plot(GOALS, y, color=color, lw=2, marker="o")
        for x, v in zip(GOALS, y):
            ax.annotate(
                format(
                    v, ".4f" if key == "urllc_falhas_pct" else ".2f"
                ).replace(".", ","),
                (x, v),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        top = max(y)
        if key == "violacao_global_tti_pct":
            top = max(top, 10)
        ax.set_ylim(0, max(0.0001, 1.23 * top))
        ax.set_xticks(GOALS)
        ax.set_xlim(5.3, 16.7)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle(
        "Cenário C   |   Oracle-RR   ·   273 PRBs   ·   30 dBm   ·   10 canais por ponto",
        fontsize=15,
        weight="bold",
    )
    fig.supxlabel(
        "Capacidade eMBB requerida (Mbps/UE)   ·   Oferta fixa de 14 Mbps/UE",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2)
    save(
        out / "varredura_c.png",
        lambda f: fig.savefig(f, format="png", dpi=175),
        True,
    )
    plt.close(fig)


def run(out, ref, resume):
    if not __debug__:
        raise RuntimeError("Execute com as verificações habilitadas")
    plan = plan_for(ref)
    if resume:
        if read(out / "plano.json") != plan:
            raise ValueError(
                "Plano ou históricos alterados após a execução anterior"
            )
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "plano.json", plan)
    cfg = plan["config"]
    os.environ["SIONNA_CHANNEL_DIR"] = plan["pasta"]
    paths = {
        (g, n): out / f"meta_{g}" / f"sim_{n}.npz"
        for n in CHANNELS
        for g in GOALS
        if g != BASE
    }
    results = {}

    def status(state, **extra):
        write_json(
            out / "status.json",
            dict(
                estado=state,
                hora=now(),
                pid=os.getpid(),
                concluidos=sum(k[0] != BASE for k in results),
                total=len(paths),
                reutilizados=sum(k[0] == BASE for k in results),
                **extra,
            ),
        )

    try:
        status("validando")
        for n in CHANNELS:
            original = load(ref / "C" / f"sim_{n}.npz")
            results[BASE, n] = audit(original, n, BASE, None)
            for g in GOALS:
                if g != BASE and paths[g, n].is_file():
                    results[g, n] = audit(load(paths[g, n]), n, g, original)
        report(out, results)
        print(
            now(),
            "Referência e históricos conferidos",
            len(results),
            flush=True,
        )
        from oracle_inter.avaliar import episode

        from channels.quadriga import QuadrigaChannels

        ch = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
        ch.configure_radio(cfg["basestations"], cfg["radio"])
        ch.configure_source(cfg["channel"], 250, N)
        for n in CHANNELS:
            missing = [g for g in GOALS if (g, n) not in results]
            if not missing:
                continue
            original = load(ref / "C" / f"sim_{n}.npz")
            status("carregando", canal=n)
            ch.episode_channels = ch.read_mat_files(n - 1)[:, :, ORDER, :, :]
            ch.validate_sampling(250, N)
            assert ch.source_json == str(original["channel_source_json"])
            for goal in missing:
                status("avaliando", canal=n, meta_embb=goal)
                current = deepcopy(cfg)
                current["slices"]["slice_req"]["embb"]["ue_throughput"] = goal
                # Cada chamada reinicia filas, cursores e Oracle com o novo piso.
                d, _ = episode(
                    ch,
                    current,
                    n,
                    20000 + n,
                    N,
                    goal,
                    packet_trace=original["pkt_incoming"],
                )
                d.update(physical_ue_id=ORDER, cenario="C")
                row = audit(d, n, goal, original)
                save(
                    paths[goal, n],
                    lambda f, values=d: np.savez_compressed(f, **values),
                    True,
                )
                del d
                results[goal, n] = row
                report(out, results)
                print(
                    now(),
                    len(results) - len(CHANNELS),
                    "/",
                    len(paths),
                    "novos, canal",
                    n,
                    "meta",
                    goal,
                    flush=True,
                )
            ch.episode_channels = None
        summary = report(out, results)
        assert len(summary) == len(GOALS) and all(
            r["canais"] == len(CHANNELS) for r in summary
        )
        assert all(path.is_file() for path in paths.values())
        status("gerando gráfico")
        plot(out, summary)
        status("concluido")
        print(now(), "Concluído", flush=True)
    except BaseException as exc:
        status("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    parser.add_argument(
        "--referencia", type=Path, default=ROOT / "execucoes/cargas_nr01"
    )
    parser.add_argument("--retomar", action="store_true")
    args = parser.parse_args()
    run(
        args.saida.resolve(),
        args.referencia.resolve(strict=True),
        args.retomar,
    )
