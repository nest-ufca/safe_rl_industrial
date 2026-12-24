"""Figuras de referência do IC, geradas a partir dos dados agregados."""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

plt.switch_backend("Agg")


def plot(out, rows, *, xlabel="Requisito de capacidade eMBB (Mbps/UE)"):
    extra = any(r["metodo"] == "Oracle-Escolha" for r in rows)
    methods = (
        ("MARLSafe", "Oracle-RR", "Oracle-Escolha")
        if extra
        else ("MARLSafe", "Oracle-RR")
    )
    styles = (("#006a75", "o"), ("#b14c20", "s"), ("#6846a7", "^"))
    names = ("eMBB", "URLLC", "mMTC")
    spec = [
        (
            "01_violacoes",
            "TTIs com pelo menos uma violação",
            ["Global", *names],
            ["violacao_global_tti_pct"]
            + [n.lower() + "_violacao_tti_pct" for n in names],
            ["TTIs (%)"] * 4,
        ),
        (
            "02_vazao",
            "Vazão efetiva",
            ["Global", *names],
            ["global_mbps"] + [n.lower() + "_mbps_ue" for n in names],
            ["Mbps"] + ["Mbps/UE"] * 3,
        ),
        (
            "03_atraso",
            "Atraso médio de buffer",
            names,
            [n.lower() + "_atraso_buffer_ms" for n in names],
            ["ms"] * 3,
        ),
        (
            "04_prazos",
            "Pacotes fora do prazo",
            ["Global", *names],
            ["falhas_global_pacotes_pct"]
            + [n.lower() + "_falhas_pct" for n in names],
            ["Pacotes (%)"] * 4,
        ),
        (
            "05_outage",
            "Outage dos Oracles"
            if extra
            else "Outage do Oracle com RR rotativo",
            ["Global", "URLLC"],
            ["outage_global_pct", "outage_urllc_pct"],
            ["TTIs (%)"] * 2,
        ),
    ]
    for filename, title, titles, keys, units in spec:
        cols = 2 if len(keys) == 4 else len(keys)
        lines = len(keys) // cols
        fig, axes = plt.subplots(
            lines, cols, figsize=(12, 3.4 * lines + 1.25), squeeze=False
        )
        fig.subplots_adjust(
            top=1 - 0.91 / (3.4 * lines + 1.25),
            bottom=0.72 / (3.4 * lines + 1.25),
            left=0.085,
            right=0.98,
            hspace=0.37,
            wspace=0.32,
        )
        for ax, subtitle, key, unit in zip(axes.flat, titles, keys, units):
            for name, (color, mk) in zip(methods, styles):
                series = sorted(
                    [
                        r
                        for r in rows
                        if r["metodo"] == name and r.get(key) not in (None, "")
                    ],
                    key=lambda r: float(r["meta_embb"]),
                )
                if not series:
                    continue
                ax.plot(
                    [float(r["meta_embb"]) for r in series],
                    [float(r[key]) for r in series],
                    label=name,
                    color=color,
                    marker=mk,
                    markersize=5,
                    linewidth=2,
                    linestyle={
                        "MARLSafe": "-",
                        "Oracle-RR": "--",
                        "Oracle-Escolha": "-.",
                    }[name],
                )
            ax.set_title(subtitle, loc="left", weight="bold", fontsize=12)
            ax.set_ylabel(unit)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#dfe6e9")
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
            if not ax.lines:
                ax.text(
                    0.5,
                    0.5,
                    "Sem pacotes elegíveis",
                    ha="center",
                    transform=ax.transAxes,
                )
        fig.text(
            0.042,
            1 - 0.38 / (3.4 * lines + 1.25),
            title,
            weight="bold",
            fontsize=16,
            color="#183b50",
        )
        fig.text(
            0.5,
            0.18 / (3.4 * lines + 1.25),
            xlabel,
            ha="center",
        )
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.992),
            frameon=False,
            ncol=len(methods),
        )
        fig.savefig(out / (filename + ".png"), dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with (path / "resumo.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
        if {r["metodo"] for r in rows} == {"MARLSafe", "Oracle-Escolha"}:
            plot(
                path,
                rows,
                xlabel=f"Oferta e meta eMBB (Mbps/UE)   ·   {rows[0]['canais']} canais",
            )
        else:
            plot(path, rows)
