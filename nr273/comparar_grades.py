"""Comparação dos pontos completos das calibrações 100 e 273 com pares de canais."""
import csv
import json
from pathlib import Path

from potencia_ic import CHANNELS, GOALS, POWER, save, table


def load(folder):
    with (folder / "por_canal.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {
        (int(r["meta_embb"]), int(r["tx_dbm"]), int(r["canal"])): r
        for r in rows
    }
    if len(result) != len(rows):
        raise ValueError("Pontos duplicados na calibração")
    return result


def compare(legacy, nr):
    import matplotlib

    matplotlib.use("Agg")
    from statistics import mean

    import matplotlib.pyplot as plt

    a, b = load(legacy), load(nr)
    summary = []
    for g in GOALS:
        for p in POWER:
            keys = [(g, p, n) for n in CHANNELS]
            if any(k not in a or k not in b for k in keys):
                continue
            for k in keys:
                if any(
                    a[k][f] != b[k][f]
                    for f in (
                        "semente",
                        "ttis",
                        "embb_elegiveis",
                        "urllc_elegiveis",
                        "mmtc_elegiveis",
                    )
                ):
                    raise ValueError(f"Amostras diferentes em {k}")
            item = dict(meta_embb=g, tx_dbm=p, canais=len(keys))
            for name, source in (("100", a), ("273", b)):

                def total(f):
                    return sum(int(source[k][f]) for k in keys)

                item["violacao_" + name + "_pct"] = (
                    100 * total("ttis_com_violacao") / total("ttis")
                )
                for s in ["embb", "urllc", "mmtc"]:
                    denom = total(s + "_elegiveis")
                    item[s + "_falhas_" + name + "_pct"] = (
                        100 * total(s + "_falhas") / denom if denom else None
                    )
                item["vazao_" + name + "_mbps"] = mean(
                    float(source[k]["global_mbps"]) for k in keys
                )
            item["delta_violacao_pp"] = (
                item["violacao_273_pct"] - item["violacao_100_pct"]
            )
            item["canais_com_reducao"] = sum(
                int(b[k]["ttis_com_violacao"]) < int(a[k]["ttis_com_violacao"])
                for k in keys
            )
            summary.append(item)
    if not summary:
        return
    table(nr / "comparacao_grades.csv", summary)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, POWER):
        rows = [r for r in summary if r["tx_dbm"] == p]
        ax.axhspan(0, 10, facecolor="#d5ece3")
        ax.set_title(f"{p} dBm", loc="left", weight="bold")
        for n, label, c, marker in (
            ("100", "100 sub-bandas · bits por eficiência", "#9c480e", "o"),
            ("273", "273 PRBs · 7 símbolos e TBS", "#045c75", "s"),
        ):
            x = [r["meta_embb"] for r in rows]
            y = [r[f"violacao_{n}_pct"] for r in rows]
            ax.plot(x, y, marker=marker, label=label, color=c, lw=2)
            if len(x) == 1:
                ax.annotate(
                    f"{y[0]:.2f}%".replace(".", ","),
                    (x[0], y[0]),
                    xytext=(10 if n == "273" else -10, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if n == "273" else "right",
                    color=c,
                )
        ax.set_ylim(0, 103)
        ax.set_xlim(5.5, 16.5)
        ax.set_xticks(sorted({r["meta_embb"] for r in summary}))
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Oracle-RR  |  TTIs com pelo menos uma violação",
        fontsize=16,
        weight="bold",
        y=0.98,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.939),
        ncol=2,
        frameon=False,
    )
    fig.supylabel("TTIs (%)")
    fig.supxlabel(
        "Requisito eMBB (Mbps/UE)   ·   10 canais pareados por ponto   ·   Faixa de 0 a 10% em verde",
        fontsize=11,
        y=0.025,
    )
    fig.subplots_adjust(
        left=0.09, right=0.97, top=0.84, bottom=0.12, hspace=0.24
    )
    save(
        nr / "comparacao_grades.png",
        lambda f: fig.savefig(f, format="png", dpi=160),
        True,
    )
    plt.close(fig)


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1])
    plan = json.loads((dest / "plano.json").read_text(encoding="utf8"))
    compare(Path(plan["origem_100"]), dest)
