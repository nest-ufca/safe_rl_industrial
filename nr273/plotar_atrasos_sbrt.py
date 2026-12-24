"""Gera métricas e gráficos para comparar atrasos inter-slice.

Execute na raiz do projeto. Organize os históricos em pastas `delay_N`
dentro de `--hist-dir`. Use o YAML da execução em `--config`.
Use o mesmo checkpoint, canais e sementes em todas as condições.
Em cada TTI do cenário industrial, verificamos a capacidade de vazão e
o atraso médio de buffer de eMBB e URLLC, além do atraso de mMTC.
O script usa as unidades do simulador e apresenta o atraso em ms.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from metricas_tti import aggregate_packets, packet_metrics

from channels.radio import Link

plt.switch_backend("Agg")

DELAYS = (0, 1, 5)
DELAY_COLORS = {0: "#31678d", 1: "#c06836", 5: "#3a826e", 10: "#795892"}
SLICES = ("embb", "urllc", "mmtc")
SLICE_LABELS = ("eMBB", "URLLC", "mMTC")
CHECKS = (
    "embb_capacidade",
    "embb_atraso",
    "urllc_capacidade",
    "urllc_atraso",
    "mmtc_atraso",
)
EPISODE_FILE = re.compile(r"(ep|sim)_(\d+)\.npz")


def find_episodes(root, interval, delays=DELAYS):
    runs = {}
    for delay in sorted(delays):
        folder = root / f"delay_{delay}"
        episodes = {}
        for path in folder.glob("*.npz"):
            match = EPISODE_FILE.fullmatch(path.name)
            if match is None:
                continue
            episode = int(match[2])
            if interval is None or interval[0] <= episode <= interval[1]:
                episodes[path.name] = path
        if not episodes:
            raise ValueError(f"Sem históricos selecionados em {folder}.")
        if len({name.split("_")[0] for name in episodes}) != 1:
            raise ValueError(
                f"Use um padrão de nome por rodada em {folder}, ep_N ou sim_N."
            )
        if interval is not None:
            found = {int(EPISODE_FILE.fullmatch(name)[2]) for name in episodes}
            missing = sorted(set(range(interval[0], interval[1] + 1)) - found)
            if missing:
                raise ValueError(f"Episódios ausentes em {folder}: {missing}.")
        if delay and episodes.keys() != runs[0].keys():
            missing = sorted(runs[0].keys() - episodes.keys())
            extra = sorted(episodes.keys() - runs[0].keys())
            raise ValueError(
                f"Episódios diferentes em {folder}. Ausentes: {missing}. Extras: {extra}. "
                "Use --episodes INICIO FIM para selecionar o mesmo intervalo."
            )
        runs[delay] = episodes
    return runs


def validate_traffic(archive, config):
    req = config["slices"]["slice_req"]
    if "targets_mbps" in archive and not np.array_equal(
        archive["targets_mbps"],
        [req[s]["ue_throughput"] for s in ("embb", "urllc", "mmtc")],
    ):
        raise ValueError("Metas divergentes do YAML")
    if "radio_json" in archive:
        if (
            "radio" not in config
            or str(archive["radio_json"])
            != Link.from_yaml(config["basestations"], config["radio"]).stamp()
        ):
            raise ValueError(
                "Modelo de rádio ou parâmetros divergentes do YAML"
            )
    elif (
        "radio" in config
        and str(archive.get("channel_class", "")) != "SimpleChannel"
    ):
        raise ValueError(
            "Histórico sem identificação de rádio para o YAML selecionado"
        )
    means = archive.get("poisson_means_mbps")
    for idx, name in enumerate(("embb", "urllc", "mmtc")):
        model = str(archive.get(f"{name}_arrival_model", "poisson_mbps"))
        expected = req[name].get("arrival_model", "poisson_mbps")
        if name == "urllc" and model == "trace_bps":
            continue
        if model != expected:
            raise ValueError(
                f"Tráfego {name} no histórico ({model}) difere do YAML ({expected})"
            )
        if (
            model.startswith("poisson_")
            and means is not None
            and (
                means[idx]
                != req[name].get("offered_mbps", req[name]["ue_throughput"])
            )
        ):
            raise ValueError(f"Oferta de tráfego {name} divergente do YAML")
        if model == "periodic" and (
            float(archive["urllc_period_us"]) != req[name]["period_us"]
            or not np.array_equal(
                archive["urllc_phase_counts"],
                req[name].get("phase_counts", []),
            )
        ):
            raise ValueError(
                "Período ou distribuição das fases URLLC diverge do YAML"
            )
    if "mmtc_active_probability" in archive.files and (
        float(archive["mmtc_active_probability"])
        != req["mmtc"]["active_probability"]
    ):
        raise ValueError("Probabilidade de ativação mMTC divergente do YAML")


def calculate_episode(path, config):
    names = (
        "slice_ue_assoc",
        "pkt_throughputs",
        "pkt_effective_thr",
        "buffer_latencies",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = set(names) - set(archive.files)
        if missing:
            raise ValueError(
                f"{path} não contém {', '.join(sorted(missing))}."
            )
        members, capacity, effective, buffer_age = (
            archive[name] for name in names
        )
        arrivals = (
            archive["pkt_incoming"]
            if "pkt_incoming" in archive.files
            else None
        )
        if "clock_version" not in archive.files:
            raise ValueError(
                "Histórico legado. Use o script do projeto original."
            )
        validate_traffic(archive, config)
        req = config["slices"]["slice_req"]
        step_us = int(archive["tti_us"])
        if step_us != config["simulation"]["tti_us"]:
            raise ValueError("Duração do passo divergente do YAML")
        packet_bits = archive["packet_bits"]
        capacity_bits = archive["capacity_bits"]
        per_packet = packet_metrics(archive)

    if (
        members.ndim != 3
        or members.shape[1] != len(SLICES)
        or members.shape[0] == 0
    ):
        raise ValueError(
            f"{path} precisa ter a associação TTI × 3 slices × UE."
        )
    ttis, _, n_ues = members.shape
    for values in (capacity, effective, buffer_age):
        if values.shape != (ttis, n_ues) or not np.all(
            np.isfinite(values) & (values >= 0)
        ):
            raise ValueError(f"Vazão ou atraso inválido em {path}.")
    if not np.all((members == 0) | (members == 1)) or np.any(
        members.sum(axis=1) > 1
    ):
        raise ValueError(f"Associação de UEs inválida em {path}.")
    users = members.sum(axis=2)
    if np.any(users == 0):
        raise ValueError(
            f"Cada TTI de {path} precisa ter usuários nos três slices."
        )
    packet_bits = np.broadcast_to(
        np.asarray(packet_bits, dtype=float), (n_ues,)
    )
    if not np.all(np.isfinite(packet_bits) & (packet_bits > 0)):
        raise ValueError(f"Tamanho de pacote inválido em {path}.")
    if arrivals is not None and arrivals.shape != (ttis, n_ues):
        raise ValueError(
            f"Tráfego de entrada com dimensão inválida em {path}."
        )

    def slice_total(values):
        return (values[:, None, :] * members).sum(axis=2)

    capacity_by_slice = slice_total(capacity_bits) / (step_us * users)
    effective_by_slice = slice_total(effective * packet_bits) / (
        step_us * users
    )
    delay_by_slice = slice_total(buffer_age) / users

    req = config["slices"]["slice_req"]
    checks = np.column_stack(
        [
            capacity_by_slice[:, 0] < req["embb"]["ue_throughput"],
            delay_by_slice[:, 0] > req["embb"]["latency"],
            capacity_by_slice[:, 1] < req["urllc"]["ue_throughput"],
            delay_by_slice[:, 1] > req["urllc"]["latency"],
            delay_by_slice[:, 2] > req["mmtc"]["latency"],
        ]
    )
    metrics = {
        "violacao_global_pct": 100 * float(checks.mean()),
        "violacao_embb_pct": 100 * float(checks[:, :2].mean()),
        "violacao_urllc_pct": 100 * float(checks[:, 2:4].mean()),
        "violacao_mmtc_pct": 100 * float(checks[:, 4].mean()),
        "vazao_global_mbps": float(
            (effective * packet_bits).sum(axis=1).mean() / step_us
        ),
    }
    for name, check in zip(CHECKS, checks.T):
        metrics[f"violacao_{name}_pct"] = 100 * float(check.mean())
    for i, name in enumerate(SLICES):
        metrics[f"vazao_{name}_mbps_por_ue"] = float(
            effective_by_slice[:, i].mean()
        )
        metrics[f"latencia_{name}_ms"] = float(delay_by_slice[:, i].mean())
    metrics.update(per_packet)
    return metrics, members, arrivals, packet_bits


def collect_metrics(runs, config):
    by_delay = {delay: [] for delay in runs}
    for episode in sorted(
        runs[0], key=lambda name: int(EPISODE_FILE.fullmatch(name)[2])
    ):
        for delay, paths in runs.items():
            metrics, members, arrivals, bits = calculate_episode(
                paths[episode], config
            )
            if delay == 0:
                reference_members, reference_arrivals, reference_bits = (
                    members,
                    arrivals,
                    bits,
                )

            same_members = np.array_equal(members, reference_members)
            same_bits = np.array_equal(bits, reference_bits)
            traffic = "indisponível"
            if arrivals is not None and reference_arrivals is not None:
                traffic = (
                    "igual"
                    if np.array_equal(arrivals, reference_arrivals)
                    else "diferente"
                )
            if delay and (
                traffic != "igual" or not same_members or not same_bits
            ):
                print(
                    f"Aviso em delay_{delay}/{episode} comparado a delay_0. "
                    f"Tráfego {traffic}, associação igual {same_members}, "
                    f"tamanho de pacote igual {same_bits}.",
                    file=sys.stderr,
                )
            by_delay[delay].append(
                {
                    "atraso_tti": delay,
                    "episodio": episode,
                    "ttis": len(members),
                    "trafego_vs_0_tti": traffic,
                    "associacao_igual_0_tti": same_members,
                    "tamanho_pacote_igual_0_tti": same_bits,
                    **metrics,
                }
            )

    summary = []
    for delay, rows in by_delay.items():
        weights = [row["ttis"] for row in rows]
        packet_columns = aggregate_packets(rows)
        summary.append(
            {
                "atraso_tti": delay,
                "episodios": len(rows),
                "ttis": sum(weights),
                "checagens": 5 * sum(weights),
                "episodios_trafego_diferente_0_tti": sum(
                    row["trafego_vs_0_tti"] == "diferente" for row in rows
                ),
                "episodios_trafego_indisponivel": sum(
                    row["trafego_vs_0_tti"] == "indisponível" for row in rows
                ),
                **{
                    name: float(
                        np.average(
                            [row[name] for row in rows], weights=weights
                        )
                    )
                    for name in metrics
                    if name not in packet_columns
                },
                **packet_columns,
            }
        )
    return summary, [row for rows in by_delay.values() for row in rows]


def grouped_bars(ax, summary, categories, keys, precision):
    x = np.arange(len(categories))
    spacing = min(0.29, 0.87 / len(summary))
    for i, row in enumerate(summary):
        delay = row["atraso_tti"]
        label = f"{delay} {'TTI' if delay <= 1 else 'TTIs'}"
        values = [row[key] for key in keys]
        offset = (i - (len(summary) - 1) / 2) * spacing
        bars = ax.bar(
            x + offset,
            values,
            spacing * 0.8,
            label=label,
            color=DELAY_COLORS[delay],
        )
        labels = [
            f"{value:.{precision}f}".rstrip("0").rstrip(".").replace(".", ",")
            for value in values
        ]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    ax.set_xticks(x, categories)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.18)


def save_plot(fig, axes, output):
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(labels), frameon=False
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_metrics(summary, output):
    width = 13 * max(1, len(summary) / len(DELAYS))
    fig, (by_service, by_requirement) = plt.subplots(
        1,
        2,
        figsize=(width, 4.8),
        sharey=True,
        gridspec_kw={"width_ratios": [4, 5]},
    )
    grouped_bars(
        by_service,
        summary,
        ("Global", *SLICE_LABELS),
        [f"violacao_{name}_pct" for name in ("global", *SLICES)],
        2,
    )
    grouped_bars(
        by_requirement,
        summary,
        (
            "eMBB\nCapacidade",
            "eMBB\nAtraso",
            "URLLC\nCapacidade",
            "URLLC\nAtraso",
            "mMTC\nAtraso",
        ),
        [f"violacao_{name}_pct" for name in CHECKS],
        2,
    )
    by_service.set(
        title="Violações globais e por slice",
        ylabel="Verificações com violação (%)",
    )
    by_requirement.set_title("Violações por requisito")
    by_service.set(ylim=(0, 110), yticks=np.arange(0, 101, 20))
    save_plot(fig, by_service, output / "violacoes_atrasos.png")

    fig, (global_rate, slice_rate, slice_delay) = plt.subplots(
        1, 3, figsize=(width, 4.5), gridspec_kw={"width_ratios": [1, 2, 2]}
    )
    grouped_bars(
        global_rate, summary, ("Todos os UEs",), ("vazao_global_mbps",), 2
    )
    grouped_bars(
        slice_rate,
        summary,
        SLICE_LABELS,
        [f"vazao_{s}_mbps_por_ue" for s in SLICES],
        2,
    )
    grouped_bars(
        slice_delay,
        summary,
        SLICE_LABELS,
        [f"latencia_{s}_ms" for s in SLICES],
        3,
    )
    global_rate.set(title="Vazão efetiva global", ylabel="Mbps")
    slice_rate.set(title="Vazão efetiva por usuário", ylabel="Mbps por UE")
    slice_delay.set(title="Atraso médio de buffer", ylabel="ms")
    save_plot(fig, global_rate, output / "vazao_latencia_atrasos.png")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--hist-dir",
        type=Path,
        default=Path("hist/industrial"),
        help="pasta que contém os históricos de cada atraso",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        choices=tuple(DELAY_COLORS),
        default=DELAYS,
        help="atrasos que serão comparados, incluindo 0 (padrão: 0 1 5)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("env_config/industrial.yml"),
        help="YAML do cenário usado na execução",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/atrasos_sbrt"),
        help="pasta de destino dos CSVs e gráficos",
    )
    parser.add_argument(
        "--episodes",
        nargs=2,
        type=int,
        metavar=("INICIO", "FIM"),
        help="intervalo inclusivo dos números nos nomes dos históricos",
    )
    args = parser.parse_args()
    if 0 not in args.delays or len(set(args.delays)) != len(args.delays):
        parser.error("--delays deve incluir 0 e usar valores distintos.")
    if (
        args.episodes is not None
        and not 0 <= args.episodes[0] <= args.episodes[1]
    ):
        parser.error(
            "Use um intervalo crescente e não negativo em --episodes."
        )

    output_files = (
        "metricas_atrasos.csv",
        "metricas_por_episodio.csv",
        "violacoes_atrasos.png",
        "vazao_latencia_atrasos.png",
    )
    if any((args.output_dir / name).exists() for name in output_files):
        parser.error(
            "Já há resultados em --output-dir. Informe outra pasta para a nova execução."
        )
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
        runs = find_episodes(args.hist_dir, args.episodes, args.delays)
        summary, episodes = collect_metrics(runs, config)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "metricas_atrasos.csv", summary)
    write_csv(args.output_dir / "metricas_por_episodio.csv", episodes)
    plot_metrics(summary, args.output_dir)
    print(
        f"{summary[0]['episodios']} episódios pareados por nome. Critério de violação do SBrT."
    )
    print(f"Gráficos e métricas gravados em {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
