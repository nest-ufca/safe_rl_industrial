"""Calibração pareada do Oracle-RR nos canais de validação da IC.

Exemplo: python potencia_ic.py execucoes/potencia01 --canais D:/canais/InF-DH
Use a mesma linha com --retomar após interrupção. Use apenas SAIDA --status
para ler uma vez o estado, sem executar episódios.
"""
import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
POWER = (20, 23, 26, 30)
CHANNELS = tuple(range(71, 81))
# Primeiro fecha a comparação de potência para 8 em todos os canais.
BLOCKS = ((8,), (6, 10, 11, 12, 13, 14, 16))
GOALS = tuple(sorted(g for group in BLOCKS for g in group))
N = 1000
TOTAL = len(CHANNELS) * len(POWER) * len(GOALS)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, writer, binary=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    opts = {} if binary else {"encoding": "utf8", "newline": ""}
    with NamedTemporaryFile(
        mode="wb" if binary else "w",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
        **opts,
    ) as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
        tmp = Path(stream.name)
    # O Windows pode impedir a troca enquanto um leitor abre o relatório.
    for retry in range(9):
        try:
            tmp.replace(path)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or retry == 8:
                raise
            import time

            time.sleep(min(0.05 * 2**retry, 1.0))


def write_json(path, data):
    save(
        path,
        lambda f: json.dump(
            data, f, indent=2, ensure_ascii=False, allow_nan=False
        ),
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, rows):
    def write(f):
        csv_out = csv.DictWriter(f, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)

    save(path, write)


def measure(d, n, power, goal, seed, bands=100):
    import numpy as np
    from referencias_ic import metrics

    assert int(d["traffic_seed"]) == seed and int(d["channel_index"]) == n
    assert (
        int(d["elapsed_steps"]) == N
        and int(d["tti_candidates"]) == (bands + 1) * (bands + 2) // 2
    )
    assert json.loads(str(d["radio_json"]))["resources"] == bands
    assert json.loads(str(d["radio_json"]))["tx_dbm"] == power
    np.testing.assert_allclose(
        float(d["power_resource_w"]), 10 ** ((power - 30) / 10) / bands
    )
    np.testing.assert_array_equal(d["targets_mbps"], [goal, 5, 0.1])
    row = dict(
        recursos=bands,
        tx_dbm=power,
        meta_embb=goal,
        canal=n,
        semente=seed,
        **metrics(d),
    )
    cap_bad = (
        d["qos_capacity_units"][:, :2] < d["capacity_floors_units"]
    ).any(1)
    misses = d["missed_pkts"] > 0
    late = misses.any(1)
    np.testing.assert_array_equal(cap_bad | late, d["outage_global"])
    row.update(
        ttis_com_violacao=int(d["outage_global"].sum()),
        somente_prazo_pct=100 * (late & ~cap_bad).mean(),
        somente_capacidade_pct=100 * (cap_bad & ~late).mean(),
        prazo_e_capacidade_pct=100 * (late & cap_bad).mean(),
        mcs27_pct_recursos=100
        * (d["rbs_per_ue"] * (d["mcs_per_ue"] == 27)).sum()
        / d["rbs_per_ue"].sum(),
        capacidade_global_mbps=d["capacity_bits"].sum() / N / 250,
        oferta_global_mbps=(d["pkt_incoming"] * d["packet_bits"]).sum()
        / N
        / 250,
    )
    for i, s in enumerate(("embb", "urllc", "mmtc")):
        users = d["slice_ue_assoc"][0, i].astype(bool)
        assert int(d["missed_pkts"][:, i].sum()) == row[s + "_falhas"]
        row[s + "_prazo_tti_pct"] = 100 * misses[:, i].mean()
        row[s + "_capacidade_mbps_ue"] = (
            d["capacity_bits"][:, users].mean() / 250
        )
        row[s + "_ociosa_mbps"] = (
            (d["capacity_bits"][:, users] - d["served_bits"][:, users]).sum()
            / N
            / 250
        )
    return row


def summarize(rows):
    from metricas_tti import aggregate_packets

    output = []
    for g in GOALS:
        control = {
            r["canal"]: r
            for r in rows
            if r["meta_embb"] == g and r["tx_dbm"] == 20
        }
        for p in POWER:
            group = [
                r for r in rows if r["meta_embb"] == g and r["tx_dbm"] == p
            ]
            if not group:
                continue
            assert len({r["canal"] for r in group}) == len(group)
            t = sum(r["ttis"] for r in group)
            bad = sum(r["ttis_com_violacao"] for r in group)
            paired = [
                r["violacao_global_tti_pct"]
                - control[r["canal"]]["violacao_global_tti_pct"]
                for r in group
            ]
            a = dict(
                recursos=group[0]["recursos"],
                tx_dbm=p,
                meta_embb=g,
                canais=len(group),
                ttis=t,
                ttis_com_violacao=bad,
                violacao_global_tti_pct=100 * bad / t,
                diferenca_vs_20dbm_pp=sum(paired) / len(paired),
                canais_ate_10pct=sum(
                    r["violacao_global_tti_pct"] <= 10 for r in group
                ),
            )
            a.update(aggregate_packets(group))
            for k in group[0]:
                if k not in a and k not in ("canal", "semente"):
                    vals = [r[k] for r in group if r[k] is not None]
                    a[k] = math.fsum(vals) / len(vals) if vals else None
            for field in ("falhas", "elegiveis"):
                a["global_" + field] = sum(
                    a[s + "_" + field] for s in ("embb", "urllc", "mmtc")
                )
            a["falhas_global_pacotes_pct"] = (
                100 * a["global_falhas"] / a["global_elegiveis"]
            )
            assert math.isclose(
                a["outage_global_pct"],
                a["violacao_global_tti_pct"],
                abs_tol=1e-8,
            )
            output.append(a)
    return output


def plot(out, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1))
    specs = [
        ("violacao_global_tti_pct", "TTIs com alguma violação", "TTIs (%)"),
        ("global_mbps", "Vazão efetiva global", "Mbps"),
        (
            "embb_falhas_pct",
            "Pacotes eMBB fora do prazo",
            "Pacotes elegíveis (%)",
        ),
        (
            "urllc_falhas_pct",
            "Pacotes URLLC fora do prazo",
            "Pacotes elegíveis (%)",
        ),
    ]
    shown = sorted({r["meta_embb"] for r in summary})
    for i, (ax, (field, title, ylabel)) in enumerate(zip(axes.flat, specs)):
        if i == 0:
            ax.axhspan(0, 10, color="#d9eee6", zorder=0)
            ax.axhline(10, color="#397c65", lw=1, ls=":")
            ax.set_ylim(0, 103)
        for p, c, m in zip(
            POWER,
            ("#354976", "#b6501b", "#00796f", "#824996"),
            ("o", "s", "D", "^"),
        ):
            part = [r for r in summary if r["tx_dbm"] == p]
            ax.plot(
                [r["meta_embb"] for r in part],
                [r[field] for r in part],
                color=c,
                marker=m,
                markersize=5,
                linewidth=2,
                label=f"{p} dBm",
            )
        if i != 0:
            ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.23)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(shown)
    fig.subplots_adjust(
        left=0.086,
        right=0.976,
        bottom=0.113,
        top=0.843,
        hspace=0.38,
        wspace=0.24,
    )
    title = (
        "Oracle-RR · 273 PRBs"
        if summary[0]["recursos"] == 273
        else "Oracle-RR · 100 sub-bandas"
    )
    fig.text(0.045, 0.945, title, fontsize=18, weight="bold")
    fig.text(
        0.045,
        0.905,
        "10 canais de validação por ponto  ·  100 MHz  ·  Faixa global de interesse em verde (0–10%)",
        fontsize=10,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.985, 0.986),
    )
    fig.supxlabel("Requisito de capacidade eMBB (Mbps/UE)", y=0.035)
    save(
        out / "potencia_oracle.png",
        lambda f: fig.savefig(f, format="png", dpi=175),
        True,
    )
    plt.close(fig)


def prepare_plan(out, channels, resume, config_name, paired):
    import yaml

    cfg = yaml.safe_load(
        (ROOT / "env_config" / (config_name + ".yml")).read_text(
            encoding="utf8"
        )
    )
    bands = cfg["basestations"]["num_available_rbs"][0]
    if paired is not None:
        original = read(paired / "plano.json")
        assert (
            original["config"]["basestations"]["num_available_rbs"] == [100]
            and bands == 273
        )
        assert original["config"]["slices"] == cfg["slices"]
        assert original["config"]["radio"] == cfg["radio"]
        assert original["sementes"] == [20000 + n for n in CHANNELS]
    assert (
        cfg["channel"]["scenario"] == "InF-DH"
        and cfg["channel"]["generation_mode"] == "offline"
    )
    assert (
        cfg["radio"]["tx_dbm"] == 20
        and cfg["simulation"]["max_number_steps"] == N
    )
    assert cfg["simulation"]["tti_us"] == 250 and cfg["basestations"][
        "bandwidths"
    ] == [100000000]
    assert [
        cfg["slices"]["slice_req"][s]["offered_mbps"]
        for s in ("embb", "urllc", "mmtc")
    ] == [14, 5, 0.1]
    os.environ["SIONNA_CHANNEL_DIR"] = str(channels)
    stamps = {}
    for n in CHANNELS:
        st = (channels / f"sim_{n}.mat").stat()
        stamps[str(n)] = [st.st_size, st.st_mtime_ns]
    plan = dict(
        config=cfg,
        canais=list(CHANNELS),
        sementes=[20000 + n for n in CHANNELS],
        pasta=str(channels),
        arquivos=stamps,
        potencias_dbm=list(POWER),
        metas_embb=list(GOALS),
        passos=N,
        metodo="Oracle-RR",
        prioridade_mbps_ue=8,
    )
    if paired is not None:
        plan["origem_100"] = str(paired)
    if resume:
        if read(out / "plano.json") != plan:
            raise ValueError("Plano, configuração ou canais modificados.")
    else:
        write_json(out / "plano.json", plan)
    return cfg, bands


def prepare_output(out, resume):
    if not __debug__:
        raise RuntimeError("Execute com verificações habilitadas.")
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / "plano.json").exists():
        raise ValueError("Não há plano salvo para retomar.")


def run(out, channels, resume, config_name="industrial_ic", paired=None):
    prepare_output(out, resume)
    rows = []

    def status(phase, **extra):
        write_json(
            out / "status.json",
            dict(
                estado=phase,
                hora=now(),
                pid=os.getpid(),
                concluidos=len(rows),
                total=TOTAL,
                **extra,
            ),
        )

    try:
        status("preparando")
        import numpy as np
        import yaml

        cfg, bands = prepare_plan(out, channels, resume, config_name, paired)
        print(
            now(), "Plano pronto", TOTAL, "episódios de validação", flush=True
        )
        from oracle_inter.avaliar import episode

        from channels.quadriga import QuadrigaChannels

        reference = {}
        for group in BLOCKS:
            for n in CHANNELS:
                seed = 20000 + n
                ch = QuadrigaChannels(
                    100, 1, np.array([bands]), root_path=str(ROOT)
                )
                ch.configure_radio(cfg["basestations"], cfg["radio"])
                ch.configure_source(cfg["channel"], 250, N)
                ch.episode_channels = ch.read_mat_files(n - 1)
                ch.validate_sampling(250, N)
                for g in group:
                    for p in POWER:
                        path = out / f"meta_{g}" / f"{p}dBm" / f"sim_{n}.npz"
                        status("avaliando", canal=n, meta_embb=g, tx_dbm=p)
                        if not path.exists():
                            config = dict(
                                cfg, radio=dict(cfg["radio"], tx_dbm=p)
                            )
                            ch.configure_radio(
                                config["basestations"], config["radio"]
                            )
                            data, _ = episode(ch, config, n, seed, N, g)
                            save(
                                path,
                                lambda f, values=data: np.savez_compressed(
                                    f, **values
                                ),
                                True,
                            )
                            del data
                        with np.load(path, allow_pickle=False) as stored:
                            d = dict(stored)
                        assert str(d["channel_source_json"]) == ch.source_json
                        ref = reference.setdefault(n, d["pkt_incoming"])
                        np.testing.assert_array_equal(d["pkt_incoming"], ref)
                        if paired is not None:
                            baseline = paired / path.relative_to(out)
                            # A grade antiga pode ainda estar sendo calculada. O ponto a 8
                            # por canal basta para conferir os pacotes de todas as metas.
                            if not baseline.is_file():
                                baseline = (
                                    paired / "meta_8" / "20dBm" / path.name
                                )
                            with np.load(
                                baseline, allow_pickle=False
                            ) as original_data:
                                np.testing.assert_array_equal(
                                    d["pkt_incoming"],
                                    original_data["pkt_incoming"],
                                )
                                for k in (
                                    "tti_us",
                                    "packet_bits",
                                    "strict_deadline",
                                    "deadline_us",
                                    "slice_ue_assoc",
                                ):
                                    np.testing.assert_array_equal(
                                        d[k], original_data[k]
                                    )
                        rows.append(measure(d, n, p, g, seed, bands))
                        del d
                        table(out / "por_canal.csv", rows)
                        if p == POWER[-1]:
                            table(out / "resumo.csv", summarize(rows))
                        status(
                            "avaliando",
                            ultimo_canal=n,
                            ultima_meta=g,
                            ultima_potencia=p,
                        )
                        print(
                            now(),
                            len(rows),
                            "/",
                            TOTAL,
                            "canal",
                            n,
                            "meta",
                            g,
                            "potência",
                            p,
                            flush=True,
                        )
                del ch
            if group == (8,):
                table(out / "piloto_8_mbps.csv", summarize(rows))
                if paired is not None:
                    from comparar_grades import compare

                    compare(paired, out)
        status("conferindo")
        complete = summarize(rows)
        assert len(complete) == len(GOALS) * len(POWER) and len(rows) == TOTAL
        assert all(
            r["canais"] == len(CHANNELS) and r["ttis"] == len(CHANNELS) * N
            for r in complete
        )
        assert len(list(out.glob("meta_*/*dBm/sim_*.npz"))) == TOTAL
        table(out / "resumo.csv", complete)
        plot(out, complete)
        if paired is not None:
            from comparar_grades import compare

            compare(paired, out)
        status("concluido")
        print(now(), "Concluído", flush=True)
    except BaseException as exc:
        status("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--canais", type=Path)
    parser.add_argument("--retomar", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--config",
        choices=["industrial_ic", "industrial_nr273"],
        default="industrial_ic",
    )
    parser.add_argument(
        "--parear",
        type=Path,
        help="Pasta da calibração legacy100 para conferir as chegadas.",
    )
    args = parser.parse_args()
    if args.status:
        print(
            json.dumps(
                dict(read(args.saida / "status.json"), checagem=now()),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.canais is None:
        parser.error("informe --canais")
    else:
        run(
            args.saida.resolve(),
            args.canais.resolve(strict=True),
            args.retomar,
            args.config,
            args.parear.resolve(strict=True) if args.parear else None,
        )
