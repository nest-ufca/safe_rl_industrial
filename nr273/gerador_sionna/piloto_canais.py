"""Piloto de canais Sionna. Gera um único lote e reproduz alocações já salvas."""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def _radio_model():
    # Este piloto também pode ser chamado como script a partir de gerador_sionna.
    from channels import nr_mcs
    from channels.radio import Link

    return Link, nr_mcs


Link, nr_mcs = _radio_model()

PROFILES = ("InF-SH", "InF-DH")
INDICES = range(71, 76)
POWERS = (15, 20, 23, 35)
LAGS = (1, 5, 10)
LABELS = ("Todos", "eMBB", "URLLC", "mMTC")
LINKS = {
    p: Link(
        100e6,
        100,
        6e9,
        "matched",
        "mrt",
        p,
        -174,
        9,
        mcs_block_bits=640,
        mcs_bler_target=0.1,
    )
    for p in POWERS
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(n):
    file = ROOT / "validacao" / "ruido100" / "delay_0" / f"sim_{n}.npz"
    with np.load(file, allow_pickle=False) as f:
        r = f["rbs_per_ue"]
        check(
            f["tti_us"] == 250 and f["elapsed_steps"] == 1000,
            "Incompatibilidade temporal",
        )
        check(
            r.shape == (1000, 100)
            and (r >= 0).all()
            and (r.sum(axis=1) == 100).all(),
            "Grade de alocação inválida",
        )
        np.testing.assert_array_equal(
            np.add.reduceat(r, [0, 30, 70], axis=1), f["rbs_per_slice"]
        )
        np.testing.assert_array_equal(f["inter_source_step"], np.arange(1000))
        assoc = f["slice_ue_assoc"]
        for k, s in enumerate((slice(0, 30), slice(30, 70), slice(70, 100))):
            check((assoc[:, k, s] == 1).all(), "Associação inesperada")
    return r


def analyze(h, r):
    # Um identificador por par (TTI,UE). O EESM agrega somente os recursos desse par.
    nsteps, nusers = r.shape
    ids = np.repeat(np.arange(r.size), r.ravel())
    active = np.flatnonzero(r)
    ue = ids % nusers
    tick = ids // nusers
    rb = np.tile(np.arange(nusers), nsteps)
    out = {}
    for lag in (0, *LAGS):
        taps = h[0, :, ue, rb, np.maximum(0, tick - lag)]
        for power, link in LINKS.items():
            snr = link.snr(taps)
            check(
                np.isfinite(snr).all() and (snr > 0).all(),
                "SNR nula ou não finita",
            )
            m = nr_mcs.choose(
                snr, ids, r.size, link.mcs_block_bits, link.mcs_bler_target
            )
            check(
                np.array_equal(m != -2, r.ravel() > 0),
                "MCS de usuário sem alocação",
            )
            if not lag:
                # Verificação direta da mesma operação aplicada no simulador.
                for t in (0, nsteps - 1):
                    sel = tick == t
                    ref = link.allocated_mcs(taps[sel], ue[sel], nusers)
                    np.testing.assert_array_equal(ref, m.reshape(r.shape)[t])
                out[power] = dict(
                    db=10 * np.log10(snr.astype(float)),
                    user=ue,
                    mcs=m[active],
                    uid=active % nusers,
                    tti=active // nusers,
                )
            else:
                out[power][lag] = m[active] - out[power]["mcs"]
    return out


def read_one(folder, positions, profile, n, r):
    file = folder / profile / f"sim_{n}.mat"
    m = loadmat(
        file,
        simplify_cells=True,
        variable_names=["configChannel", "posUEs", "velUEs", "losUEs"],
    )
    c = m["configChannel"]
    LINKS[20].validate_trace(c["bandwidth"], c["carrierFreq"], c["numOfRBs"])
    check(
        c["scenarioType"] == profile
        and c["realization"] == n
        and c["numOfTTIs"] == 1000
        and c["ttiDuration"] == 0.00025
        and c["widthRB"] == 1e6
        and c["seedMaster"] == 10,
        "Metadados de canal incompatíveis",
    )
    pos = loadmat(positions / file.name, variable_names=["posUEs"])["posUEs"]
    np.testing.assert_array_equal(m["posUEs"], pos)
    if profile == PROFILES[1]:
        sh = loadmat(
            folder / PROFILES[0] / file.name,
            variable_names=["posUEs", "velUEs"],
        )
        for key in ("posUEs", "velUEs"):
            np.testing.assert_array_equal(sh[key], m[key])
    h = loadmat(file, variable_names=["H"])["H"]
    check(
        h.shape == (1, 4, 100, 100, 1001)
        and np.iscomplexobj(h)
        and np.isfinite(h).all(),
        "Resposta de canal inválida",
    )
    los = np.asarray(m["losUEs"]).ravel()
    check(los.size == 100 and np.isin(los, [0, 1]).all(), "Visada inválida")
    return analyze(h, r), los


def save(folder, name, rows):
    with (folder / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pct(x):
    return round(float(100 * np.mean(x)), 6)


def report(folder, results):
    summary, individual, hist, variations = [], [], [], []
    curves = {}
    for profile in PROFILES:
        for power in POWERS:
            allfiles = [results[profile, n][0][power] for n in INDICES]
            merged = {
                k: np.concatenate([a[k] for a in allfiles])
                for k in allfiles[0]
            }
            check(
                merged["db"].size == 500000 and merged["mcs"].size == 350035,
                "Amostra diferente do diagnóstico anterior",
            )
            for n, a in [*zip(INDICES, allfiles), ("todos", merged)]:
                los = (
                    results[profile, n][1]
                    if n != "todos"
                    else np.concatenate(
                        [results[profile, j][1] for j in INDICES]
                    )
                )
                for label, lo, hi in zip(
                    LABELS, [0, 0, 30, 70], [100, 30, 70, 100]
                ):
                    select = (a["uid"] >= lo) & (a["uid"] < hi)
                    db = a["db"][(a["user"] >= lo) & (a["user"] < hi)]
                    m = a["mcs"][select]
                    q = np.percentile(db, [5, 50, 95])
                    cols = dict(
                        perfil=profile,
                        canal=n,
                        potencia_dbm=power,
                        grupo=label,
                    )
                    row = dict(
                        **cols,
                        los_pct=pct(los.reshape(-1, 100)[:, lo:hi]),
                        n_recursos=len(db),
                        snr_p05_db=q[0],
                        snr_mediana_db=q[1],
                        snr_p95_db=q[2],
                        n_ue_tti=len(m),
                        mcs_mediana=float(np.median(m)),
                        mcs27_pct=pct(m == 27),
                        qam256_pct=pct(m >= 20),
                        sem_mcs_pct=pct(m < 0),
                        eficiencia_media_bps_hz=float(
                            nr_mcs.efficiency(m).mean()
                        ),
                    )
                    (summary if n == "todos" else individual).append(row)
                    if n != "todos":
                        continue
                    counts = np.bincount(m.astype(int) + 1, minlength=29)
                    for k, c in enumerate(counts, start=-1):
                        hist.append(
                            dict(
                                **cols,
                                mcs=k,
                                n=int(c),
                                percentual=100 * c / len(m),
                            )
                        )
                    for lag in LAGS:
                        delta = a[lag][select & (a["tti"] >= lag)]
                        variations.append(
                            dict(
                                **cols,
                                intervalo_tti=lag,
                                n=len(delta),
                                mcs_diferente_pct=pct(delta != 0),
                                anterior_maior_pct=pct(delta > 0),
                                anterior_menor_pct=pct(delta < 0),
                            )
                        )
                    if power == 20 and label == "Todos":
                        curves[profile] = np.sort(db), 100 * counts / len(m)
    for name, rows in (
        ("resumo.csv", summary),
        ("por_canal.csv", individual),
        ("distribuicao_mcs.csv", hist),
        ("variacao_temporal.csv", variations),
    ):
        save(folder, name, rows)
    draw(folder, curves, summary, variations)


def draw(folder, curves, summary, variations):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.3), layout="constrained")
    a, b, c, d = ax.ravel()
    for i, (profile, color) in enumerate(
        zip(PROFILES, ["#156199", "#bd4b18"])
    ):
        db, hist = curves[profile]
        style = dict(color=color, label=profile)
        a.plot(
            np.percentile(db, np.linspace(0, 100, 1001)),
            np.linspace(0, 100, 1001),
            lw=2.4,
            **style,
        )
        b.bar(np.arange(-1, 28) + (i - 0.5) * 0.4, hist, width=0.4, **style)
        s = [
            r
            for r in summary
            if r["perfil"] == profile and r["grupo"] == "Todos"
        ]
        c.plot(POWERS, [r["mcs27_pct"] for r in s], "o-", lw=2.3, **style)
        v = [
            r
            for r in variations
            if r["perfil"] == profile
            and r["grupo"] == "Todos"
            and r["potencia_dbm"] == 20
        ]
        d.plot(
            LAGS, [r["mcs_diferente_pct"] for r in v], "o-", lw=2.3, **style
        )
    for panel, title, xlabel, ylabel in zip(
        ax.ravel(),
        [
            "SNR por recurso a 20 dBm",
            "Distribuição do MCS a 20 dBm",
            "Frequência do MCS máximo",
            "Variação do MCS a 20 dBm",
        ],
        [
            "SNR (dB)",
            "MCS (−1 indica ausência de MCS viável)",
            "Potência total (dBm)",
            "Separação temporal (TTIs)",
        ],
        [
            "Fração acumulada",
            "Pares UE e TTI",
            "Pares UE e TTI com MCS 27",
            "Pares com MCS diferente",
        ],
    ):
        panel.set(title=title, xlabel=xlabel, ylabel=ylabel)
        panel.grid(axis="y", alpha=0.19)
        panel.set_axisbelow(True)
        panel.set_ylim(bottom=0)
        panel.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        panel.spines[["top", "right"]].set_visible(False)
        panel.legend(frameon=False)
    b.set_xticks([-1, 3, 7, 11, 15, 19, 23, 27])
    c.set_xticks(POWERS)
    d.set_xticks(LAGS)
    fig.suptitle(
        "Canais industriais de 100 MHz  |  Alocações fixas dos canais 71 a 75",
        fontsize=15,
    )
    fig.savefig(folder / "snr_mcs.png", dpi=160)
    plt.close(fig)


NOTES = """# Diagnóstico de canais industriais

Compare InF-SH e InF-DH em snr_mcs.png e resumo.csv. A referência é 20 dBm. As potências de 15, 23 e 35 dBm usam os mesmos coeficientes de canal. Os cinco pares partem das posições dos arquivos sim_71 a sim_75 do hall_2. Velocidades idênticas em SH e DH. O estado de visada é sorteado pelo modelo. O teto de 10 m é uma hipótese.

A grade tem 100 sub-bandas abstratas de 1 MHz a 6 GHz e 1.000 TTIs de 250 µs. A potência total é repartida igualmente. Usamos MRT ideal, densidade de ruído de −174 dBm/Hz e figura de ruído de 9 dB. A SNR considera os 500.000 recursos alocados por perfil. Cada um dos 350.035 pares de usuário e TTI com alocação contribui uma vez para a distribuição de MCS. A eficiência média por par não mede a vazão entregue.

Reutilizamos a alocação em validacao/ruido100/delay_0, com os recursos contíguos em ordem de usuário. O índice é calculado por EESM nos recursos de cada usuário, com as curvas do projeto para 640 bits e BLER alvo de 10%. O valor −1 indica que nenhum MCS atingiu o alvo. O índice 27 é o máximo. A fração de visada conta usuários em cada realização.

Em variacao_temporal.csv, comparamos o MCS estimado em t com o de t−d para o mesmo usuário e as mesmas frequências alocadas em t. Descartamos os d primeiros TTIs de cada arquivo. Essa medida caracteriza a variação do enlace. A política, as filas e o atraso de observação do inter-slice não foram simulados. Os arquivos por_canal.csv e distribuicao_mcs.csv permitem examinar a variabilidade e a saturação. Use cada par de canais como unidade experimental. Os TTIs vizinhos são correlacionados.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--posicoes", type=Path, required=True)
    p.add_argument("--python-sionna", type=Path, required=True)
    p.add_argument(
        "--so-analisar",
        action="store_true",
        help="Usar os dez arquivos gerados e recalcular os relatórios.",
    )
    args = p.parse_args()
    folder = args.saida.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not args.so_analisar and (folder / "status.json").exists():
        raise FileExistsError("Escolha uma nova pasta.")
    state = {"gerados": 0, "analisados": 0, "total": 10}

    def status(phase, detail=""):
        state.update(
            etapa=phase,
            detalhe=detail,
            hora=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        tmp = folder / "status.tmp"
        tmp.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(folder / "status.json")
        print(json.dumps(state, ensure_ascii=False), flush=True)

    try:
        status("preparacao")
        schedules = {n: schedule(n) for n in INDICES}
        check(
            sum(np.count_nonzero(r) for r in schedules.values()) == 350035,
            "Alocações de referência inesperadas",
        )
        (folder / "LEIA_ME.md").write_text(NOTES, encoding="utf-8")
        if not args.so_analisar:
            cmd = [
                str(args.python_sionna),
                "-B",
                "-u",
                str(HERE / "gerar.py"),
                "--saida",
                str(folder),
                "--cenario",
                "ambos",
                "--inicio",
                "71",
                "--quantidade",
                "5",
                "--seed",
                "10",
                "--posicoes",
                str(args.posicoes),
            ]
            (folder / "parametros.json").write_text(
                json.dumps(
                    dict(
                        geracao=cmd,
                        radio=[
                            json.loads(link.stamp()) for link in LINKS.values()
                        ],
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
            status("geracao")
            with subprocess.Popen(
                cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8"
            ) as process:
                for line in process.stdout:
                    print(line.strip(), flush=True)
                    if line.lstrip().startswith("{"):
                        item = json.loads(line)
                        check(
                            item["forma"] == [1, 4, 100, 100, 1001],
                            "Dimensão incompatível",
                        )
                        state["gerados"] += 1
                        status("geracao", item["arquivo"])
                check(
                    process.wait() == 0, "A geração falhou. Consulte erros.log"
                )
        files = [(profile, n) for n in INDICES for profile in PROFILES]
        check(
            all(
                (folder / profile / f"sim_{n}.mat").is_file()
                for profile, n in files
            ),
            "Lote incompleto",
        )
        state["gerados"] = len(files)
        results = {}
        status("analise")
        for profile, n in files:
            results[profile, n] = read_one(
                folder, args.posicoes, profile, n, schedules[n]
            )
            state["analisados"] += 1
            status("analise", f"{profile} sim_{n}")
        report(folder, results)
        status("concluido", "snr_mcs.png e resumo.csv")
    except BaseException as exc:
        status("erro", str(exc))
        raise


if __name__ == "__main__":
    main()
