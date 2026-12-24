"""Compara uma política congelada com os históricos existentes do Oracle no cenário C."""
import argparse
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from potencia_ic import CHANNELS, ROOT, N, now, read, save, table, write_json
from referencias_ic import aggregate, metrics, read_policies
from varredura_c import GOALS, ORDER, audit, load, plan_for

CONFIG = "industrial_nr273_c"


def checked_plan(oracle, checkpoint, mode):
    prior = read(oracle / "plano.json")
    ref = Path(prior["referencia"])
    assert plan_for(ref) == prior
    assert read(oracle / "status.json")["estado"] == "concluido"
    assert (
        yaml.safe_load(
            (ROOT / "env_config" / (CONFIG + ".yml")).read_text(
                encoding="utf8"
            )
        )
        == prior["config"]
    )
    for agent in ("inter_slice_sched", "intra_slice_sched"):
        (checkpoint / "policies" / agent / "policy_state.pkl").resolve(
            strict=True
        )
    return dict(
        **prior,
        oracle=str(oracle),
        checkpoint=str(checkpoint),
        modo=mode,
        metodos=["MARLSafe", "Oracle-RR"],
        atraso_extra=0,
        explorar=False,
        rr_rotativo=True,
    )


def paired_classes(plan, n, orig):
    """Um único canal em memória por vez. A ordem física vale para todo o episódio."""
    from channels.quadriga import QuadrigaChannels

    cfg = plan["config"]
    base = QuadrigaChannels(100, 1, np.array([273]), root_path=str(ROOT))
    base.configure_radio(cfg["basestations"], cfg["radio"])
    base.configure_source(cfg["channel"], 250, N)
    base.episode_channels = base.read_mat_files(n - 1)[:, :, ORDER, :, :]
    base.validate_sampling(250, N)
    assert base.source_json == str(orig["channel_source_json"])

    class PairedChannel(QuadrigaChannels):
        def read_mat_files(self, episode):
            if episode != n - 1:
                raise ValueError("Canal inesperado")
            for key in (
                "source_json",
                "sample_us",
                "trace_bandwidth_hz",
                "trace_carrier_hz",
                "trace_power_dbm",
                "trace_width_field_hz",
            ):
                setattr(self, key, getattr(base, key))
            return base.episode_channels

    return PairedChannel, paired_traffic(n, orig)


def paired_traffic(n, orig):
    from traffics.industrial import IndustrialTraffic

    rates = (
        orig["pkt_incoming"]
        * orig["packet_bits"]
        * (1e6 / int(orig["tti_us"]))
    )
    assert rates.shape == (N, 100)

    class PairedTraffic(IndustrialTraffic):
        def step(self, slice_ue_assoc, slice_req, step_number, episode_number):
            if episode_number != n - 1:
                raise ValueError("Tráfego de outro episódio")
            return rates[step_number].copy()

    return PairedTraffic


def check_pair(m, o):
    for k in (
        "physical_ue_id",
        "channel_source_json",
        "radio_json",
        "pkt_incoming",
        "slice_ue_assoc",
        "targets_mbps",
        "packet_bits",
        "deadline_us",
        "strict_deadline",
        "tti_us",
        "elapsed_steps",
    ):
        np.testing.assert_array_equal(m[k], o[k], err_msg=k)
    np.testing.assert_array_equal(m["inter_source_step"], np.arange(N))
    assert (
        m["intra_actions"].shape == (N, 3)
        and np.isin(m["intra_actions"], [0, 1, 2]).all()
    )
    # A meta efetiva também precisa estar na observação das redes.
    goal = float(o["targets_mbps"][0])
    expected = [1, 0.6, 0.4, 5 / goal, 0.02, 0.6, 0.1 / goal, 1, 1]
    np.testing.assert_allclose(
        m["inter_observed"][:, :9], np.tile(expected, (N, 1)), atol=1e-6
    )


def report(out, rows):
    summary = aggregate(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    table(out / "por_canal.csv", [{k: r.get(k) for k in fields} for r in rows])
    fields = list(dict.fromkeys(k for r in summary for k in r))
    table(out / "resumo.csv", [{k: r.get(k) for k in fields} for r in summary])
    pairs = []
    for goal in sorted({r["meta_embb"] for r in rows}):
        m, o = [r for r in summary if r["meta_embb"] == goal]
        assert (
            m["metodo"] == "MARLSafe"
            and o["metodo"] == "Oracle-RR"
            and m["canais"] == o["canais"]
        )
        key = "violacao_global_tti_pct"
        diffs = {
            r["canal"]: r[key]
            for r in rows
            if r["meta_embb"] == goal and r["metodo"] == "MARLSafe"
        }
        for r in rows:
            if r["meta_embb"] == goal and r["metodo"] == "Oracle-RR":
                diffs[r["canal"]] -= r[key]
        pairs.append(
            dict(
                meta_embb=goal,
                canais=m["canais"],
                marlsafe_pct=m[key],
                oracle_rr_pct=o[key],
                diferenca_marl_menos_oracle_pp=m[key] - o[key],
                canais_menos_violacoes_oracle=sum(
                    v > 0 for v in diffs.values()
                ),
                mediana_diferenca_pp=float(np.median(list(diffs.values()))),
                diferenca_vazao_oracle_menos_marl_mbps=o["global_mbps"]
                - m["global_mbps"],
                diferenca_falhas_urllc_marl_menos_oracle_pp=m[
                    "urllc_falhas_pct"
                ]
                - o["urllc_falhas_pct"],
            )
        )
    table(out / "comparacao.csv", pairs)
    return summary


def run(out, oracle, checkpoint, mode, resume):
    if not __debug__:
        raise RuntimeError("Execute com verificações habilitadas")
    plan = checked_plan(oracle, checkpoint, mode)
    os.environ["SIONNA_CHANNEL_DIR"] = plan["pasta"]
    if resume:
        if read(out / "plano.json") != plan:
            raise ValueError("A referência ou o checkpoint mudou")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "plano.json", plan)
    rows = []
    paths = {
        (n, g): out / f"meta_{g}" / f"sim_{n}.npz"
        for n in CHANNELS
        for g in GOALS
    }
    done = {k for k, p in paths.items() if p.exists()}

    def status(state, **other):
        write_json(
            out / "status.json",
            dict(
                estado=state,
                hora=now(),
                pid=os.getpid(),
                concluidos=len(done),
                total=len(paths),
                **other,
            ),
        )

    try:
        status("carregando políticas")
        import torch
        from avaliar_atrasos_local import evaluate
        from graficos_ic import plot

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        policies = read_policies(checkpoint)
        print(now(), "Políticas carregadas", checkpoint, flush=True)
        for n in CHANNELS:
            seed = 20000 + n
            orig = load(Path(plan["referencia"]) / "C" / f"sim_{n}.npz")
            classes = None
            for g in GOALS:
                o = (
                    orig
                    if g == 8
                    else load(oracle / f"meta_{g}" / f"sim_{n}.npz")
                )
                audit(o, n, g, orig)
                file = paths[n, g]
                status("avaliando", canal=n, meta_embb=g)
                if file.exists():
                    m = load(file)
                else:
                    if classes is None:
                        classes = paired_classes(plan, n, orig)
                    with TemporaryDirectory(dir=out) as tmp:
                        evaluate(
                            policies,
                            n - 1,
                            seed,
                            0,
                            N,
                            Path(tmp),
                            rotate_rr=True,
                            channel_class=classes[0],
                            traffic_class=classes[1],
                            config_name=CONFIG,
                            embb_target=g,
                        )
                        m = load(Path(tmp) / file.name)
                    m.update(
                        physical_ue_id=ORDER,
                        cenario="C",
                        channel_index=n,
                        traffic_seed=seed,
                    )
                check_pair(m, o)
                for label, data in (("MARLSafe", m), ("Oracle-RR", o)):
                    rows.append(
                        dict(
                            metodo=label,
                            meta_embb=g,
                            canal=n,
                            semente=seed,
                            **metrics(data),
                        )
                    )
                if not file.exists():
                    save(
                        file,
                        lambda f, values=m: np.savez_compressed(f, **values),
                        True,
                    )
                done.add((n, g))
                summary = report(out, rows)
                status("avaliando", ultimo_canal=n, ultima_meta=g)
                print(
                    now(),
                    len(done),
                    "/",
                    len(paths),
                    n,
                    g,
                    "validado",
                    flush=True,
                )
                del m, o
                gc.collect()
            del orig, classes
            gc.collect()
        assert len(summary) == 2 * len(GOALS) and all(
            r["canais"] == len(CHANNELS) for r in summary
        )
        status("gerando gráficos")
        plot(out, summary)
        status("concluido")
        print(now(), "Comparação concluída", flush=True)
    except BaseException as exc:
        status("interrompido", erro=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--oracle", type=Path, default=ROOT / "execucoes/varredura_c01"
    )
    parser.add_argument(
        "--modo", choices=("transferencia", "retreinado"), required=True
    )
    parser.add_argument("--retomar", action="store_true")
    a = parser.parse_args()
    run(
        a.saida.resolve(),
        a.oracle.resolve(strict=True),
        a.checkpoint.resolve(strict=True),
        a.modo,
        a.retomar,
    )
