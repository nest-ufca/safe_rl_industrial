"""Avalia um checkpoint MARLSafe com atraso na observação inter-slice."""

import argparse
import gc
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from metricas_tti import aggregate_packets, packet_metrics
from ray.rllib.connectors.agent.obs_preproc import ObsPreprocessorConnector
from ray.rllib.policy.policy import Policy
from ray.rllib.utils.spaces.space_utils import unsquash_action

from agents.marl_safe import MARLSafe
from associations.industrial import IndustrialAssociation
from channels.channel_source import prepare_config
from channels.quadriga import QuadrigaChannels
from mobilities.simple import SimpleMobility
from sixg_radio_mgmt import MARLCommEnv
from traffics.industrial import IndustrialTraffic

ROOT = Path(__file__).resolve().parent
SLICES = ("embb", "urllc", "mmtc")
INTER_AGENT = "player_0"


def summarize(data, packet_bits, requirements):
    members = data["slice_ue_assoc"]
    users = members.sum(axis=2)
    if np.any(users == 0):
        raise ValueError("O cenário deve ter usuários nos três slices.")

    def by_slice(values):
        return np.einsum("tsu,tu->ts", members, values)

    step_us = int(data["tti_us"])
    effective = data["pkt_effective_thr"] * packet_bits / step_us
    capacity = data["capacity_bits"] / step_us
    latency = by_slice(data["buffer_latencies"]) / users
    effective_slice = by_slice(effective) / users
    capacity_slice = by_slice(capacity) / users
    drops = by_slice(data["dropped_pkts"])
    arrivals = by_slice(data["pkt_incoming"])

    metrics = {"global_mbps": float(effective.sum(axis=1).mean())}
    for i, name in enumerate(SLICES):
        metrics[f"{name}_mbps_por_ue"] = float(effective_slice[:, i].mean())
        metrics[f"{name}_atraso_medio_ms"] = float(latency[:, i].mean())
        metrics[f"{name}_rbs_medio"] = float(
            data["rbs_per_slice"][:, i].mean()
        )
        total = int(arrivals[:, i].sum())
        metrics[f"{name}_descartes_pct"] = (
            100 * float(drops[:, i].sum()) / total if total else None
        )

    # O gerador original verifica a taxa calculada a partir dos RBs.
    # Hélio usa a taxa que saiu do buffer para verificar o mesmo limiar.
    for label, throughput in (
        ("sbrt", capacity_slice),
        ("efetiva", effective_slice),
    ):
        violations = []
        for i, name in enumerate(SLICES):
            req = requirements[name]
            exceeded = latency[:, i] > req["latency"]
            checks = [exceeded]
            metrics[f"{name}_viol_atraso_pct"] = 100 * float(exceeded.mean())
            if name != "mmtc":
                below = throughput[:, i] < req["ue_throughput"]
                checks.append(below)
                metrics[f"{name}_viol_vazao_{label}_pct"] = 100 * float(
                    below.mean()
                )
            metrics[f"{name}_viol_{label}_pct"] = 100 * float(np.mean(checks))
            violations.extend(checks)
        metrics[f"global_viol_{label}_pct"] = 100 * float(np.mean(violations))
    metrics.update(packet_metrics(data))
    return metrics


def evaluate(
    policies,
    episode,
    seed,
    delay,
    steps,
    output,
    *,
    rotate_rr=False,
    channel_class=QuadrigaChannels,
    traffic_class=IndustrialTraffic,
    config_name="industrial",
    embb_target=None,
    embb_offer=None,
):
    env = MARLCommEnv(
        ChannelClass=channel_class,
        TrafficClass=traffic_class,
        MobilityClass=SimpleMobility,
        AssociationClass=IndustrialAssociation,
        config_file=config_name,
        seed=seed,
        root_path=str(ROOT),
        initial_episode_number=episode,
        max_episode_number=episode + 1,
        save_hist=False,
    )
    comm = env.comm_env
    if embb_target is not None:
        if "offered_mbps" not in comm.slice_req["embb"]:
            raise ValueError("A oferta deve ser independente da meta eMBB")
        comm.slice_req["embb"]["ue_throughput"] = float(embb_target)
    if embb_offer is not None:
        if not np.isfinite(embb_offer) or embb_offer < 0:
            raise ValueError("Oferta eMBB deve ser finita e não negativa")
        comm.slice_req["embb"]["offered_mbps"] = float(embb_offer)
    agent = MARLSafe(
        env,
        comm.max_number_ues,
        comm.max_number_slices,
        comm.max_number_basestations,
        comm.num_available_rbs,
        rotate_rr=rotate_rr,
    )
    env.set_agent_functions(
        agent.obs_space_format,
        agent.action_format,
        agent.calculate_reward,
        agent.get_obs_space(),
        agent.get_action_space(),
    )
    if steps is None:
        steps = comm.max_number_steps
    if not delay < steps <= comm.max_number_steps:
        raise ValueError(
            "O número de passos deve superar o atraso e caber no episódio."
        )

    start = time.perf_counter()
    print(
        f"{delay} TTI | sim_{episode + 1} | iniciando {steps} passos",
        flush=True,
    )
    obs, _ = env.reset(seed=seed, options={"initial_episode": episode})
    history = deque(maxlen=delay + 1)
    inter_observed, inter_received, source_steps = [], [], []
    intra_actions, rr_starts = [], []
    for step in range(steps):
        instant = obs[INTER_AGENT].copy()
        history.append((step, instant))
        source, received = history[0]
        source_steps.append(source)
        inter_observed.append(instant)
        inter_received.append(received)
        actions = {}
        for name, current in obs.items():
            inter = name == INTER_AGENT
            policy = policies[
                "inter_slice_sched" if inter else "intra_slice_sched"
            ]
            decision, _, _ = policy.compute_single_action(
                received if inter else current,
                explore=False,
            )
            actions[name] = unsquash_action(
                decision, policy.action_space_struct
            )
        intra_actions.append(
            [int(actions[f"player_{i}"]) for i in range(1, 4)]
        )
        if rotate_rr:
            rr_starts.append(agent.rr_cursor.copy())
        obs, _, done, _, _ = env.step(actions)
        if done["__all__"] != (step + 1 == comm.max_number_steps):
            raise RuntimeError("Término inesperado do episódio.")
        if (step + 1) % 250 == 0:
            print(
                f"{delay} TTI | sim_{episode + 1} | {step + 1}/{steps}",
                flush=True,
            )

    raw = comm.metrics_hist.metrics_hist
    data = {
        key: np.stack(raw[key])
        for key in (
            "slice_ue_assoc",
            "pkt_incoming",
            "pkt_throughputs",
            "pkt_effective_thr",
            "buffer_latencies",
            "dropped_pkts",
            "buffer_occupancies",
            "source_bits",
            "source_residual_bits",
            "capacity_bits",
            "served_bits",
            "buffer_bits",
            "pending_pkts",
            "expired_pkts",
            "overflow_pkts",
            "expired_partial_bits",
        )
    }
    data["rbs_per_slice"] = np.stack(
        [
            assoc @ sched.sum(axis=(0, 2))
            for assoc, sched in zip(
                data["slice_ue_assoc"], raw["sched_decision"]
            )
        ]
    )
    data["rbs_per_ue"] = np.stack(
        [sched.sum(axis=(0, 2)) for sched in raw["sched_decision"]]
    ).astype(np.int32)
    data["intra_actions"] = np.asarray(intra_actions, dtype=np.int8)
    if rotate_rr:
        data["rr_cursor_before"] = np.stack(rr_starts)
        data["rr_cursor_end"] = agent.rr_cursor.copy()
    data["inter_observed"] = np.stack(inter_observed)
    data["inter_received"] = np.stack(inter_received)
    data["inter_source_step"] = np.asarray(source_steps)
    if not np.array_equal(
        data["inter_source_step"], np.maximum(0, np.arange(steps) - delay)
    ):
        raise RuntimeError(
            "A idade da observação diverge do atraso solicitado."
        )
    if not np.array_equal(
        data["inter_received"],
        data["inter_observed"][data["inter_source_step"]],
    ):
        raise RuntimeError(
            "A observação usada diverge da registrada no TTI de origem."
        )

    data.update(comm.export_history())
    metrics = summarize(data, comm.pkt_sizes, comm.slices.requirements)
    np.savez_compressed(output / f"sim_{episode + 1}.npz", **data)
    elapsed = time.perf_counter() - start
    print(
        f"{delay} TTI | sim_{episode + 1} | concluído em {elapsed:.1f}s",
        flush=True,
    )
    env.close()
    return dict(
        channel=episode + 1,
        seed=seed,
        steps=steps,
        seconds=elapsed,
        metrics=metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config",
        default="industrial",
        help="Nome do YAML em env_config, sem .yml. Ex.: industrial_sionna",
    )
    parser.add_argument(
        "--channels",
        type=Path,
        help="Pasta opcional de arquivos .mat ou cache.",
    )
    parser.add_argument(
        "--sim",
        type=int,
        nargs="+",
        required=True,
        help="Números em sim_N.mat",
    )
    parser.add_argument(
        "--seed", type=int, default=15, help="Semente do primeiro canal"
    )
    parser.add_argument(
        "--delay", type=int, choices=(0, 1, 5, 10), required=True
    )
    parser.add_argument(
        "--rr-mode",
        choices=("fixed", "rotating"),
        default="fixed",
        help="fixed preserva o escalonador original. rotating alterna os UEs por slice.",
    )
    parser.add_argument("--steps", type=int, help="Limite para um teste curto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(args.sim) != len(set(args.sim)) or min(args.sim) < 1:
        parser.error("--sim deve listar canais positivos distintos.")
    config_path, channel_dir = prepare_config(
        ROOT, args.config, args.channels, args.sim
    )
    output = args.output / f"delay_{args.delay}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "industrial.yml").write_bytes(config_path.read_bytes())
    checkpoint = args.checkpoint.resolve(strict=True)
    policies = Policy.from_checkpoint(str(checkpoint))
    for policy in policies.values():
        preprocessors = policy.agent_connectors[ObsPreprocessorConnector]
        if any(not pp.is_identity() for pp in preprocessors):
            raise ValueError(
                "O avaliador requer pré-processamento de observação identidade."
            )
        if (
            not policy.config["normalize_actions"]
            or policy.get_initial_state()
        ):
            raise ValueError(
                "O avaliador requer políticas sem estado e ações normalizadas."
            )

    episodes = []
    for i, channel in enumerate(args.sim):
        episodes.append(
            evaluate(
                policies,
                channel - 1,
                args.seed + i,
                args.delay,
                args.steps,
                output,
                rotate_rr=args.rr_mode == "rotating",
                config_name=args.config,
            )
        )
        gc.collect()
    aggregate = {
        key: (
            float(np.mean(valid))
            if (
                valid := [
                    e["metrics"][key]
                    for e in episodes
                    if e["metrics"][key] is not None
                ]
            )
            else None
        )
        for key in episodes[0]["metrics"]
    }
    aggregate.update(aggregate_packets([e["metrics"] for e in episodes]))
    summary = {
        "checkpoint": str(checkpoint),
        "channels": str(channel_dir) if channel_dir else None,
        "config": args.config,
        "delay_tti": args.delay,
        "clock_version": 1,
        "rr_mode": args.rr_mode,
        "episodes": episodes,
        "aggregate": aggregate,
    }
    (output / "resumo.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
