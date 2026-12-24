"""Train and evaluate the three allocation methods on paired scenario seeds."""

from pathlib import Path
import argparse
import copy
import json
import subprocess
import numpy as np
import torch
from scipy.stats import t as student_t
from ppo.agents.allocation import sac_ratios
from ppo.envs.PPOenv import PPOISACEnv
from ppo.envs.HIERenv import HierISACEnv
from ppo.utils.project_config import ProjectConfig
from ppo.utils.mappo_trainer import MAPPOTrainer
from ppo.utils.hier_trainer import HierarchicalISACTrainer
from benchmark.tracking_benchmark import TrackingReference


METHODS = ("mappo", "hierarchical", "hierarchical_single_bwp")
METRICS = (
    "mean_embb_rate_mbps",
    "qos_eMBB_rate",
    "qos_URLLC_rate",
    "qos_satisfaction_rate",
    "sensing_success_prob_mean",
    "mean_urllc_latency_ms",
    "aoi_mean",
    "pos_error_mean_m",
    "vel_error_mean_mps",
    "u_pos_mean",
    "u_vel_mean",
    "energy_cost",
    "switch_cost",
    "guardband_cost",
    "conditional_pcrb_pos",
    "conditional_pcrb_vel",
    "pos_rmse_m", "vel_rmse_mps", "vel_nees_mean", "nis_normalized_mean",
    "vel_cov_trace_mean_m2ps2", "vel_uncertainty_std_mean_mps",
    "sensing_detected_pairs", "sensing_targets_detected",
    "episode_length",
    "terminal_failure",
)

# Metrics accumulated as episode totals rather than per-step means.
EPISODE_TOTALS = {"energy_cost", "switch_cost", "guardband_cost"}
RMSE_INPUTS = {"pos_rmse_m": "pos_error_sq_sum_m2",
               "vel_rmse_mps": "vel_error_sq_sum_m2ps2"}
NIS_INPUTS = ("nis_sum", "nis_dof_sum")
METHOD_LABELS = ("MAPPO", "Hierarchical\nMulti-BWP", "Hierarchical\nSingle-BWP")
PLOT_LABELS = {
    "mean_embb_rate_mbps": ("Average eMBB Throughput", "Throughput (Mbps)"),
    "mean_urllc_latency_ms": ("Average URLLC Latency", "Latency (ms)"),
    "sensing_success_prob_mean": ("Average Sensing Success Probability", "Success Probability"),
    "aoi_mean": ("Average Age of Information", "AoI (slots)"),
    "pos_error_mean_m": ("Average Position Error", "Mean Euclidean Error (m)"),
    "vel_error_mean_mps": ("Average Velocity Error", "Mean Euclidean Error (m/s)"),
    "pos_rmse_m": ("Position Estimation Error", "Position RMSE (m)"),
    "vel_rmse_mps": ("Velocity Estimation Error", "Velocity RMSE (m/s)"),
    "u_pos_mean": ("Average Position Uncertainty", "Covariance Trace (m²)"),
    "u_vel_mean": ("Average Velocity Uncertainty", "Covariance Trace (m²/s²)"),
    "energy_cost": ("Average Episode Transmission Energy", "Energy (J/frame)"),
    "switch_cost": ("Average Episode Switching Cost", "Switching Cost (per frame)"),
    "guardband_cost": ("Average Episode Guardband Cost", "Guardband Cost (per frame)"),
    "conditional_pcrb_pos": ("Average Conditional Position PCRB", "Position PCRB (m²)"),
    "conditional_pcrb_vel": ("Average Conditional Velocity PCRB", "Velocity PCRB (m²/s²)"),
    "vel_nees_mean": ("Average Velocity NEES", "NEES"),
    "nis_normalized_mean": ("Normalized Innovation Squared", "NIS / DOF"),
    "vel_cov_trace_mean_m2ps2": ("Average Velocity Covariance Trace", "Covariance Trace (m²/s²)"),
    "vel_uncertainty_std_mean_mps": ("Average Velocity Uncertainty Scale", "Standard Deviation (m/s)"),
    "qos_eMBB_rate": ("Average eMBB QoS Satisfaction Rate", "QoS Satisfaction Rate"),
    "qos_URLLC_rate": ("Average URLLC QoS Satisfaction Rate", "QoS Satisfaction Rate"),
    "qos_satisfaction_rate": ("Average Overall QoS Satisfaction Rate", "QoS Satisfaction Rate"),
    "terminal_failure": ("Episode Termination Rate", "Termination Rate"),
    "episode_length": ("Average Episode Length", "Steps"),
    "sensing_detected_pairs": ("Average Sensing Detections", "Detected BS–Target Pairs per Step"),
    "sensing_targets_detected": ("Average Detected Targets", "Detected Targets per Step"),
}


def evaluate(config, method, agent, seeds, steps):
    """Frozen deterministic policies; metrics include duration and terminal failures.

    PHY time series share scenario/channel seeds and keyed measurement streams.
    Covariance references are conditional on each policy's actual observations.
    """
    env = (
        PPOISACEnv(config)
        if method == "mappo"
        else HierISACEnv(config, bwp_mode=method != "hierarchical_single_bwp")
    )
    env.max_steps = steps
    rows = []
    for seed in seeds:
        local, state = env.reset(seed=seed)
        reference = TrackingReference(env)
        totals = {name: 0.0 for name in METRICS}
        sq_sums = {name: 0.0 for name in RMSE_INPUTS}
        tracking_count = 0
        nis_sum = nis_dof_sum = 0.0
        nees_weighted_sum = nees_count = 0.0
        terminated = False
        completed_packets, latency_sum = 0, 0.0
        for step in range(steps):
            if method == "mappo":
                action = agent.select_action(local, state, deterministic=True)[0]
            else:
                sac, dqn = agent
                if env._frame_steps is None:
                    raw = sac.select_action(env.get_sac_state(), deterministic=True)
                    length = min(
                        config["system_parameters"]["simulation"][
                            "num_subframes_per_frame"
                        ],
                        steps - step,
                    )
                    env.begin_frame(
                        sac_ratios(
                            raw, env.BWP_slice.shape, method.endswith("single_bwp")
                        ),
                        num_subframes=length,
                    )
                action = dqn.select_action(
                    env.get_dqn_state(),
                    budget=env.budget,
                    bwp_mode=not method.endswith("single_bwp"),
                    deterministic=True,
                )
            local, state, _, terminated, truncated, info = env.step(action)
            reference.update(env)
            p, v = reference.pcrb.get_uncer()
            info.update(
                conditional_pcrb_pos=float(np.mean(p)),
                conditional_pcrb_vel=float(np.mean(v)),
            )
            completed_packets += info["urllc_completed_packets"]
            latency_sum += info["urllc_completed_latency_sum_ms"]
            tracking_count += int(info["tracking_error_count"])
            for name, source in RMSE_INPUTS.items():
                sq_sums[name] += float(info[source])
            nis_sum += float(info["nis_sum"])
            nis_dof_sum += float(info["nis_dof_sum"])
            if np.isfinite(info["vel_nees_mean"]):
                valid = int(info["vel_nees_valid_count"])
                nees_weighted_sum += float(info["vel_nees_mean"]) * valid
                nees_count += valid
            for name in METRICS[:-2]:
                if name not in ("mean_urllc_latency_ms", "pos_rmse_m", "vel_rmse_mps",
                                "nis_normalized_mean", "vel_nees_mean"):
                    totals[name] += float(info[name])
            if terminated or truncated:
                break
        length = step + 1
        row = {
            name: (total if name in EPISODE_TOTALS else total / length)
            for name, total in totals.items()
            if name not in ("episode_length", "terminal_failure")
        }
        row.update({name: (float(np.sqrt(total / tracking_count)) if tracking_count else None)
                    for name, total in sq_sums.items()})
        row["nis_normalized_mean"] = nis_sum / nis_dof_sum if nis_dof_sum else None
        row["vel_nees_mean"] = nees_weighted_sum / nees_count if nees_count else None
        row.update(
            episode_length=length,
            terminal_failure=float(terminated),
            eval_seed=seed,
            mean_urllc_latency_ms=latency_sum / completed_packets
            if completed_packets
            else None,
            urllc_completed_packets=completed_packets,
            urllc_completed_latency_sum_ms=latency_sum,
            tracking_error_count=tracking_count,
            pos_error_sq_sum_m2=sq_sums["pos_rmse_m"],
            vel_error_sq_sum_m2ps2=sq_sums["vel_rmse_mps"],
        )
        rows.append(row)
    return rows


def summarize(records):
    """CI replicates are independent training seeds, after averaging eval seeds."""
    summary = {}
    for method in METHODS:
        selected = [row for row in records if row["method"] == method]
        seeds = sorted({row["train_seed"] for row in selected})
        summary[method] = {}
        for metric in METRICS:
            seed_means = []
            for seed in seeds:
                rows = [row for row in selected if row["train_seed"] == seed]
                if metric == "mean_urllc_latency_ms":
                    packets = sum(row["urllc_completed_packets"] for row in rows)
                    if packets:
                        seed_means.append(sum(row["urllc_completed_latency_sum_ms"]
                                              for row in rows) / packets)
                elif metric in RMSE_INPUTS:
                    count = sum(row["tracking_error_count"] for row in rows)
                    if count:
                        sq = sum(row[RMSE_INPUTS[metric]] for row in rows)
                        seed_means.append(float(np.sqrt(sq / count)))
                else:
                    observations = [row[metric] for row in rows
                                    if row[metric] is not None and np.isfinite(row[metric])]
                    if observations:
                        seed_means.append(float(np.mean(observations)))
            values = np.asarray(seed_means, dtype=float)
            mean = float(values.mean()) if len(values) else None
            interval = None
            if len(values) > 1:
                half = float(
                    student_t.ppf(0.975, len(values) - 1)
                    * values.std(ddof=1)
                    / np.sqrt(len(values))
                )
                interval = [mean - half, mean + half]
            summary[method][metric] = {
                "mean": mean,
                "ci95": interval,
                "training_seeds": len(values),
                "training_seeds_total": len(seeds),
            }
    return summary


def run_comparison(config, *, episodes, steps, seeds, eval_seeds, output_dir):
    if (
        not seeds
        or not eval_seeds
        or len(set(seeds)) != len(seeds)
        or len(set(eval_seeds)) != len(eval_seeds)
    ):
        raise ValueError("Provide non-empty unique training and evaluation seeds")
    if set(seeds) & set(eval_seeds):
        raise ValueError("Evaluation seeds must be held out from training seeds")
    if any(
        isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**32
        for v in (*seeds, *eval_seeds)
    ):
        raise ValueError("Seeds must be integers in [0,2**32)")
    if episodes <= 0 or steps <= 0:
        raise ValueError("episodes and steps must be positive")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Comparison output directory is not empty; choose a new directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    base = copy.deepcopy(config)
    base["comparison_seeds"] = dict(training=list(seeds), evaluation=list(eval_seeds))
    base["system_parameters"]["simulation"]["num_slots_per_episode"] = steps
    base["mappo_parameters"]["training"].update(
        total_episodes=episodes, episode_length=steps, total_steps=episodes * steps
    )
    hier = base["hierarchical_parameters"]
    hier.get("training", hier["timescale"]).update(
        total_episodes=episodes, episode_length=steps, total_steps=episodes * steps
    )
    records = []
    for seed in seeds:
        for method in METHODS:
            cfg = copy.deepcopy(base)
            cfg["mappo_parameters"]["training"]["seed"] = seed
            cfg["hierarchical_parameters"].get(
                "training", cfg["hierarchical_parameters"]["timescale"]
            )["seed"] = seed
            run_dir = output / f"seed_{seed}" / method
            if method == "mappo":
                trainer = MAPPOTrainer(cfg, output_dir=run_dir)
                training_history = trainer.run()
                agents = trainer.agent
                updates = {
                    "ppo_rollout_updates": sum(
                        "policy_loss" in ep for ep in training_history
                    )
                }
            else:
                trainer = HierarchicalISACTrainer(
                    cfg,
                    output_dir=run_dir,
                    single_bwp_mode=method.endswith("single_bwp"),
                )
                training_history = trainer.run()
                agents = (trainer.sac_agent, trainer.dqn_agent)
                updates = dict(
                    sac_actor=sum(
                        ep["episode_sac_actor_updates"] for ep in training_history
                    ),
                    sac_critic=trainer.sac_agent.update_step,
                    dqn=trainer.dqn_agent.update_step,
                )
            for row in evaluate(cfg, method, agents, eval_seeds, steps):
                records.append(
                    dict(
                        row,
                        method=method,
                        train_seed=seed,
                        training_steps=training_history[-1]["global_step"],
                        training_updates=updates,
                    )
                )
    summary = summarize(records)
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    result = dict(
        config=base,
        commit=revision,
        dirty=dirty,
        torch_version=torch.__version__,
        training_seeds=seeds,
        evaluation_seeds=eval_seeds,
        records=records,
        summary=summary,
        ci_unit="independent training seed, averaged over evaluation seeds",
        metrics_note="Step means except episode-total energy/switch/guardband, pooled RMSE and NIS; interpret with terminal_failure and episode_length",
        reference="Conditional covariance recursion per allocation policy; not a common optimal policy",
    )
    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    render_summary(summary, output)
    return result


def render_summary(summary, output):
    """One figure per metric; confidence intervals only across independent training seeds."""
    import matplotlib.pyplot as plt
    output = Path(output)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 17,
                         "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11})
    for metric in METRICS:
        values = [summary[name][metric]["mean"] for name in METHODS]
        if any(value is None for value in values):
            continue
        intervals = [summary[name][metric]["ci95"] for name in METHODS]
        errors = [0.0 if ci is None else (ci[1] - ci[0]) / 2 for ci in intervals]
        fig, ax = plt.subplots(figsize=(8, 5.33), dpi=160)
        ax.bar(range(3), values, color="#1f77b4", width=.7,
               yerr=errors if all(ci is not None for ci in intervals) else None,
               capsize=4, zorder=3)
        ax.set_xticks(range(3), METHOD_LABELS)
        title, ylabel = PLOT_LABELS.get(metric, (metric.replace("_", " ").title(), metric))
        ax.set_title(title, pad=14)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle=":", alpha=.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(output / f"compare_{metric}.png", dpi=160)
        plt.close(fig)

    # Grouped communication QoS comparison.
    qos = ("qos_eMBB_rate", "qos_URLLC_rate", "qos_satisfaction_rate")
    if all(all(summary[method][key]["mean"] is not None for key in qos) for method in METHODS):
        fig, ax = plt.subplots(figsize=(8, 5.33), dpi=160)
        x = np.arange(len(METHODS))
        for j, (key, label, color) in enumerate(zip(qos, ("eMBB QoS", "URLLC QoS", "Overall QoS"),
                                                    ("#1f77b4", "#ff7f0e", "#2ca02c"))):
            means = [summary[m][key]["mean"] for m in METHODS]
            ci = [summary[m][key]["ci95"] for m in METHODS]
            errors = [0 if c is None else (c[1] - c[0])/2 for c in ci]
            ax.bar(x + (j - 1) * .23, means, .23, label=label, color=color,
                   yerr=errors if all(c is not None for c in ci) else None,
                   capsize=3, zorder=3)
        ax.set_xticks(x, METHOD_LABELS)
        ax.set_title("Average Communication QoS Satisfaction")
        ax.set_ylabel("QoS Satisfaction Rate")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, ncol=3, loc="lower center",
                  bbox_to_anchor=(.5, 1.01), fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(output / "compare_qos_grouped.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train and evaluate MAPPO, hierarchical multi/single BWP"
    )
    parser.add_argument("--config-dir", type=Path, default=root / "config")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-length", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[1042, 1043])
    parser.add_argument(
        "--output-dir", type=Path, default=root / "results" / "comparison"
    )
    args = parser.parse_args(argv)
    config = ProjectConfig.from_directory(args.config_dir, mode="hierarchical").data
    run_comparison(
        config,
        episodes=args.episodes,
        steps=args.episode_length,
        seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        output_dir=args.output_dir,
    )
