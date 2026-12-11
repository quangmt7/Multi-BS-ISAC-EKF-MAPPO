"""Train and evaluate the three allocation methods on paired scenario seeds."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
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
from ppo.utils.checkpoint_manager import CheckpointManager
from ppo.utils.result_artifacts import ResultArtifacts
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
    "episode_length",
    "terminal_failure",
)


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
            for name in METRICS[:-2]:
                if name != "mean_urllc_latency_ms":
                    totals[name] += float(info[name])
            if terminated or truncated:
                break
        length = step + 1
        row = {
            name: total / length
            for name, total in totals.items()
            if name not in ("episode_length", "terminal_failure")
        }
        row.update(
            episode_length=length,
            terminal_failure=float(terminated),
            eval_seed=seed,
            mean_urllc_latency_ms=latency_sum / completed_packets
            if completed_packets
            else None,
            urllc_completed_packets=completed_packets,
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
                observations = [
                    row[metric]
                    for row in selected
                    if row["train_seed"] == seed and row[metric] is not None
                ]
                if observations:
                    if metric == "mean_urllc_latency_ms":
                        finished = [
                            row
                            for row in selected
                            if row["train_seed"] == seed and row[metric] is not None
                        ]
                        packets = sum(
                            row["urllc_completed_packets"] for row in finished
                        )
                        seed_means.append(
                            sum(
                                row[metric] * row["urllc_completed_packets"]
                                for row in finished
                            )
                            / packets
                        )
                    else:
                        seed_means.append(np.mean(observations))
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


def _latest_checkpoint(run_dir, method):
    directory = run_dir / "checkpoints" / method
    files = directory.glob("episode_*.pt")
    return max(
        (path for path in files if path.stem[8:].isdigit()),
        key=lambda path: int(path.stem[8:]),
        default=None,
    )


def _train_method(cfg, method, run_dir, resume):
    checkpoint = _latest_checkpoint(run_dir, method) if resume else None
    metrics = ResultArtifacts(run_dir, method).metrics_path
    if resume and checkpoint is None and metrics.exists():
        # An interruption before the first checkpoint requires a fresh run.
        backup = metrics.with_suffix(".interrupted.jsonl")
        index = 1
        while backup.exists():
            backup = metrics.with_suffix(f".interrupted-{index}.jsonl")
            index += 1
        metrics.rename(backup)
        print(f"{method}: no checkpoint, restarting. Previous log: {backup}", flush=True)
    print(f"{method}: starting from {checkpoint or 'scratch'}", flush=True)
    if method == "mappo":
        trainer = MAPPOTrainer(cfg, output_dir=run_dir, resume_from=checkpoint)
    else:
        trainer = HierarchicalISACTrainer(
            cfg, output_dir=run_dir, resume_from=checkpoint,
            single_bwp_mode=method.endswith("single_bwp"),
        )
    trainer.run()


def _load_policy(cfg, method, run_dir, seed):
    checkpoint = _latest_checkpoint(run_dir, method)
    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint for {method} in {run_dir}")
    single = method.endswith("single_bwp")
    if method == "mappo":
        trainer = MAPPOTrainer(cfg, output_dir=run_dir)
        env = PPOISACEnv(cfg)
        dims = trainer.contract.observation_dimensions(*env.reset(seed=seed))
        trainer._create_missing_agent_components(*dims)
        agents = trainer.agent
        manager = CheckpointManager(cfg, ppo_agent=agents)
    else:
        trainer = HierarchicalISACTrainer(cfg, output_dir=run_dir, single_bwp_mode=single)
        env = HierISACEnv(cfg, bwp_mode=not single)
        local_dim, _ = trainer.contract.observation_dimensions(*env.reset(seed=seed))
        trainer._create_missing_agent_components(env.sac_state_dim, local_dim)
        agents = (trainer.sac_agent, trainer.dqn_agent)
        manager = CheckpointManager(cfg, sac_agent=agents[0], dqn_agent=agents[1])

    episodes_done, steps_done = manager.load(checkpoint, policy_only=True)
    budget = cfg["mappo_parameters"]["training"]["total_steps"]
    if steps_done != budget:
        raise ValueError(f"{checkpoint}: {steps_done}/{budget} steps. Resume training first.")
    if method == "mappo":
        trainer.contract.finite_agent_parameters(agents)
    else:
        trainer.contract.finite_hier_parameters(*agents)
    return agents, episodes_done, steps_done


def _training_updates(method, run_dir, episodes_done):
    path = ResultArtifacts(run_dir, method).metrics_path
    if not path.is_file():
        return None
    try:
        history = ResultArtifacts._read_metrics(path, strict=True)
    except ValueError as exc:
        print(f"Update counts unavailable: {exc}")
        return None
    if len(history) != episodes_done or any(
        row["episode"] != i for i, row in enumerate(history, 1)
    ):
        return None
    if method == "mappo":
        return {"ppo_rollout_updates": sum("policy_loss" in row for row in history)}
    return dict(
        sac_actor=sum(row["episode_sac_actor_updates"] for row in history),
        sac_critic=history[-1]["sac_updates"],
        dqn=history[-1]["dqn_updates"],
    )


def run_comparison(config, *, episodes, steps, seeds, eval_seeds, output_dir,
                   parallel=False, resume=False, eval_only=False):
    if resume and eval_only:
        raise ValueError("Choose either resume or evaluation only")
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
    output = Path(output_dir).resolve()
    if not (resume or eval_only) and output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "Comparison output directory is not empty; choose a new directory"
        )
    base = copy.deepcopy(config)
    base["comparison_seeds"] = dict(training=list(seeds), evaluation=list(eval_seeds))
    base["system_parameters"]["simulation"]["num_slots_per_episode"] = steps
    base["mappo_parameters"]["training"].update(
        total_episodes=episodes, episode_length=steps, total_steps=episodes * steps
    )
    hier = base["hierarchical_parameters"]
    schedule = hier.get("training", hier["timescale"])
    schedule.update(
        total_episodes=episodes, episode_length=steps, total_steps=episodes * steps
    )
    if parallel and not (resume or eval_only):
        base["mappo_parameters"]["training"]["save_interval"] = schedule["save_interval"]
    plan = output / "training_config.json"
    if resume or eval_only:
        if not plan.is_file():
            raise FileNotFoundError(f"Missing comparison configuration: {plan}")
        saved = json.loads(plan.read_text(encoding="utf-8"))
        if CheckpointManager._learning_config(saved) != CheckpointManager._learning_config(base):
            raise ValueError("Comparison settings differ from the original run")
    else:
        output.mkdir(parents=True, exist_ok=True)
        with plan.open("x", encoding="utf-8") as stream:
            json.dump(base, stream, indent=2, allow_nan=False)

    records = []
    for seed in seeds:
        cfg = copy.deepcopy(base)
        cfg["mappo_parameters"]["training"]["seed"] = seed
        hier = cfg["hierarchical_parameters"]
        hier.get("training", hier["timescale"])["seed"] = seed
        runs = [(method, output / f"seed_{seed}" / method) for method in METHODS]
        if parallel and not eval_only:
            # Spawn keeps CUDA contexts and each trainer's RNG state independent.
            with ProcessPoolExecutor(max_workers=len(METHODS), mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(_train_method, cfg, method, path, resume)
                        for method, path in runs]
                for job in jobs:
                    job.result()
        elif not eval_only:
            for method, path in runs:
                _train_method(cfg, method, path, resume)

        for method, run_dir in runs:
            agents, episodes_done, steps_done = _load_policy(cfg, method, run_dir, seed)
            updates = _training_updates(method, run_dir, episodes_done)
            for row in evaluate(cfg, method, agents, eval_seeds, steps):
                records.append(dict(
                    row, method=method, train_seed=seed,
                    training_steps=steps_done, training_updates=updates,
                ))
            del agents
    summary = summarize(records)
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.PIPE
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.PIPE
        ).strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision, dirty = None, None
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
        metrics_note="Step means over observed episode duration; interpret with terminal_failure and episode_length",
        reference="Conditional covariance recursion per allocation policy; not a common optimal policy",
    )
    result_path = output / "comparison.json"
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(result_path)
    render_summary(summary, output)
    return result


def render_summary(summary, output):
    import matplotlib.pyplot as plt

    for metric in (
        "qos_eMBB_rate",
        "qos_URLLC_rate",
        "pos_error_mean_m",
        "aoi_mean",
        "energy_cost",
        "terminal_failure",
    ):
        values = [summary[name][metric]["mean"] for name in METHODS]
        errors = [
            0.0
            if summary[name][metric]["ci95"] is None
            else (summary[name][metric]["ci95"][1] - summary[name][metric]["ci95"][0])
            / 2
            for name in METHODS
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(METHODS, values, yerr=errors, capsize=4)
        ax.set(ylabel=metric, title=f"Held-out evaluation: {metric}")
        fig.tight_layout()
        fig.savefig(Path(output) / f"compare_{metric}.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train and evaluate MAPPO, hierarchical multi/single BWP"
    )
    parser.add_argument("--config-dir", type=Path, default=root / "config")
    parser.add_argument("--parallel", action="store_true",
                        help="Train the three methods concurrently, then evaluate checkpoints")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue the comparison in --output-dir")
    mode.add_argument("--eval-only", action="store_true", help="Evaluate completed comparison checkpoints")
    parser.add_argument("--episodes", type=int,
                        help="Budget in episodes (parallel: hierarchical config, serial: 1)")
    parser.add_argument("--episode-length", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--eval-seeds", type=int, nargs="+")
    parser.add_argument(
        "--output-dir", type=Path, default=root / "results" / "comparison"
    )
    args = parser.parse_args(argv)
    if args.resume or args.eval_only:
        plan = args.output_dir / "training_config.json"
        if not plan.is_file():
            parser.error(f"Expected a comparison run containing {plan}")
        config = json.loads(plan.read_text(encoding="utf-8"))
        seeds = config["comparison_seeds"]["training"]
        eval_seeds = config["comparison_seeds"]["evaluation"]
    else:
        config = ProjectConfig.from_directory(args.config_dir, mode="hierarchical").data
        seeds, eval_seeds = [42], [1042, 1043]
    hier = config["hierarchical_parameters"]
    schedule = hier.get("training", hier["timescale"])
    episodes = args.episodes
    if episodes is None:
        episodes = schedule["total_episodes"] if args.parallel or args.resume or args.eval_only else 1
    device = "cuda" if schedule["device"] == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, PRBs: {config['system_parameters']['nPrb']}, episodes: {episodes}", flush=True)
    run_comparison(
        config,
        episodes=episodes,
        steps=schedule["episode_length"] if args.episode_length is None else args.episode_length,
        seeds=seeds if args.seeds is None else args.seeds,
        eval_seeds=eval_seeds if args.eval_seeds is None else args.eval_seeds,
        output_dir=args.output_dir,
        parallel=args.parallel,
        resume=args.resume,
        eval_only=args.eval_only,
    )


if __name__ == "__main__":
    main()
