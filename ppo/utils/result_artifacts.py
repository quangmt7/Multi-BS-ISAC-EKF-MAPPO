"""Create training figures from recorded episode metrics."""

from __future__ import annotations

import codecs
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class ResultArtifacts:
    """Manage metric and figure locations for one training output directory.

    Argument:
        (output_dir) (str | Path): Directory containing training results.
        (run_name) (str | None): Optional run identifier used to scope metrics
            and figures without colliding with the default MAPPO paths.

    Return:
        (None).
    """

    def __init__(self, output_dir: str | Path, run_name: str | None = None):
        """Store the output paths without changing existing results.

        Argument:
            (output_dir) (str | Path): Directory containing training results.
            (run_name) (str | None): Optional run identifier. When ``None``,
                uses ``metrics/metrics.jsonl`` and ``figures/``.

        Return:
            (None).
        """

        if run_name is not None:
            if not isinstance(run_name, str) or not run_name.strip():
                raise ValueError("run_name must be a non-empty string when provided")
            cleaned = run_name.strip()
            if "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
                raise ValueError(f"Invalid run_name: {run_name!r}")
            run_name = cleaned

        self.output_dir = Path(output_dir)
        self.run_name = run_name
        if self.run_name is None:
            self.metrics_path = self.output_dir / "metrics" / "metrics.jsonl"
            self.figures_dir = self.output_dir / "figures"
        else:
            self.metrics_path = self.output_dir / "metrics" / f"{self.run_name}.jsonl"
            self.figures_dir = self.output_dir / "figures" / self.run_name

    def prepare_metrics(self, *, resume: bool) -> Path:
        """Ensure the metrics directory exists and return the metrics log path.

        Argument:
            (resume) (bool): Whether training resumes from a checkpoint.

        Return:
            (metrics_path) (Path): Metric log inside the metrics directory.
        """

        if not resume and self.metrics_path.exists():
            raise FileExistsError(f"Metrics already exist: {self.metrics_path}; choose a new output directory or resume")
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        return self.metrics_path

    def render_existing(self) -> list[Path]:
        """Generate figures from an existing completed training run.

        Argument:
            (None).

        Return:
            (figure_paths) (list[Path]): Written PNG figure paths.
        """

        if not self.metrics_path.is_file():
            raise FileNotFoundError(
                f"No training metrics found at {self.metrics_path}"
            )
        return self.render(self.metrics_path)

    def render(self, metrics_path: str | Path, *, records=None) -> list[Path]:
        """Plot each recorded metric in its own single-axis figure.

        Argument:
            (metrics_path) (str | Path): JSON Lines episode metrics file.

        Return:
            (figure_paths) (list[Path]): Written PNG figure paths.
        """

        if records is None:
            records = self._read_metrics(Path(metrics_path))
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        output_paths: list[Path] = []

        curve = self._series(records, "episode_return")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(*curve, color="#94a3b8", linewidth=0.8, label="Episode return")
        if len(curve[1]) >= 2:
            window = min(10, len(curve[1]))
            smoothed = np.convolve(curve[1], np.ones(window) / window, mode="valid")
            ax.plot(curve[0][window - 1 :], smoothed, color="#2563eb",
                    linewidth=2, label=f"Moving mean ({window} episodes)")
        ax.set(title="Training return", xlabel="Episode", ylabel="Return")
        ax.legend()
        output_paths.append(self._save(fig, "training_curve.png"))

        metric_figures = (
            ("comm_rate_mean_mbps", "Mean UE rate (Mbps)", "comm_rate.png"),
            ("mean_embb_rate_mbps", "Mean eMBB rate (Mbps)", "comm_embb_rate.png"),
            ("qos_satisfaction_rate", "QoS satisfaction rate", "comm_qos_satisfaction.png"),
            ("qos_eMBB_rate", "eMBB QoS satisfaction rate", "comm_qos_embb.png"),
            ("qos_URLLC_rate", "URLLC QoS satisfaction rate", "comm_qos_urllc.png"),
            ("mean_urllc_latency_ms", "Mean completed URLLC packet latency (ms)", "comm_urllc_latency.png"),
            ("mean_urllc_packet_age_ms", "Mean URLLC packet age (ms)", "comm_urllc_packet_age.png"),
            ("sensing_success_prob_mean", "Mean sensing success probability", "sensing_success_prob.png"),
            ("aoi_mean", "Mean age of information (slots)", "sensing_aoi.png"),
            ("pos_error_mean_m", "Mean position error (m)", "sensing_pos_error.png"),
            ("vel_error_mean_mps", "Mean velocity error (m/s)", "sensing_vel_error.png"),
            ("u_pos_mean", "Mean EKF position uncertainty (m^2)", "sensing_pos_uncertainty.png"),
            ("u_vel_mean", "Mean EKF velocity uncertainty (m^2/s^2)", "sensing_vel_uncertainty.png"),
            ("energy_cost", "BWP energy cost (J)", "bwp_energy_cost.png"),
            ("switch_cost", "BWP switching cost", "bwp_switch_cost.png"),
            ("guardband_cost", "BWP guardband cost", "bwp_guardband_cost.png"),
            ("r_aoi", "AoI reward component", "reward_aoi.png"),
            ("r_uncertainty", "Uncertainty reward component", "reward_uncertainty.png"),
            ("r_cost", "BWP cost reward component", "reward_cost.png"),
            ("r_comm", "Communication service reward component", "reward_comm.png"),
            ("r_penalty", "Reward penalty", "reward_penalty.png"),
            ("policy_loss", "Policy loss", "ppo_policy_loss.png"),
            ("critic_loss", "Critic loss", "ppo_critic_loss.png"),
            ("entropy", "Policy entropy", "ppo_entropy.png"),
            ("sac_actor_loss", "SAC actor loss", "sac_actor_loss.png"),
            ("sac_critic_loss", "SAC critic loss", "sac_critic_loss.png"),
            ("sac_alpha", "SAC entropy temperature (alpha)", "sac_alpha.png"),
            ("dqn_loss", "DQN loss", "dqn_loss.png"),
            ("dqn_epsilon", "DQN exploration epsilon", "dqn_epsilon.png"),
            ("mean_sac_reward", "Mean SAC frame reward", "sac_frame_reward.png"),
            ("mean_dqn_reward", "Mean DQN subframe reward", "dqn_subframe_reward.png"),
        )
        for key, label, filename in metric_figures:
            if len(self._series(records, key)[0]):
                output_paths.append(self._metric_figure(records, key, label, filename))
        return output_paths

    @staticmethod
    def _read_metrics(path: Path, *, strict=False, through_episode=None) -> list[dict[str, Any]]:
        """Read valid rows for figures, or require intact rows for resuming.

        Argument:
            (path) (Path): JSON Lines metrics path.
            (strict): Fail on malformed records instead of warning.
            (through_episode): Stop at this checkpoint, ignoring any later writes.

        Return:
            (records) (list[dict[str, Any]]): Episode metric mappings.
        """

        records: list[dict[str, Any]] = []
        with path.open("rb") as source:
            prefix = source.read(2)
        encoding = "utf-16" if prefix in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
        invalid_lines = []
        with path.open("r", encoding=encoding, errors="surrogateescape") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    if not line.isascii():
                        line.encode("utf-8")
                    record = json.loads(line)
                    episode = record.get("episode") if isinstance(record, dict) else None
                    if isinstance(episode, bool) or not isinstance(episode, int) or episode < 0:
                        raise ValueError("Expected a non-negative integer episode")
                except ValueError as exc:
                    if strict:
                        raise ValueError(f"Invalid metrics at {path}:{line_number}: {exc}") from exc
                    invalid_lines.append(line_number)
                    continue
                if through_episode is not None and episode > through_episode:
                    break
                records.append(record)
                if episode == through_episode:
                    break
        if invalid_lines:
            warnings.warn(
                f"{path}: skipped {len(invalid_lines)} invalid metrics lines "
                f"(first at line {invalid_lines[0]}). Figures use valid records only.",
                RuntimeWarning,
            )
        if not records:
            raise ValueError(f"No valid episode metrics found in {path}")
        return records

    @staticmethod
    def _series(records: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
        """Extract finite scalar values and their episode numbers.

        Argument:
            (records) (list[dict[str, Any]]): Episode metric mappings.
            (key) (str): Metric name to extract.

        Return:
            (series) (tuple[np.ndarray, np.ndarray]): Episodes and values.
        """

        points = []
        for record in records:
            value = record.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                points.append((record["episode"], float(value)))
        if not points:
            return np.array([], dtype=int), np.array([], dtype=float)
        return np.asarray(points, dtype=float).T

    def _metric_figure(
        self, records: list[dict[str, Any]], key: str, label: str, filename: str,
    ) -> Path:
        """Draw one metric on one axis for use in reports and slides.

        Argument:
            (records) (list[dict[str, Any]]): Episode metric mappings.
            (key) (str): Metric name to extract.
            (label) (str): Figure title and vertical-axis label, including units.
            (filename) (str): PNG filename.

        Return:
            (path) (Path): Written PNG path.
        """

        episodes, values = self._series(records, key)
        xlabel = "Episode"
        if key in ("u_pos_mean", "u_vel_mean"):
            # Episode means are sampled at common elapsed physical-frame boundaries.
            points = [(r["global_step"] / r.get("subframes_per_frame", 10), float(r[key])) for r in records
                      if r.get("global_step", 0) > 0 and r["global_step"] % (40 * r.get("subframes_per_frame", 10)) == 0
                      and isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
            episodes = np.asarray([x for x, _ in points])
            values = np.asarray([y for _, y in points])
            xlabel = "Physical frame (episode mean, every 40 frames)"
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(episodes, values, color="#2563eb", linewidth=1.2)
        if not len(episodes):
            ax.text(0.5, 0.5, "No samples at the requested interval", ha="center", transform=ax.transAxes)
        ax.set(title=label, xlabel=xlabel, ylabel=label)
        ax.grid(alpha=0.2)
        return self._save(fig, filename)

    def _save(self, fig: Any, filename: str) -> Path:
        """Write and close one figure.

        Argument:
            (fig) (matplotlib.figure.Figure): Figure to write.
            (filename) (str): Filename under the figures directory.

        Return:
            (path) (Path): Written PNG path.
        """

        path = self.figures_dir / filename
        try:
            fig.tight_layout()
            fig.savefig(path, dpi=160)
        finally:
            plt.close(fig)
        return path
