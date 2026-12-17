from .env import BaseISACEnv
import numpy as np

class HierISACEnv(BaseISACEnv):
    def _local_cost_weight(self):
        """Use DQN gamma for per-step local rewards, not MAPPO gamma."""
        return self.config["hierarchical_parameters"]["reward_weights"]["dqn"]["gamma"]

    def _reward_components(self, aoi, u_pos, u_vel, normalized_cost, service_ratios,
                           prob_suc, *, frame=False):
        settings = self.config["hierarchical_parameters"]["reward_weights"]
        selected = settings["sac" if frame else "dqn"]
        weights = [selected[name] for name in ("alpha", "beta", "gamma", "lambda_qos")]
        shaping = self.reward_k if frame else [selected[name] for name in ("k1", "k2", "k3")]
        return super()._reward_components(
            aoi, u_pos, u_vel, normalized_cost, service_ratios, prob_suc,
            frame=frame, weights=weights, shaping=shaping)

    def reset(self, seed=None):
        result = super().reset(seed)
        self._frame_steps = None
        self._uses_frames = False
        self.last_frame_summary = None
        self._frame_ue_counts = self.ue_mask.sum(axis=1)
        return result

    def begin_frame(self, ratios, num_subframes=None):
        """Apportion each BWP by largest remainder; hold integer caps for the frame.

        ratios: [B,W,total_slices], sensing before communication. Frame length defaults to
        simulation.num_subframes_per_frame; no episode or dynamics reset.
        """
        if not self._has_reset:
            raise RuntimeError("reset before begin_frame")
        if self._frame_steps is not None:
            raise RuntimeError("finish the active frame before replacing its quota")
        if num_subframes is None:
            num_subframes = self.config["system_parameters"]["simulation"]["num_subframes_per_frame"]
        if isinstance(num_subframes, bool) or not isinstance(num_subframes, (int, np.integer)) or num_subframes <= 0:
            raise ValueError("num_subframes must be a positive integer")
        quota, self.frame_ratios = self.apportion_budget(ratios)
        #print(quota)
        self.set_budget(quota)
        self._frame_length = int(num_subframes)
        self._uses_frames = True
        self._frame_steps = 0
        self._frame_cost = np.zeros_like(self.cost_max)
        self._frame_aoi = np.zeros(self.num_targets)
        self._frame_u_pos = np.zeros(self.num_targets)
        self._frame_u_vel = np.zeros(self.num_targets)
        self._frame_prob_suc = np.zeros(self.num_targets)
        self._frame_service = np.zeros(self.num_comm_slices)
        self.last_frame_summary = None
        return quota.copy()

    def apportion_budget(self, ratios):
        """Return integer quotas and normalized ratios without starting a frame."""
        ratios = np.asarray(ratios, dtype=float)
        if ratios.shape != self.BWP_slice.shape or not np.isfinite(ratios).all() or np.any(ratios < 0):
            raise ValueError("SAC ratios must be finite non-negative [B,W,total_slices]")
        if not self.bwp_mode and np.any(np.count_nonzero(ratios, axis=1) > 1):
            raise ValueError("single-BWP SAC ratios must select at most one BWP per service")
        # Scale first to avoid overflow when summing large valid ratios.
        scale = ratios.max(axis=2, keepdims=True)
        scaled = np.divide(ratios, scale, out=np.zeros_like(ratios), where=scale > 0)
        total = scaled.sum(axis=2, keepdims=True)
        frame_ratios = np.divide(scaled, total, out=np.zeros_like(ratios), where=total > 0)
        ideal = frame_ratios * np.asarray(self.nPrb)[None, :, None]
        quota = np.floor(ideal).astype(np.int64)
        remaining = np.where(total[:, :, 0] > 0, np.asarray(self.nPrb)[None, :] - quota.sum(axis=2), 0)
        # Stable ties follow target/slice column order; zero-weight rows stay idle.
        order = np.argsort(-(ideal - quota), axis=2, kind="stable")
        rank = np.empty_like(order)
        ranks = np.broadcast_to(np.arange(order.shape[2]), order.shape)
        np.put_along_axis(rank, order, ranks, axis=2)
        quota += rank < remaining[:, :, None]
        return quota, frame_ratios

    def step(self, actions_prb):
        if getattr(self, "_uses_frames", False) and self._frame_steps is None:
            raise RuntimeError("begin_frame is required before the next hierarchical step")
        result = super().step(actions_prb)
        if self._frame_steps is None:
            return result
        self._frame_steps += 1
        self._frame_cost += self.cost_by_bs.sum(axis=0)
        self._frame_aoi += self.aoi
        # BaseISACEnv.step() has already computed these posterior summaries.
        self._frame_u_pos += self.last_u_pos
        self._frame_u_vel += self.last_u_vel
        self._frame_prob_suc += self.prob_suc
        counts = self._frame_ue_counts
        self._frame_service += np.divide(
            self.qos_served_ues.sum(axis=1), counts,
            out=np.zeros(self.num_comm_slices, dtype=float), where=counts > 0)
        info = result[-1]
        info["frame_complete"] = False
        if self._frame_steps == self._frame_length or result[3] or result[4]:
            info["frame_summary"] = self.end_frame()
            info["frame_complete"] = True
        return result

    def end_frame(self):
        """Finish a complete or partial frame using actual sampled subframe count."""
        if self._frame_steps is None or self._frame_steps == 0:
            raise RuntimeError("no sampled frame to finish")
        n = self._frame_steps
        cost = self._frame_cost / n
        aoi, up, uv = self._frame_aoi / n, self._frame_u_pos / n, self._frame_u_vel / n
        #print(np.mean(up), np.std(up), np.mean(uv), np.std(uv))
        aoi_slice = (aoi.reshape(self.target_shape).max(axis=1))
        up_slice = (up.reshape(self.target_shape).max(axis=1))
        uv_slice = (uv.reshape(self.target_shape).max(axis=1))
        prob_slice = ((self._frame_prob_suc / n).reshape(self.target_shape).mean(axis=1))
        delta = self._frame_service / n
        normalized_cost = np.divide(cost, self.cost_max, out=np.zeros_like(self.cost_max), where=self.cost_max > 0)
        reward, terms = self._reward_components(aoi_slice, up_slice, uv_slice, normalized_cost, delta, 
                                                prob_slice, frame=True)
        summary = dict(subframes=n, duration_seconds=n*self.slot_duration,
            cost_mean=cost.copy(), normalized_cost=normalized_cost.copy(),
            delta_E=delta[:self.num_embb].copy(), delta_U=delta[self.num_embb:].copy(),
            service_ratios=np.concatenate((delta[:self.num_embb], delta[self.num_embb:])),
            sensing_success_prob=self._frame_prob_suc / n,
            aoi_mean=aoi.copy(), u_pos_mean=up.copy(), u_vel_mean=uv.copy(),
            reward=reward, **terms)
        self.last_frame_summary = summary
        self._frame_steps = None
        self.set_budget(None)
        return summary

    def _get_global_state(self):
        return self._get_local_observations().ravel()

    @property
    def sac_state_dim(self):
        return int(self.num_embb + self.num_urllc + len(self.cost_max) + 3 * self.num_sensing_slices)

    def get_sac_state(self):
        """Frame state with mean AoI and uncertainty per sensing slice."""
        summary = getattr(self, "last_frame_summary", None)
        if summary is not None:
            delta_e = np.asarray(summary["delta_E"], dtype=np.float32)
            delta_u = np.asarray(summary["delta_U"], dtype=np.float32)
            norm_cost = np.asarray(summary["normalized_cost"], dtype=np.float32)
            aoi = np.asarray(summary["aoi_mean"], dtype=np.float32)
            u_pos = np.asarray(summary["u_pos_mean"], dtype=np.float32)
            u_vel = np.asarray(summary["u_vel_mean"], dtype=np.float32)
        else:
            delta_e = np.zeros(self.num_embb, dtype=np.float32)
            delta_u = np.zeros(self.num_urllc, dtype=np.float32)
            norm_cost = np.zeros(len(self.cost_max), dtype=np.float32)
            aoi = np.asarray(self.aoi, dtype=np.float32)
            u_pos, u_vel = self._get_uncertainty_summary()

        aoi = np.asarray(aoi).reshape(self.target_shape).max(axis=1)
        u_pos = np.asarray(u_pos).reshape(self.target_shape).max(axis=1)
        u_vel = np.asarray(u_vel).reshape(self.target_shape).max(axis=1)
        aoi_norm = np.clip(aoi / self.a_max, 0.0, 1.0).astype(np.float32)
        u_pos_norm = np.clip(u_pos / self.u_pos_max, 0.0, 1.0).astype(np.float32)
        u_vel_norm = np.clip(u_vel / self.u_vel_max, 0.0, 1.0).astype(np.float32)

        return np.concatenate([
            delta_e,
            delta_u,
            norm_cost,
            aoi_norm,
            u_pos_norm,
            u_vel_norm,
        ]).astype(np.float32)
