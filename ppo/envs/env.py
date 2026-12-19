"""Shared physical transition kernel for the PPO and hierarchical environments."""
from abc import ABC, abstractmethod

import numpy as np

from scenario.scenario import Scenario
from channel.channel import WirelessChannel
from communication.communication import CommunicationManager
from sensing.detection import Detection
from sensing.bs_measurement import BSMeasurement
from sensing.ekf import EKF
from ppo.utils.project_config import ProjectConfig
from ppo.utils.slice_layout import SliceLayout


class BaseISACEnv(ABC):
    """One step advances all BSs by slot_duration_ms, exactly once.

    Actions are integer destinations [B,W,Rmax] (padding must be idle), or
    [B,sum(nPrb)] in BWP order. 0=idle, 1..M=target, M+1..M+K=global UE.
    Scenario.ues defines the global UE order; padded UEs have no destination.
    pEach is configured in mW; internal power/energy use W/J.
    BWP_slice, budgets and SAC ratio columns store sensing slices before communication slices.
    cost_max, when supplied, contains GLOBAL per-step bounds in the order
    energy, switching, guardband.
    """

    def __init__(self, config: dict, cost_max=None, bwp_mode=True, mobility_scenario=None):
        ProjectConfig(config).validate()
        self.config = config
        self.bwp_mode = bool(bwp_mode)
        sys_config = config["system_parameters"]
        req_config = sys_config["requirements"]
        ekf_config = config["ekf_parameters"]
        mappo_cfg = config["mappo_parameters"]
        self.num_bs = sys_config["num_bs"]
        self.num_embb = sys_config["num_embb"]
        self.num_urllc = sys_config["num_urllc"]
        self.slice_layout = SliceLayout(sys_config)
        self.num_comm_slices = self.slice_layout.num_communication
        self.num_sensing_slices = self.slice_layout.num_sensing
        self.num_slices = self.slice_layout.num_slices
        self.num_ue_1embb = sys_config["num_ue_1embb"]
        self.num_ue_1urllc = sys_config["num_ue_1urllc"]
        self.target_shape = self.slice_layout.target_shape
        self.num_targets = self.slice_layout.num_targets
        self.num_ue = self.num_embb * self.num_ue_1embb + self.num_urllc * self.num_ue_1urllc
        self.bwp = list(sys_config["bwp"])
        self.nPrb = list(sys_config["nPrb"])
        self.max_prb = max(self.nPrb)
        self.total_prb = sum(self.nPrb)
        self.prb_mask = np.arange(self.max_prb)[None, :] < np.asarray(self.nPrb)[:, None]
        self.pEach = np.asarray(sys_config["pEach"], dtype=float) * 1e-3
        self.p_max = float(np.dot(self.nPrb, self.pEach))
        self.prbBW = float(sys_config["prbBW"])  # config kHz
        self.slot_duration = float(sys_config["slot_duration_ms"]) / 1000.
        self.max_steps = sys_config["simulation"]["num_slots_per_episode"]
        self.cost_switch_c = float(sys_config["cost_switch_c"])
        self.cost_switch_s = float(sys_config["cost_switch_s"])
        self.pa_efficiency = float(sys_config["pa_eff"])
        self.dt = float(sys_config["dt"])
        self.cost_gb = float(sys_config["cost_gb"])
        self.required_bits_urllc = float(sys_config["urllc_packet_size_bits"])
        self.r_min = float(req_config["min_ue_rate_mbps"])
        self.max_ue_delay = float(req_config["max_ue_delay"])  # ms, separate from geometry
        self.p_min_sensing = float(req_config["min_sensing_success_prob"])
        self.p_d_min = float(req_config["min_detection_prob"])
        self.p_fa = float(req_config["max_prob_false_alarm"])
        geometry = sys_config["scenario"]
        self.d_max = float(np.linalg.norm([geometry["area_size_x_m"],
                                          geometry["area_size_y_m"], geometry["area_size_z_m"]]))
        reward_cfg = mappo_cfg["reward_weights"]
        self.alpha = float(reward_cfg["alpha_aoi"])
        self.beta = float(reward_cfg["beta_uncertainty"])
        self.gamma = float(reward_cfg["gamma_power"])
        self.lambda_service = float(reward_cfg["lambda_service"])
        shaping = mappo_cfg["reward_shaping"]
        self.reward_k = np.array([shaping["k_aoi"], shaping["k_uncertainty"], shaping["k_service"]], dtype=float)
        if not np.isfinite([self.alpha, self.beta, self.gamma, self.lambda_service]).all() or min(self.alpha, self.beta, self.gamma, self.lambda_service) < 0:
            raise ValueError("reward weights must be finite and non-negative")
        if not np.isfinite(self.reward_k).all() or np.any(self.reward_k <= 0):
            raise ValueError("reward shaping coefficients must be positive")
        self.a_max = float(mappo_cfg["normalization"]["a_max"])
        self.u_pos_max = float(ekf_config["uncertainty_limits"]["u_pos_max"])
        self.u_vel_max = float(ekf_config["uncertainty_limits"]["u_vel_max"])
        if min(self.a_max, self.u_pos_max, self.u_vel_max, self.d_max,
               self.max_ue_delay, self.p_min_sensing) <= 0:
            raise ValueError("normalization scales and QoS thresholds must be positive")
        penalties = mappo_cfg["penalties"]
        self.c1_position = penalties["c1_position"]
        self.c2_velocity = penalties["c2_velocity"]
        self.c3_sensing = penalties["c3_sensing"]
        self.se_comm_scale = float(np.log2(1 + sys_config["sinr"]["gamma_c_min_linear"]))
        self.se_sens_scale = float(np.log2(1 + sys_config["sinr"]["gamma_s_min_linear"]))

        self.ekf_config = ekf_config
        resolved_mobility = (
            mobility_scenario
            if mobility_scenario is not None
            else geometry.get("mobility_scenario")
            or sys_config.get("ue_parameters", {}).get("mobility_scenario")
        )
        self.mobility_scenario = str(resolved_mobility).lower()
        self.scenario = Scenario(
            config, cfg_ekf=ekf_config, mobility_scenario=self.mobility_scenario
        )
        self.channel = WirelessChannel(config)
        # CommunicationManager's API aggregates all BSs; call it once per step.
        self.comm_managers = [CommunicationManager(config, b) for b in range(self.num_bs)]
        self.detection_list = [Detection(self.p_fa) for _ in range(self.num_bs)]
        self.measurement_list = [BSMeasurement(b, ekf_config, seed=sys_config["simulation"].get("seed", 42))
                                 for b in range(self.num_bs)]
        self.ekf_common = EKF(
            ekf_config["state_dim"], ekf_config["measurement_dim"], self.num_targets,
            ekf_config["dt"], self.scenario.get_process_noise_cov(), ekf_config["initial_covariance"],
            target_shape=self.target_shape)
        self.numBit = np.zeros((self.num_urllc, self.num_ue_1urllc), dtype=float)
        self.URLLC_Latency = np.zeros_like(self.numBit)
        self.eMBB_Thr = np.zeros((self.num_embb, self.num_ue_1embb), dtype=float)
        self.BWP_slice = np.zeros((self.num_bs, len(self.bwp),
                                   self.num_slices), dtype=np.int8)
        self.last_BWP_slice = np.zeros_like(self.BWP_slice)
        # Loose upper bounds, all at the same (global, per-step) aggregation level.
        frequency_order = np.argsort(sys_config["fStart"], kind="stable")
        self.adjacent_bwp_pairs = list(zip(frequency_order[:-1], frequency_order[1:]))
        guard_pair_sum = sum(np.ceil(self.cost_gb * abs(self.bwp[w] - self.bwp[v]))
                             for w, v in self.adjacent_bwp_pairs)
        self.cost_max_local = np.array([
            self.p_max * self.dt / self.pa_efficiency,
            len(self.bwp) * (self.num_comm_slices * self.cost_switch_c + self.num_sensing_slices * self.cost_switch_s),
            guard_pair_sum], dtype=float)
        self.cost_max = (self.cost_max_local * self.num_bs if cost_max is None
                         else np.asarray(cost_max, dtype=float).copy())
        if self.cost_max.shape != (3,) or not np.isfinite(self.cost_max).all() or np.any(self.cost_max < 0):
            raise ValueError("cost_max must contain three finite non-negative GLOBAL bounds")
        if np.any((self.cost_max_local > 0) & (self.cost_max == 0)):
            raise ValueError("cost_max must be positive for each applicable cost component")
        self.budget = None
        self.dqn_agent = None
        self.prb, self.power, self.aoi_norm = [], [], []
        self._has_reset = False

    def assign_agent(self, agent):
        self.dqn_agent = agent

    def reset(self, seed=None):
        """Reset traffic, resource history, estimator and all per-episode metrics."""
        if seed is not None:
            np.random.seed(seed)
        self.channel.reset(seed)
        self.current_step = 0
        self.measurement_seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
        data = self.scenario.reset(seed=seed)
        self.channel.rcs = self.scenario.rcs_sqm.copy()
        self.channel.Km = self.scenario.Km.copy()
        self.bs_positions = data["bs_positions"]
        self.ue_positions = data["ue_positions"]
        self.target_states = data["target_states"].reshape(self.num_targets, 6)
        self.ue_mask = self.scenario.get_ue_mask().astype(bool)
        self.ue_indices = np.argwhere(self.ue_mask)
        self.aoi = np.zeros(self.num_targets, dtype=float)
        self.prob_suc = np.zeros(self.num_targets, dtype=float)
        self.detect_mask = np.zeros((self.num_bs, self.num_targets), dtype=bool)
        self.last_measurements = [[] for _ in range(self.num_targets)]
        for b, measurement in enumerate(self.measurement_list):
            measurement.update_bs_pos(self.bs_positions[b])
        self.ekf_common.update_state(self._sample_initial_estimates(self.target_states, seed).reshape(*self.target_shape, 6))
        self.pred_target_states = np.asarray(self.ekf_common.state_list).copy()
        self.last_u_pos, self.last_u_vel = self._get_uncertainty_summary()
        self.numBit.fill(0)
        self.URLLC_Latency.fill(0)
        self.eMBB_Thr.fill(0)
        self.BWP_slice.fill(0)
        self.last_BWP_slice.fill(0)
        self.budget = None
        self.p_res = np.full(self.num_bs, self.p_max, dtype=float)
        self.n_res = np.full(self.num_bs, self.total_prb, dtype=float)
        self.last_h_comm = np.zeros((self.num_bs, self.num_ue), dtype=float)
        self.last_h_sens = np.zeros((self.num_bs, self.num_targets), dtype=float)
        self.cost_by_bs = np.zeros((self.num_bs, self.cost_max.size), dtype=float)
        self.X_c = np.zeros((self.num_bs, len(self.bwp), self.num_comm_slices, self.ue_mask.shape[1], self.max_prb))
        self.X_s = np.zeros((self.num_bs, len(self.bwp), *self.target_shape, self.max_prb))
        self.served_ues = np.zeros(self.ue_mask.shape, dtype=bool)
        self.qos_served_ues = np.zeros(self.ue_mask.shape, dtype=bool)
        self.sinr_comm = np.zeros_like(self.X_c)
        self.sinr_sensing_prb = np.zeros_like(self.X_s)
        self.se_comm_mean = np.zeros((self.num_bs, *self.ue_mask.shape))
        self.se_comm_min = np.zeros_like(self.se_comm_mean)
        self.se_sensing_mean = np.zeros((self.num_bs, self.num_targets))
        self.se_sensing_min = np.zeros_like(self.se_sensing_mean)
        self.sinr_comm_mean = np.zeros_like(self.se_comm_mean)
        self.sinr_comm_min = np.zeros_like(self.se_comm_min)
        self.sinr_sensing_mean = np.zeros_like(self.se_sensing_mean)
        self.sinr_sensing_min = np.zeros_like(self.se_sensing_min)
        self.prb.clear()
        self.power.clear()
        self.aoi_norm.clear()
        self._has_reset = True
        return self._get_local_observations(), self._get_global_state()

    def _sample_initial_estimates(self, true_states, seed=None):
        prior_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        errors = prior_rng.multivariate_normal(
            np.zeros(self.ekf_common.state_dim), self.ekf_common.p_diag_init,
            size=self.num_targets)
        return np.asarray(true_states) + errors

    def set_budget(self, budget):
        """Set integer per-step PRB caps [B,W,total_slices]; None removes caps.

        Target columns precede communication slice columns. The upper-level trainer owns
        frame duration, fractional-to-integer conversion and when caps change.
        Invalid actions are rejected, never silently projected to another policy action.
        """
        if budget is None:
            self.budget = None
            return
        budget = np.asarray(budget)
        if (budget.shape != self.BWP_slice.shape or
                not np.issubdtype(budget.dtype, np.integer) or np.any(budget < 0)
                or np.any(budget.sum(axis=2) > np.asarray(self.nPrb)[None, :])):
            raise ValueError("budget must be integer [B,W,total_slices], with each BWP total <= nPrb")
        if not self.bwp_mode and np.any(np.count_nonzero(budget, axis=1) > 1):
            raise ValueError("single-BWP permits at most one BWP per BS and slice")
        self.budget = budget.copy()
        #print(self.budget)

    def action_mapping(self, actions_prb):
        """Return X_c [B,W,S,Umax,Rmax], X_s [B,W,ST,M,Rmax]."""
        if not self._has_reset:
            raise RuntimeError("reset() is required before allocating resources")
        if hasattr(actions_prb, "detach"):
            actions_prb = actions_prb.detach().cpu().numpy()
        actions = np.asarray(actions_prb)
        if not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("PRB destinations must have an integer dtype")
        if actions.shape == (self.num_bs, self.total_prb):
            blocks = np.zeros((self.num_bs, len(self.bwp), self.max_prb), dtype=actions.dtype)
            offset = 0
            for w, count in enumerate(self.nPrb):
                blocks[:, w, :count] = actions[:, offset:offset + count]
                offset += count
            actions = blocks
        expected = (self.num_bs, len(self.bwp), self.max_prb)
        if actions.shape != expected or np.any(actions < 0) or np.any(actions > self.num_targets + self.num_ue):
            raise ValueError(f"PRB action must have shape {expected} and destinations 0..{self.num_targets + self.num_ue}")
        if np.any(actions[:, ~self.prb_mask] != 0):
            raise ValueError("padded PRBs must be idle")
        x_c = np.zeros((self.num_bs, len(self.bwp), self.num_comm_slices,
                        self.ue_mask.shape[1], self.max_prb), dtype=np.float32)
        x_s = np.zeros((self.num_bs, len(self.bwp), self.num_targets, self.max_prb), dtype=np.float32)
        # Indexed allocation avoids scanning the PRB tensor per target and UE.
        bs_idx, bwp_idx, prb_idx = np.nonzero(actions)
        destinations = actions[bs_idx, bwp_idx, prb_idx]
        sensing = destinations <= self.num_targets
        x_s[bs_idx[sensing], bwp_idx[sensing],
            destinations[sensing] - 1, prb_idx[sensing]] = 1.0
        ue_idx = destinations[~sensing] - self.num_targets - 1
        valid_ue = ue_idx < len(self.ue_indices)
        if np.any(valid_ue):
            ue_slices, ue_cols = self.ue_indices[ue_idx[valid_ue]].T
            x_c[bs_idx[~sensing][valid_ue], bwp_idx[~sensing][valid_ue],
                ue_slices, ue_cols, prb_idx[~sensing][valid_ue]] = 1.0
        counts = self.slice_layout.prb_counts(x_s, x_c)
        if not self.bwp_mode and np.any(np.count_nonzero(counts, axis=1) > 1):
            raise ValueError("single-BWP permits at most one BWP per BS and slice")
        if self.budget is not None and np.any(counts > self.budget):
            raise ValueError("allocation exceeds the current integer PRB budget")
        used = (actions > 0).sum(axis=2)
        self.n_res = self.total_prb - used.sum(axis=1)
        self.p_res = np.maximum(0., self.p_max - used @ self.pEach)
        return x_c, x_s.reshape(self.num_bs, len(self.bwp), *self.target_shape, self.max_prb)

    def _reward_components(self, aoi, u_pos, u_vel, normalized_cost, service_ratios, prob_suc, *, frame=False, weights=None, shaping=None):
        """Positive benefits to maximize; frame service ratios are flat per-slice."""
        alpha, beta, gamma, service_weight = (
            (self.alpha, self.beta, self.gamma, self.lambda_service)
            if weights is None else weights)
        ka, ku, ks = self.reward_k if shaping is None else shaping
        sensing_aoi = np.mean(np.exp(- ka * (np.asarray(aoi) / self.a_max)))
        sensing_uncertainty = np.mean(np.exp(-ku * (np.asarray(u_pos) / self.u_pos_max))) + \
            np.mean(np.exp(-ku * (np.asarray(u_vel) / self.u_vel_max)))
        r_cost = float(3 - np.asarray(normalized_cost).sum())
        r_service = np.average(1 - np.exp(-ks * np.asarray(service_ratios)))
        penalty = float(
            self.c1_position * np.average(np.maximum((u_pos / self.u_pos_max) - 1.0, 0.0))
            + self.c2_velocity * np.average(np.maximum((u_vel / self.u_vel_max) - 1.0, 0.0))
            + self.c3_sensing * np.average(np.maximum(self.p_d_min - prob_suc, 0.0)))
        reward = float(alpha * sensing_aoi + beta * sensing_uncertainty
                       + gamma * r_cost + service_weight * r_service - penalty)
        #print(r_cost, " ", r_service, " ",sensing_aoi, " ",sensing_uncertainty)
        #print(penalty)
        return reward, {"r_aoi": sensing_aoi, "r_uncertainty": sensing_uncertainty,
                        "r_cost": r_cost, "r_comm": r_service, "r_penalty": penalty}

    def _compute_reward(self, user_rates, user_delay, cost, p_suc, u_pos, u_vel):
        """DQN-style team reward. Scheduling indicator differs from QoS success."""
        normalized_cost = np.divide(cost, self.cost_max, out=np.zeros_like(self.cost_max), where=self.cost_max > 0)
        pi = np.asarray(self.served_ues, dtype=float)
        allocation_ratio = float(pi[self.ue_mask].sum() / self.ue_mask.sum()) if self.ue_mask.any() else 0.
        reward, terms = self._reward_components(
            self.aoi, u_pos, u_vel, normalized_cost, [allocation_ratio], p_suc)
        penalty = terms["r_penalty"]
        return reward, reward + penalty, penalty, dict(terms, reward=reward,
            norm_aoi=float(np.mean(self.aoi) / self.a_max), cost=np.asarray(cost).copy(),
            normalized_cost=normalized_cost, suc_embb=float(pi[:self.num_embb].sum() / (self.num_embb*self.num_ue_1embb)),
            suc_urllc=float(pi[self.num_embb:].sum() / (self.num_urllc*self.num_ue_1urllc)))

    def step(self, actions_prb):
        """Advance one physical step; return observations, scalar reward and diagnostics."""
        x_c, grouped_x_s = self.action_mapping(actions_prb)
        x_s = grouped_x_s.reshape(self.num_bs, len(self.bwp), self.num_targets, self.max_prb)
        self.current_step += 1
        self.last_BWP_slice = self.BWP_slice.copy()
        self.BWP_slice = (self.slice_layout.prb_counts(x_s, x_c) > 0).astype(np.int8)
        self.scenario.step_ues()
        self.scenario.step_targets()
        self.ue_positions = self.scenario.get_ue_positions()
        self.target_states = self.scenario.get_target_states().reshape(self.num_targets, 6)
        for m in range(self.num_targets):
            self.ekf_common.predict(m)
        self.pred_target_states = np.asarray(self.ekf_common.state_list).copy()
        channel_out = self.channel.step(
            X_c=x_c, X_s=grouped_x_s, bs_pos=self.bs_positions, ue_pos=self.ue_positions,
            target_pos=self.target_states[:, :3].reshape(*self.target_shape, 3),
            pred_target_pos=self.pred_target_states[:, :3].reshape(*self.target_shape, 3))
        channel_out["sensing_sinr_prb"] = channel_out["sensing_sinr_prb"].reshape(self.num_bs, len(self.bwp), self.num_targets, self.max_prb)
        channel_out["effective_sensing_sinr"] = channel_out["effective_sensing_sinr"].reshape(self.num_bs, self.num_targets)
        comm = self.comm_managers[0]
        self.sinr_comm = channel_out["comm_sinr_prb"].copy()
        spectral_eff = np.log2(1.0 + np.maximum(self.sinr_comm, 0.0))
        self.X_c, self.X_s = x_c.copy(), grouped_x_s.copy()
        self.served_ues = x_c.any(axis=(0, 1, 4))
        self.sinr_sensing_prb = channel_out["sensing_sinr_prb"].copy()
        self.sinr_comm_mean = self.sinr_comm.sum(axis=(1, 4)) / self.total_prb
        self.sinr_comm_min = np.where(self.prb_mask[None, :, None, None, :], self.sinr_comm, np.inf).min(axis=(1, 4))
        self.sinr_comm_min[:, ~self.ue_mask] = 0.
        self.sinr_sensing_mean = self.sinr_sensing_prb.sum(axis=(1, 3)) / self.total_prb
        self.sinr_sensing_min = np.where(self.prb_mask[None, :, None, :], self.sinr_sensing_prb, np.inf).min(axis=(1, 3))
        # Include idle but valid PRBs (zero SINR); exclude padding only.
        self.se_comm_mean = spectral_eff.sum(axis=(1, 4)) / self.total_prb
        self.se_comm_min = np.where(self.prb_mask[None, :, None, None, :], spectral_eff, np.inf).min(axis=(1, 4))
        self.se_comm_min[:, ~self.ue_mask] = 0.
        sensing_se = np.log2(1 + self.sinr_sensing_prb)
        self.se_sensing_mean = sensing_se.sum(axis=(1, 3)) / self.total_prb
        self.se_sensing_min = np.where(self.prb_mask[None, :, None, :], sensing_se, np.inf).min(axis=(1, 3))
        self.eMBB_Thr = comm.compute_embb_throughput(
            x_c[:, :, :self.num_embb, :self.num_ue_1embb],
            spectral_eff[:, :, :self.num_embb, :self.num_ue_1embb])
        current_bits = comm.compute_urllc_bits(
            x_c[:, :, self.num_embb:, :self.num_ue_1urllc],
            spectral_eff[:, :, self.num_embb:, :self.num_ue_1urllc], self.slot_duration)
        # Each UE has one packet in service. Excess bits are discarded;
        # the next packet starts at the following step.
        self.numBit += current_bits
        self.URLLC_Latency += self.slot_duration * 1000.
        latency_ms = self.URLLC_Latency.copy()
        completed = self.numBit >= self.required_bits_urllc
        completed_latency = np.where(completed, latency_ms, np.nan)
        # Frame service requires QoS, not merely a scheduled PRB.
        self.qos_served_ues.fill(False)
        self.qos_served_ues[:self.num_embb, :self.num_ue_1embb] = self.eMBB_Thr >= self.r_min * 1e6
        self.qos_served_ues[self.num_embb:, :self.num_ue_1urllc] = completed & (latency_ms <= self.max_ue_delay)
        self.qos_served_ues &= self.ue_mask
        urllc_scheduled = x_c[:, :, self.num_embb:, :self.num_ue_1urllc].any(axis=(0, 1, 4))
        required_bits_step = self.required_bits_urllc * self.slot_duration * 1000. / self.max_ue_delay
        self.numBit[completed] = 0.
        self.URLLC_Latency[completed] = 0.
        # Pool only real PRBs and real UEs for the existing observation layout.
        self.last_h_comm = self.se_comm_mean[:, self.ue_mask]
        self.last_h_sens = self.se_sensing_mean.copy()
        self.prob_suc.fill(0.)
        self.detect_mask.fill(False)
        self.last_measurements = [[] for _ in range(self.num_targets)]
        effective_sinr = channel_out["effective_sensing_sinr"]
        for m in range(self.num_targets):
            measurements, miss_probability = [], 1.
            for b in range(self.num_bs):
                if effective_sinr[b, m] <= 0:
                    continue
                # Keyed streams keep one pair's detection/noise independent of
                # how many other pairs were scheduled or detected.
                pair_rng = np.random.default_rng(np.random.SeedSequence(
                    [self.measurement_seed, self.current_step, b, m]))
                detected, p_d = self.detection_list[b].detect(effective_sinr[b, m], rng=pair_rng)
                miss_probability *= 1 - p_d
                self.detect_mask[b, m] = detected
                if detected:
                    measurement, covariance = self.measurement_list[b].gen_meas(
                        self.target_states[m], effective_sinr[b, m], rng=pair_rng)
                    measurements.append((self.bs_positions[b], measurement, covariance))
                    self.last_measurements[m].append((b, measurement.copy(), covariance.copy()))
            self.prob_suc[m] = 1 - miss_probability
            if measurements:
                self.ekf_common.update(m, measurements)
                self.aoi[m] = 0.
            else:
                self.aoi[m] += 1.
        u_pos, u_vel = self._get_uncertainty_summary()
        self.last_u_pos, self.last_u_vel = u_pos.copy(), u_vel.copy()
        self.cost_by_bs = self._costs_by_bs(x_c, x_s)
        cost = self.cost_by_bs.sum(axis=0)
        reward, _, _, reward_info = self._compute_reward(
            self.eMBB_Thr, latency_ms, cost, self.prob_suc, u_pos, u_vel)
        local_rewards = np.array([self._reward_components(
            self.aoi, u_pos, u_vel,
            np.divide(row, self.cost_max_local, out=np.zeros_like(self.cost_max_local), where=self.cost_max_local > 0),
            [float(self.served_ues[self.ue_mask].mean()) if self.ue_mask.any() else 0.], self.prob_suc)[0] for row in self.cost_by_bs])
        self.aoi_norm.append(float(np.mean(self.aoi) / self.a_max))
        self.prb.append(float(x_s.sum() / (self.num_bs * self.total_prb)))
        self.power.append(float(np.sum(x_s * self.pEach[None, :, None, None]) / (self.num_bs * self.p_max)))
        posterior = np.asarray(self.ekf_common.state_list)
        pos_residual = posterior[:, :3] - self.target_states[:, :3]
        vel_residual = posterior[:, 3:6] - self.target_states[:, 3:6]
        pos_error_sq = np.einsum("ij,ij->i", pos_residual, pos_residual)
        vel_error_sq = np.einsum("ij,ij->i", vel_residual, vel_residual)
        pos_error = np.sqrt(pos_error_sq)
        vel_error = np.sqrt(vel_error_sq)
        # RMSE is sqrt(mean squared Euclidean error), not mean Euclidean error.
        pos_rmse = float(np.sqrt(np.mean(pos_error_sq)))
        vel_rmse = float(np.sqrt(np.mean(vel_error_sq)))
        # Each target's velocity block is a 3x3 covariance. NEES compares
        # true velocity error with its predicted posterior covariance.
        # Keep undefined NEES explicitly missing for singular covariances.
        vel_nees = np.full(self.num_targets, np.nan, dtype=float)
        vel_cov_trace = np.zeros(self.num_targets, dtype=float)
        for m, P in enumerate(self.ekf_common.covariance_list):
            P_vv = np.asarray(P, dtype=float)[3:6, 3:6]
            P_vv = 0.5 * (P_vv + P_vv.T)
            vel_cov_trace[m] = np.trace(P_vv)
            if np.isfinite(P_vv).all():
                try:
                    # Reject non-positive-definite P instead of hiding a failure.
                    np.linalg.cholesky(P_vv)
                    vel_nees[m] = float(vel_residual[m] @ np.linalg.solve(P_vv, vel_residual[m]))
                except np.linalg.LinAlgError:
                    pass
        finite_nees = np.isfinite(vel_nees)
        mean_vel_nees = float(vel_nees[finite_nees].mean()) if finite_nees.any() else float("nan")
        lost = bool(np.mean(u_pos > self.u_pos_max) > .5 or np.mean(u_vel > self.u_vel_max) > .5)
        embb_qos = self.qos_served_ues[:self.num_embb][self.ue_mask[:self.num_embb]]
        urllc_qos = self.qos_served_ues[self.num_embb:][self.ue_mask[self.num_embb:]]
        # NIS is computed by EKF with the same pre-update innovation and S.
        # Exclude targets without a valid measurement (NaN, DOF=0).
        nis_by_target, nis_dof_by_target, normalized_nis_by_target = self.ekf_common.get_nis()
        nis_by_target = np.asarray(nis_by_target, dtype=float).ravel()
        nis_dof_by_target = np.asarray(nis_dof_by_target, dtype=np.int64).ravel()
        normalized_nis_by_target = np.asarray(normalized_nis_by_target, dtype=float).ravel()
        nis_valid = (nis_dof_by_target > 0) & np.isfinite(nis_by_target)
        nis_count = int(nis_valid.sum())
        nis_sum = float(nis_by_target[nis_valid].sum())
        nis_dof_sum = int(nis_dof_by_target[nis_valid].sum())
        nis_mean = float(nis_sum / nis_count) if nis_count else float("nan")
        # Pooled normalized NIS weights each measurement dimension equally.
        nis_normalized_mean = (
            float(nis_sum / nis_dof_sum) if nis_dof_sum else float("nan")
        )
        nis_target_normalized_mean = (
            float(normalized_nis_by_target[nis_valid].mean())
            if nis_count else float("nan")
        )
        info = {
            "step": self.current_step, "time_seconds": self.current_step * self.slot_duration,
            "target_pos_mean_m": float(np.mean(np.linalg.norm(self.target_states[:, :3], axis=1))),
            "target_speed_mean_mps": float(np.mean(np.linalg.norm(self.target_states[:, 3:], axis=1))),
            "pos_error_mean_m": float(np.mean(pos_error)), "vel_error_mean_mps": float(np.mean(vel_error)),
            # Independent diagnostics. Mean Euclidean errors above stay unchanged.
            "pos_rmse_m": pos_rmse, "vel_rmse_mps": vel_rmse,
            # Pool squared errors and counts across steps BEFORE taking sqrt
            # to get a genuine episode or held-out RMSE.
            "pos_error_sq_sum_m2": float(pos_error_sq.sum()),
            "vel_error_sq_sum_m2ps2": float(vel_error_sq.sum()),
            "tracking_error_count": int(self.num_targets),
            "vel_nees_mean": mean_vel_nees,
            "vel_nees_valid_count": int(finite_nees.sum()),
            "nis_mean": nis_mean,
            "nis_normalized_mean": nis_normalized_mean,
            "nis_target_normalized_mean": nis_target_normalized_mean,
            "nis_valid_count": nis_count,
            # Sum these values across steps/episodes before taking their ratio.
            "nis_sum": nis_sum,
            "nis_dof_sum": nis_dof_sum,
            "vel_cov_trace_mean_m2ps2": float(vel_cov_trace.mean()),
            "vel_uncertainty_std_mean_mps": float(np.sqrt(np.maximum(vel_cov_trace, 0.0)).mean()),
            "sensing_detected_pairs": int(self.detect_mask.sum()),
            "sensing_targets_detected": int(self.detect_mask.any(axis=0).sum()),
            "aoi_mean": float(np.mean(self.aoi)), "u_pos_mean": float(np.mean(u_pos)),
            "u_vel_mean": float(np.mean(u_vel)), "lost_target": lost,
            "num_served_ues": float(np.count_nonzero(x_c.sum(axis=(0, 1, 4))[self.ue_mask])),
            "num_qos_ues": float(np.count_nonzero(self.qos_served_ues)),
            "qos_eMBB_rate": float(embb_qos.mean()) if embb_qos.size else 0.,
            "qos_URLLC_rate": float(urllc_qos.mean()) if urllc_qos.size else 0.,
            "mean_embb_rate_mbps": float(np.mean(self.eMBB_Thr) / 1e6),
            "comm_rate_mean_mbps": float((self.eMBB_Thr.sum() + current_bits.sum() / self.slot_duration) / (self.num_ue * 1e6)),
            "qos_satisfaction_rate": float(self.qos_served_ues[self.ue_mask].mean()),
            "mean_urllc_packet_age_ms": float(np.mean(latency_ms)),
            "mean_urllc_latency_ms": float(completed_latency[completed].mean()) if completed.any() else float("nan"),
            "urllc_completed_packets": int(completed.sum()),
            "urllc_on_time_packets": int((completed & (latency_ms <= self.max_ue_delay)).sum()),
            "urllc_completed_latency_sum_ms": float(np.nansum(completed_latency)),
            "urllc_bits_step": current_bits.copy(), "urllc_packet_completed": completed,
            "urllc_completed_latency_ms": completed_latency,
            "urllc_completed_on_time": completed & (latency_ms <= self.max_ue_delay),
            # Per-step service inequality is distinct from packet completion latency.
            "urllc_service_constraint_satisfied": current_bits >= required_bits_step * urllc_scheduled,
            "sensing_success_prob_mean": float(np.mean(self.prob_suc)),
            "energy_cost": float(cost[0]), "switch_cost": float(cost[1]),
            "guardband_cost": float(cost[2]),
            "cost_by_bs": self.cost_by_bs.copy(), "local_rewards": local_rewards}
        info["subframes_per_frame"] = int(self.config["system_parameters"]["simulation"]["num_subframes_per_frame"])
        info.update(reward_info)
        self.sinr_sensing_prb = self.sinr_sensing_prb.reshape(self.num_bs, len(self.bwp), *self.target_shape, self.max_prb)
        return (self._get_local_observations(), self._get_global_state(), reward,
                lost, bool(self.current_step >= self.max_steps), info)

    def _get_uncertainty_summary(self):
        pos, vel = self.ekf_common.get_uncer()
        return np.asarray(pos, dtype=np.float32).ravel(), np.asarray(vel, dtype=np.float32).ravel()

    def _get_local_uncertainty(self, bs_index):
        return self._get_uncertainty_summary()

    def _get_local_observations(self):
        """Approach features per BS, followed by scheduler/packet context.

        Prefix: eMBB rate/Rmin, URLLC age/deadline, AoI, position/velocity
        uncertainty, log2(1+mean eMBB SINR), minimum URLLC/target SINR, 3 costs.
        Idle PRBs participate in SINR reductions; padded PRBs/UEs do not.
        Quotas, activation history and packet progress describe future actions
        and switching costs without exposing unobserved true target states.
        """
        up, uv = self._get_uncertainty_summary()
        common = [self.eMBB_Thr.ravel() / (self.r_min * 1e6),
                  self.URLLC_Latency.ravel() / self.max_ue_delay,
                  np.clip(self.aoi / self.a_max, 0, 1),
                  np.clip(up / self.u_pos_max, 0, 1),
                  np.clip(uv / self.u_vel_max, 0, 1)]
        self.sinr_comm_min = np.nan_to_num(self.sinr_comm_min, nan=0.0, posinf=0.0, neginf=0.0)
        self.sinr_sensing_min = np.nan_to_num(self.sinr_sensing_min, nan=0.0, posinf=0.0, neginf=0.0)
        caps = self.budget
        if caps is None:
            caps = np.broadcast_to(np.asarray(self.nPrb)[None,:,None], self.BWP_slice.shape)
        norm_caps = caps / np.asarray(self.nPrb)[None,:,None]
        norm_cost = np.divide(self.cost_by_bs, self.cost_max_local,
                             out=np.zeros_like(self.cost_by_bs), where=self.cost_max_local > 0)
        observations = []
        for b in range(self.num_bs):
            observations.append(np.concatenate(common + [
                np.log2(1 + self.sinr_comm_mean[b,:self.num_embb,:self.num_ue_1embb]).ravel() / self.se_comm_scale,
                np.log2(1 + self.sinr_comm_min[b,self.num_embb:,:self.num_ue_1urllc]).ravel() / self.se_comm_scale,
                np.log2(1 + self.sinr_sensing_min[b]) / self.se_sens_scale,
                norm_cost[b], norm_caps[b].ravel(), self.BWP_slice[b].ravel(),
                self.numBit.ravel() / self.required_bits_urllc,
                self.bs_positions[b] / self.d_max,
                [self.current_step / self.max_steps]]))
        obs = np.asarray(observations, dtype=np.float32)
        if not np.isfinite(obs).all():
            idx = np.where(~np.isfinite(obs))
            print("BAD OBS", idx)
            print(obs[idx])
            raise FloatingPointError("observation contains NaN/Inf")

        return obs

    def get_dqn_state(self):
        return self._get_local_observations()

    def _costs_by_bs(self, x_c, x_s):
        return np.column_stack((self._energy_by_bs(x_c, x_s),
                                self._switching_by_bs(), self._guardband_by_bs()))

    def _energy_by_bs(self, x_c, x_s):
        x_s = np.asarray(x_s).reshape(self.num_bs, len(self.bwp), self.num_targets, self.max_prb)
        power = (x_c.sum(axis=(2, 3, 4)) + x_s.sum(axis=(2, 3))) @ self.pEach
        return power * self.dt / self.pa_efficiency

    def _switching_by_bs(self):
        # BWP_slice stores sensing slices before communication slices.
        delta = np.abs(self.BWP_slice.astype(float) - self.last_BWP_slice)
        return (self.cost_switch_s * delta[:, :, :self.num_sensing_slices].sum(axis=(1, 2))
                + self.cost_switch_c * delta[:, :, self.num_sensing_slices:].sum(axis=(1, 2)))

    def _guardband_by_bs(self):
        active = self.BWP_slice.any(axis=2)
        if not self.adjacent_bwp_pairs:
            return np.zeros(self.num_bs, dtype=float)
        pairs = np.asarray(self.adjacent_bwp_pairs)
        weights = np.ceil(self.cost_gb * np.abs(
            np.asarray(self.bwp)[pairs[:, 0]] - np.asarray(self.bwp)[pairs[:, 1]]))
        return (active[:, pairs[:, 0]] & active[:, pairs[:, 1]]) @ weights

    def compute_energy_cost(self, X_c, X_s):
        """Total transmission energy in J, including power-amplifier efficiency."""
        return float(self._energy_by_bs(X_c, X_s).sum())

    def compute_switching_cost(self):
        """Charge both activation and deactivation for slices and targets."""
        return float(self._switching_by_bs().sum())

    def compute_guardband_cost(self):
        """Charge each active adjacent BWP pair once per BS."""
        return float(self._guardband_by_bs().sum())

    @abstractmethod
    def _get_global_state(self):
        """Return the global state vector for the selected environment."""
        raise NotImplementedError

    def plot_sensing_resource_usage(self, save_dir="results/figures"):
        """
        Vẽ và lưu hai biểu đồ:
        1. Tỷ lệ sử dụng PRB sensing theo aoi_norm.
        2. Tỷ lệ sử dụng công suất sensing theo aoi_norm.

        Các mẫu được gom vào từng khoảng aoi_norm nguyên:
        [0, 1), [1, 2), [2, 3), ...

        Lưu hình tại ``save_dir`` (mặc định ``results/figures``).
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt

        save_dir = os.fspath(save_dir) if save_dir is not None else "results/figures"

        aoi_norm = np.asarray(self.aoi_norm, dtype=float).ravel()
        prb_sensing_ratio = np.asarray(self.prb, dtype=float).ravel()
        power_sensing_ratio = np.asarray(self.power, dtype=float).ravel()

        # Kiểm tra dữ liệu
        if not (
            len(aoi_norm)
            == len(prb_sensing_ratio)
            == len(power_sensing_ratio)
        ):
            raise ValueError(
                "aoi_norm, self.prb và self.power phải có cùng số phần tử."
            )

        if len(aoi_norm) == 0:
            raise ValueError("Dữ liệu đầu vào không được rỗng.")

        if not (
            np.all(np.isfinite(aoi_norm))
            and np.all(np.isfinite(prb_sensing_ratio))
            and np.all(np.isfinite(power_sensing_ratio))
        ):
            raise ValueError("Dữ liệu chứa NaN hoặc giá trị vô hạn.")

        if np.any(aoi_norm < 0):
            raise ValueError("aoi_norm không được âm.")

        # Gom nhóm theo khoảng AoI nguyên
        aoi_group = np.floor(aoi_norm).astype(int)
        x_valid, inverse, counts = np.unique(
            aoi_group, return_inverse=True, return_counts=True)
        prb_mean = np.bincount(inverse, weights=prb_sensing_ratio) / counts
        power_mean = np.bincount(inverse, weights=power_sensing_ratio) / counts
        x_bins = np.arange(x_valid[0], x_valid[-1] + 1)

        # Tạo thư mục lưu hình
        os.makedirs(save_dir, exist_ok=True)

        # Hình 1: PRB sensing
        save_path = os.path.join(save_dir, "aoi_norm_prb.png")

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            x_valid,
            prb_mean,
            marker="o",
            markersize=5,
            linewidth=1.8,
            label="Sensing PRB ratio"
        )

        ax.set_xlabel("Normalized AoI ($AoI_{norm}$)", fontsize=12)
        ax.set_ylabel("Mean sensing PRB usage ratio", fontsize=12)
        ax.set_title("Sensing PRB Usage vs. Normalized AoI", fontsize=13)
        if len(x_bins) <= 30:
            ax.set_xticks(x_bins)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"PRB figure saved to: {os.path.abspath(save_path)}")

        # Hình 2: Công suất sensing
        save_path = os.path.join(save_dir, "aoi_norm_power.png")

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            x_valid,
            power_mean,
            marker="s",
            markersize=5,
            linewidth=1.8,
            label="Sensing power ratio"
        )

        ax.set_xlabel("Normalized AoI ($AoI_{norm}$)", fontsize=12)
        ax.set_ylabel("Mean sensing power usage ratio", fontsize=12)
        ax.set_title("Sensing Power Usage vs. Normalized AoI", fontsize=13)
        if len(x_bins) <= 30:
            ax.set_xticks(x_bins)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Power figure saved to: {os.path.abspath(save_path)}")
