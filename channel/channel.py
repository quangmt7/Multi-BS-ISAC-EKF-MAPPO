import numpy as np
from ppo.utils.slice_layout import SliceLayout
from comUtils.physical_parameters import target_properties

class WirelessChannel:
    def __init__ (self, config):
         self.config= config
         sys_config= config.get("system_parameters")
         channel_config = sys_config.get("channel_and_interference")
         sim_config = sys_config.get("simulation")
         self.bwp = sys_config["bwp"]
         self.num_bs = sys_config["num_bs"]
         self.target_shape = SliceLayout(sys_config).target_shape
         self.num_targets = int(np.prod(self.target_shape))
         self.nPrb = list(sys_config["nPrb"])
         self.max_prb = max(self.nPrb)
         self.prb_mask = np.arange(self.max_prb)[None, :] < np.asarray(self.nPrb)[:, None]
         self.prbBW = sys_config["prbBW"]
         self.shadowing = float(channel_config["shadowing_std_db"])
         self.carrier_freq = float(sys_config["carrier_frequency_ghz"]) * 1e9
         self.fStart = list(sys_config["fStart"])
         self.oleF = float(sys_config["oleF"])
         self.pEach = np.asarray(sys_config["pEach"], dtype=float) * 1e-3  # mW -> W
         self.c = 3e8
         self.wavelength = self.c / self.carrier_freq
         # thema noise
         self.noise_power = float(sys_config["noise_power_per_prb_watt"])
         self.target_settings = channel_config
         self.alpha_c = float(channel_config["pathloss_exponent_comm"])
         self.alpha_s = float(channel_config["pathloss_exponent_sensing"])
         if not np.isclose(self.alpha_s, 2.0):
             raise ValueError("monostatic echo gain requires pathloss_exponent_sensing = 2")
         self.g_tx = float(channel_config["antenna_gain_tx_linear"])
         self.g_rx = float(channel_config["antenna_gain_rx_linear"])
         self.beam_q= float(channel_config["beam_pattern_q"])
        # beamforming
         self.g_max = self.g_tx
         self.g_ant = float(sys_config["ue_parameters"]["antenna_gain_rx_linear"])
        # Coupling factors
         self.c2s_eta0 = float(channel_config["c2s_leakage_eta0"])
         self.c2s_alpha = float(channel_config["c2s_leakage_alpha"])
         self.ibi_eta = float(channel_config["ibi_coupling_eta"])
         self.clutter_cnr_ref_db = float(channel_config["CNR_ref"])
         self.clutter_alpha = float(channel_config["clutter_alpha"])
         self.clutter_d_ref = float(channel_config["d_ref"])
        # Reference path loss at 1m: beta0 = (lambda / (4 * pi * 1))^2
        # This should be taken through config file
         self.pathloss_const_db = float(channel_config["pathloss_const_db"])
        # Precompute C2S PRB distance leakage matrix eta_{r, r'} (R, R)
        # Spectral leakage matrix Omega(delta_f), shape [W,R,W,R]
        # c2s_matrix[w_tx,r_tx,w_rx,r_rx]
        # represents spectral leakage from communication PRB (w_tx,r_tx) to sensing PRB (w_rx,r_rx).
         num_bwp = len(self.fStart)
         prb_freq = np.zeros((num_bwp, self.max_prb), dtype=float)
         for w in range(num_bwp):
            delta_f_w = 15e3 * (2 ** self.bwp[w])
            prb_freq[w] = self.fStart[w] * 1e3 + 12.0 * delta_f_w * (np.arange(self.max_prb) + 0.5)
         # Leakage width follows the transmitting BWP; all frequencies use Hz.
         sigma_f = self.oleF * self.prbBW * 1e3 * 2.0 ** np.asarray(self.bwp)
         if np.any(sigma_f <= 0):
             raise ValueError("oleF and prbBW must be positive")
         delta_freq = prb_freq[:, :, None, None] - prb_freq[None, None, :, :]
         self.c2s_matrix = np.exp(-delta_freq**2 / (2.0 * sigma_f[:, None, None, None]**2))
         self.c2s_matrix *= self.prb_mask[:, :, None, None] * self.prb_mask[None, None, :, :]
         # Flatten once for matrix multiplication across all BSs in each step.
         self._c2s_2d = np.ascontiguousarray(
             self.c2s_matrix.reshape(num_bwp * self.max_prb, -1))
         self._p_each32 = self.pEach.astype(np.float32)
         self._noise_by_bwp = self.noise_power * (2.0 ** np.asarray(self.bwp))
         self._noise_sensing = self._noise_by_bwp[None, :, None, None]
         self._noise_comm = self._noise_by_bwp[None, :, None, None, None]
        #rng
         seed = sim_config.get("seed", self.config.get("seed", 42))
         self.reset(seed)
    def compute_comm_beamforming_gain(self, bs_pos, ue_pos, pred_ue_pos=None):
        """
        Compute communication beamforming gain.
        Parameters
            bs_pos : (np.ndarray, [B,3])
            ue_pos : (np.ndarray, [S,U,3])
            pred_ue_pos : (np.ndarray | None, [S,U,3])
        Returns
            G_beam_c : (np.ndarray, [B,S,U])
        """
        if pred_ue_pos is None:
            pred_ue_pos = ue_pos
        diff_pred = (pred_ue_pos[None,:,:,:] - bs_pos[:,None,None,:])
        dist_pred = np.maximum(np.linalg.norm(diff_pred, axis=-1, keepdims=True), 1e-6)
        u_beam = diff_pred / dist_pred
        diff_true = (ue_pos[None,:,:,:] - bs_pos[:,None,None,:])
        dist_true = np.maximum(np.linalg.norm(diff_true, axis=-1, keepdims=True), 1e-6)
        u_true = diff_true / dist_true
        inner_prod = np.sum(u_beam * u_true, axis=-1)
        inner_prod = np.clip(inner_prod, -1.0, 1.0)
        G_beam_c = (self.g_max * np.abs(inner_prod) ** self.beam_q)
        return G_beam_c.astype(np.float32)
    def _compute_sensing_beamforming_gain_flat(self, bs_pos, target_pos, pred_target_pos) :
        """
        Compute sensing beamforming gain
        Arguments:
             bs_pos (np.ndarray) [B,3] : 3D positions of BS
            target_pos (np.ndarray)[N, 3]: True 3D positions of targets or UEs.
            pred_target_pos (np.ndarray)[N, 3] : Predicted 3D positions from EKF.
         """
        if pred_target_pos is None:
          pred_target_pos = target_pos
        # u_{b,n}^{beam}
        diff_pred = pred_target_pos[np.newaxis, :, :] - bs_pos[:, np.newaxis, :]
        dist_pred = np.maximum(np.sqrt(np.sum(diff_pred ** 2, axis=-1, keepdims=True)), 1e-6)
        u_beam = diff_pred / dist_pred  # (B, N, 3)
        diff_true = target_pos[np.newaxis, :, :] - bs_pos[:, np.newaxis, :]
        dist_true = np.maximum(np.sqrt(np.sum(diff_true ** 2, axis=-1, keepdims=True)), 1e-6)
        u_true = diff_true / dist_true  # (B, N, 3)
        inner_prod = np.sum(u_beam * u_true, axis=-1)
        inner_prod = np.clip(inner_prod, -1.0, 1.0)
        # 4.
        G_beam_s = self.g_max * (np.abs(inner_prod) ** self.beam_q)
        return G_beam_s.astype(np.float32)

    def get_comm_channel_gain(self, bs_pos, ue_pos,
                          pred_ue_pos=None):
        """
        Compute effective communication channel gain.
        Parameters
            bs_pos : (np.ndarray: [B, 3]) BS coordinates.
            ue_pos : (np.ndarray: [S, U, 3]) UE coordinates.
            pred_ue_pos : (np.ndarray | None: [S, U, 3]) Predicted UE positions used for beam steering.
                        If None, true positions are used.
        Returns
            comm_gain : (np.ndarray, [B, W, S, U, R] Effective communication channel gain.
        """
        if pred_ue_pos is None:
            pred_ue_pos = ue_pos
        num_bwp = len(self.fStart)
        # Distance BS -> UE
        diff = (bs_pos[:, None, None, :] - ue_pos[None, :, :, :])
        dist = np.linalg.norm(diff, axis=-1)
        dist = np.maximum(dist, 1.0)
        # Pathloss + shadowing
        X_sigma = self.rng.normal(0.0, self.shadowing, size=(self.num_bs, ue_pos.shape[0], ue_pos.shape[1]))
        pl_db = (self.pathloss_const_db + self.alpha_c * np.log10(dist / 1000.0) + X_sigma)
        G_path = 10.0 ** (-pl_db / 10.0)
        # Beamforming gain
        diff_true = ue_pos[None, :, :, :] - bs_pos[:, None, None, :]
        dist_true = np.maximum(np.linalg.norm(diff_true, axis=-1, keepdims=True), 1e-6)
        u_true = diff_true / dist_true
        if pred_ue_pos is ue_pos:
            u_beam = u_true
        else:
            diff_pred = pred_ue_pos[None, :, :, :] - bs_pos[:, None, None, :]
            dist_pred = np.maximum(np.linalg.norm(diff_pred, axis=-1, keepdims=True), 1e-6)
            u_beam = diff_pred / dist_pred
        inner_prod = np.sum(u_beam * u_true, axis=-1)
        inner_prod = np.clip(inner_prod, -1.0, 1.0)
        beam_gain = (self.g_max * np.abs(inner_prod) ** self.beam_q)
        # Small-scale fading
        h = (self.rng.standard_normal((self.num_bs, num_bwp, ue_pos.shape[0], ue_pos.shape[1], self.max_prb))
            + 1j * self.rng.standard_normal((self.num_bs, num_bwp, ue_pos.shape[0], ue_pos.shape[1], self.max_prb))
        ) / np.sqrt(2.0)
        G_fading = np.abs(h) ** 2
        # Effective gain
        comm_gain = (G_path[:, None, :, :, None] * beam_gain[:, None, :, :, None]
                     * self.g_ant * G_fading)
        comm_gain *= self.prb_mask[None, :, None, None, :]
        return comm_gain.astype(np.float32)
    def _get_sensing_channel_gain_flat(self, bs_pos, target_pos, pred_target_pos):
        """
        Compute effective sensing channel gain.
        Parameters
            bs_pos : (np.ndarray, [B,3]) BS coordinates.
            target_pos : (np.ndarray, [M,3]) True target positions.
            pred_target_pos : (np.ndarray, [M,3]) EKF predicted target positions used for beam steering.
        Returns
            sensing_gain : (np.ndarray, [B,W,M,R]) Effective sensing channel gain.
        """
        num_bwp = len(self.fStart)
        # BS -> Target distance
        diff = (bs_pos[:, None, :] - target_pos[None, :, :])
        dist = np.linalg.norm(diff, axis=-1)
        dist = np.maximum(dist, 1.0)
        # Radar path gain
        X_sigma = self.rng.normal(0.0, self.shadowing, size=(self.num_bs, self.num_targets))
        G_path = (self.wavelength ** 2 * self._compute_rcs_flat(bs_pos, target_pos) / ((4.0 * np.pi) ** 3 * dist ** 4) * \
            10.0 ** (-2.0 * X_sigma / 10.0))
        # Beamforming gain
        beam_gain = (self._compute_sensing_beamforming_gain_flat(bs_pos, target_pos, pred_target_pos))
        # Small-scale fading
        h = (self.rng.standard_normal((self.num_bs, num_bwp, self.num_targets, self.max_prb)) + \
            1j * self.rng.standard_normal((self.num_bs, num_bwp, self.num_targets, self.max_prb))) / np.sqrt(2.0)
        G_fading = np.abs(h) ** 2
        # Effective sensing gain
        sensing_gain = (G_path[:, None, :, None] * beam_gain[:, None, :, None] ** 2 * G_fading)
        sensing_gain *= self.prb_mask[None, :, None, :]
        return sensing_gain.astype(np.float32)
 
    def compute_c2s_interference(self, X_c):
        """
        Compute communication-to-sensing leakage.
        Parameters
            X_c : (np.ndarray, [B,W,S,U,R]) Communication allocation.
        Returns
            c2s_interf : (np.ndarray, [B,W,M,R]) Communication leakage seen by sensing receivers.
        """
        if X_c is None:
            return 0.0
        # Communication transmit power, shape [B,W,S,U,R]
        # Sum scheduling before broadcast power scaling: much smaller temporary.
        comm_power = X_c.sum(axis=(2, 3))
        comm_power *= self.c2s_eta0 * self._p_each32[None, :, None]
        # BLAS matrix multiply with preflattened spectral leakage matrix.
        leakage = (comm_power.reshape(X_c.shape[0], -1) @ self._c2s_2d)
        leakage = leakage.reshape(X_c.shape[0], len(self.bwp), self.max_prb)
        # Expand target dimension, shape [B,W,M,R]
        leakage = np.repeat(leakage[:,:,None,:], self.num_targets, axis=2)
        return leakage.astype(np.float32)

    def _compute_ibi_interference_flat(self, X_s, X_c, bs_position):
        """
        Compute inter-BS radar interference.
        Parameters
            X_s : (np.ndarray, [B,W,M,R]) Sensing allocation matrix.
            X_c : (np.ndarray | None, [B,W,S,U,R]) Communication allocation.
            bs_position : (np.ndarray, [B,3])
        Returns
            ibi_interf : (np.ndarray, [B,W,1,R]) Interference observed at each BS.
        """
        # Radar transmit power generated by sensing allocations.
        # Compute allocated PRB counts first, then scale by power per BWP.
        p_bs = X_s.sum(axis=2)  # [B,W,R]
        if X_c is not None:
            p_bs += X_c.sum(axis=(2, 3))
        p_bs *= self._p_each32[None, :, None]
        bs_position = np.asarray(bs_position, dtype=np.float32)
        B = p_bs.shape[0]
        # Pairwise BS distance.
        delta = (bs_position[:,None,:]- bs_position[None,:,:])
        dist = np.linalg.norm(delta, axis=-1)
        dist = np.maximum(dist, 1.0)
        # Free-space propagation.
        path_gain = (self.g_tx * self.g_rx * (self.wavelength / (4.0 * np.pi * dist)) ** 2)
        if self.shadowing > 0:
            shadow_db = self.rng.normal(0.0, self.shadowing, size=(B, B))
            path_gain *= (10.0 ** (shadow_db / 10.0))
        np.fill_diagonal(path_gain, 0.0)
        path_gain *= self.ibi_eta
        # Sum interference from all BSs.
        ibi_interf = np.einsum("ij,jwr->iwr", path_gain, p_bs)
        return ibi_interf[:, :, None, :].astype(np.float32)
 
    def _get_sensing_sinr_flat(self, X_s, X_c, bs_pos, target_pos, pred_target_pos=None, sensing_gain=None, ibi_interf=None):
        """
        Compute sensing SINR.
        Parameters
            X_s : (np.ndarray, [B,W,M,R]) Sensing allocation matrix.
            X_c : (np.ndarray, [B,W,S,U,R]) Communication allocation matrix.
            bs_pos : (np.ndarray, [B,3])
            target_pos : (np.ndarray, [M,3])
            pred_target_pos : (np.ndarray | None, [M,3])
            sensing_gain : (np.ndarray | None, [B,W,M,R]) Precomputed echo gain.
            ibi_interf : (np.ndarray | None, [B,W,1,R]) Precomputed inter-BS interference.
        Returns
            effective_sensing_sinr : (np.ndarray, [B,M])
            sensing_sinr_prb : (np.ndarray, [B,W,M,R])    
        """
        if sensing_gain is None:
            sensing_gain = self._get_sensing_channel_gain_flat(bs_pos, target_pos, pred_target_pos)
        noise_power_w = self._noise_sensing
        p_prb = self._p_each32[None, :, None, None]
        # Signal power, shape [B,W,M,R]
        signal_power = (X_s * sensing_gain * p_prb)
        # Communication leakage, shape [B,W,M,R]
        c2s_interf = self.compute_c2s_interference(X_c)
        # Clutter
        clutter_interf = self._compute_clutter_flat(bs_pos, target_pos)
        clutter_interf = clutter_interf[:, :, :, None]
        # Inter-BS interference, shape [B,W,M,R]
        if ibi_interf is None:
            ibi_interf = self._compute_ibi_interference_flat(X_s, X_c, bs_pos)
        total_interf = (noise_power_w + c2s_interf + ibi_interf + clutter_interf)
        sensing_sinr_prb = np.where(X_s > 0, signal_power / np.maximum(total_interf, 1e-16), 0.0).astype(np.float32)
        # Γ_{b,m}, sum over W (BWP) and R (PRB)
        effective_sensing_sinr = np.sum(sensing_sinr_prb, axis=(1, 3)).astype(np.float32)
        return (effective_sensing_sinr, sensing_sinr_prb)
    def _get_comm_sinr_flat(self, X_c, X_s, bs_pos, ue_pos, pred_ue_pos=None, comm_gain=None, ibi_interf=None):
        """Return communication SINR summed over PRBs and per PRB.
        Reuse precomputed gains and [B,W,1,R] IBI when supplied.
        Outputs: [B,W,S,U] and [B,W,S,U,R].
        """
        if comm_gain is None:
            comm_gain = self.get_comm_channel_gain(bs_pos, ue_pos, pred_ue_pos)
        if ibi_interf is None:
            ibi_interf = self._compute_ibi_interference_flat(X_s, X_c, bs_pos)
        signal = X_c * comm_gain * self.pEach[None, :, None, None, None]
        noise = self._noise_comm
        denominator = noise + ibi_interf[:, :, None, :, :]
        sinr = np.where(X_c > 0, signal / np.maximum(denominator, 1e-16), 0.0).astype(np.float32)
        return sinr.sum(axis=-1), sinr
    
    def _step_flat(self, X_c, X_s, bs_pos, ue_pos, target_pos, pred_target_pos=None, pred_ue_pos=None):
        """
        Simulate physical layer channel.
        Parameters
            X_c : (np.ndarray, [B,W,S,U,R]) Communication allocation.
            X_s : (np.ndarray, [B,W,M,R]) Sensing allocation.
            bs_pos : (np.ndarray, [B,3])
            ue_pos : (np.ndarray, [S,U,3])
            target_pos : (np.ndarray, [M,3])
            pred_target_pos : (np.ndarray | None, [M,3])
            pred_ue_pos : (np.ndarray | None, [S,U,3])
        Returns
            dict comm_gain: [B,W,S,U,R]
                sensing_gain: [B,W,M,R]
                effective_sensing_sinr: [B,M]
                sensing_sinr_prb: [B,W,M,R]
        """
        # =====================================
        # Communication channel gain
        # =====================================
        comm_gain = self.get_comm_channel_gain(
            bs_pos,
            ue_pos,
            pred_ue_pos
        )
        ibi_interf = self._compute_ibi_interference_flat(X_s, X_c, bs_pos)
        # =====================================
        # Sensing channel gain
        # =====================================
        sensing_gain = self._get_sensing_channel_gain_flat(
            bs_pos,
            target_pos,
            pred_target_pos
        )
        # =====================================
        # Sensing SINR
        # =====================================
        effective_sensing_sinr, sensing_sinr_prb = (
            self._get_sensing_sinr_flat(
                X_s=X_s,
                X_c=X_c,
                bs_pos=bs_pos,
                target_pos=target_pos,
                pred_target_pos=pred_target_pos,
                sensing_gain=sensing_gain,
                ibi_interf=ibi_interf,
            )
        )
        effective_comm_sinr, comm_sinr_prb = self._get_comm_sinr_flat(
            X_c, X_s, bs_pos, ue_pos, pred_ue_pos,
            comm_gain=comm_gain, ibi_interf=ibi_interf)
        return {
            "comm_gain": comm_gain,
            "comm_interference": np.broadcast_to(ibi_interf[:, :, None, :, :], comm_gain.shape).copy(),
            "effective_comm_sinr": effective_comm_sinr,
            "comm_sinr_prb": comm_sinr_prb,
            "sensing_gain": sensing_gain,
            "effective_sensing_sinr":
                effective_sensing_sinr,
            "sensing_sinr_prb":
                sensing_sinr_prb,
        }

    def reset(self, seed=None):
        self.rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
        self.rcs, self.Km = target_properties(self.target_settings, self.num_targets, seed)
    def _compute_rcs_flat(self, bs_pos, target_pos):
        target_pos = np.asarray(target_pos, dtype=float)
        if target_pos.shape != (self.num_targets, 3):
            raise ValueError("target_pos must be [num_target,3]")
        diff = target_pos[None, :, :] - np.asarray(bs_pos)[:, None, :]
        distance = np.maximum(np.linalg.norm(diff, axis=-1), 1e-9)
        cos_alpha = np.clip(diff[..., 2] / distance, -1., 1.)
        return np.maximum(self.rcs[None, :] * (1. + self.Km[None, :] * cos_alpha), 1e-12)
    def _compute_clutter_flat(self, bs_pos, target_pos):
        """
        Calculate the clutter between BSs and targets
        Returns
        -------
        clutter_power
            [B,W,N]
        """
        diff = (np.asarray(target_pos)[None,:,:] - np.asarray(bs_pos)[:,None,:])
        distance = np.maximum(np.linalg.norm(diff, axis=-1), 1.0)
        cnr_db = (self.clutter_cnr_ref_db - 10.0 * self.clutter_alpha * np.log10(distance/self.clutter_d_ref))
        cnr_lin = 10.0 ** (cnr_db / 10.0)
        clutter = (cnr_lin[:, None, :] * self._noise_by_bwp[None, :, None])
        return clutter.astype(np.float32)
    def _flat_positions(self, positions):
        array = np.asarray(positions)
        if array.shape != (*self.target_shape, 3):
            raise ValueError("target positions must be [ST,M,3]")
        return array.reshape(self.num_targets, 3)
    def _flat_allocation(self, allocation):
        array = np.asarray(allocation)
        if array.shape != (self.num_bs, len(self.bwp), *self.target_shape, self.max_prb):
            raise ValueError("sensing allocation must be [B,W,ST,M,R]")
        return array.reshape(self.num_bs, len(self.bwp), self.num_targets, self.max_prb)
    def compute_sensing_beamforming_gain(self, bs_pos, target_pos, pred_target_pos):
        gain = self._compute_sensing_beamforming_gain_flat(
            bs_pos, self._flat_positions(target_pos), self._flat_positions(pred_target_pos))
        return gain.reshape(self.num_bs, *self.target_shape)
    def compute_clutter(self, bs_pos, target_pos):
        clutter = self._compute_clutter_flat(bs_pos, self._flat_positions(target_pos))
        return clutter.reshape(self.num_bs, len(self.bwp), *self.target_shape)
    def get_sensing_channel_gain(self, bs_pos, target_pos, pred_target_pos):
        gain = self._get_sensing_channel_gain_flat(
            bs_pos, self._flat_positions(target_pos), self._flat_positions(pred_target_pos))
        return gain.reshape(self.num_bs, len(self.bwp), *self.target_shape, self.max_prb)
    def compute_ibi_interference(self, X_s, X_c, bs_position):
        return self._compute_ibi_interference_flat(self._flat_allocation(X_s), X_c, bs_position)
    def get_sensing_sinr(self, X_s, X_c, bs_pos, target_pos, pred_target_pos=None,
                         sensing_gain=None, ibi_interf=None):
        effective, per_prb = self._get_sensing_sinr_flat(
            self._flat_allocation(X_s), X_c, bs_pos, self._flat_positions(target_pos),
            None if pred_target_pos is None else self._flat_positions(pred_target_pos),
            None if sensing_gain is None else self._flat_allocation(sensing_gain), ibi_interf)
        return (effective.reshape(self.num_bs, *self.target_shape),
                per_prb.reshape(self.num_bs, len(self.bwp), *self.target_shape, self.max_prb))
    def get_comm_sinr(self, X_c, X_s, bs_pos, ue_pos, pred_ue_pos=None,
                      comm_gain=None, ibi_interf=None):
        return self._get_comm_sinr_flat(X_c, self._flat_allocation(X_s), bs_pos,
                                       ue_pos, pred_ue_pos, comm_gain, ibi_interf)
    def step(self, X_c, X_s, bs_pos, ue_pos, target_pos, pred_target_pos=None, pred_ue_pos=None):
        """PHY boundary: X_s [B,W,ST,M,R], positions [ST,M,3]."""
        result = self._step_flat(
            X_c, self._flat_allocation(X_s), bs_pos, ue_pos,
            self._flat_positions(target_pos),
            None if pred_target_pos is None else self._flat_positions(pred_target_pos), pred_ue_pos)
        for name in ("sensing_gain", "sensing_sinr_prb"):
            if name in result:
                result[name] = result[name].reshape(self.num_bs, len(self.bwp), *self.target_shape, self.max_prb)
        result["effective_sensing_sinr"] = result["effective_sensing_sinr"].reshape(self.num_bs, *self.target_shape)
        return result
    def compute_rcs(self, bs_pos, target_pos):
        return self._compute_rcs_flat(bs_pos, self._flat_positions(target_pos)).reshape(self.num_bs, *self.target_shape)
