
import numpy as np
from ppo.utils.slice_layout import SliceLayout
from comUtils.physical_parameters import target_properties
from typing import Dict, List, Optional
import math


SPEED_OF_LIGHT_M_S = 3.0e8
BOLTZMANN_K = 1.38e-23
TEMPERATURE_K = 290.0


# =============================================================================
# BaseStation
# =============================================================================
class BaseStation:
    """
    Base Station (BS).
    """

    def __init__(
        self,
        bs_id: int,
        position: np.ndarray,
        max_tx_power_w: float = 2.0
    ):
        self.bs_id = int(bs_id)
        self.position = np.asarray(position, dtype=np.float64)
        self.max_tx_power_w = float(max_tx_power_w)

    def __repr__(self) -> str:
        return (
            f"BaseStation(id={self.bs_id}, "
            f"pos={self.position.tolist()}, "
            f"P_max={self.max_tx_power_w:.2f}W)"
        )


# =============================================================================
# UserEquipment
# =============================================================================
class UserEquipment:
    """
    Communication UE with mobility support.

    position:
        [x, y, z] (m)

    velocity:
        [vx, vy, vz] (m/s)

    serving_bs_id:
        ID of serving BS.
    """

    def __init__(
        self,
        ue_id: int,
        slice_id: int,
        service_type: str,
        position: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        serving_bs_id: int = 0
    ):
        self.ue_id = int(ue_id)
        self.slice_id = int(slice_id)
        self.service_type = str(service_type)

        self.position = np.asarray(
            position, dtype=np.float64
        )

        if velocity is None:
            velocity = np.zeros(3, dtype=np.float64)

        self.velocity = np.asarray(
            velocity, dtype=np.float64
        )

        self.serving_bs_id = int(serving_bs_id)

    def __repr__(self):
        return (
            f"UE(id={self.ue_id}, "
            f"pos={np.round(self.position, 2).tolist()}, "
            f"vel={np.round(self.velocity, 2).tolist()}, "
            f"serving_BS={self.serving_bs_id})"
        )


# =============================================================================
# SensingTarget
# =============================================================================
class SensingTarget:
    """
    Sensing target with 6D state:

    [x, y, z, vx, vy, vz]
    """

    def __init__(
        self,
        target_id: int,
        state: np.ndarray,
        rcs: float = 1.0,
        init_aoi: int = 0
    ):
        self.target_id = int(target_id)
        self.state = np.asarray(state, dtype=np.float64)
        self.rcs = float(rcs)
        self.aoi = int(init_aoi)

    @property
    def position(self) -> np.ndarray:
        return self.state[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:]

    def __repr__(self):
        return (
            f"SensingTarget(id={self.target_id}, "
            f"pos={np.round(self.position, 1).tolist()}, "
            f"vel={np.round(self.velocity, 2).tolist()}, "
            f"aoi={self.aoi})"
        )


# =============================================================================
# Scenario
# =============================================================================
class Scenario:
    """
    Multi-BS ISAC scenario.

    Communication:
        UE mobility: Stable / Low / High.

    Sensing:
        CV mobility + Gaussian process noise
        + boundary reflection.

    EKF:
        Constant Velocity model.
    """

    # Mobility configuration
    MOBILITY_SPEEDS = {
        "stable": (0.0, 0.0),
        "low": (1.0, 5.0),
        "high": (30.0, 60.0)
    }

    def __init__(
        self,
        cfg_system: dict,
        cfg_ekf: Optional[dict] = None,
        cfg_mappo: Optional[dict] = None,
        seed: int = 42,
        mobility_scenario: str = "stable"
    ):

        self.rng = np.random.default_rng(seed)

        sp = cfg_system.get(
            "system_parameters", cfg_system
        )

        # =====================================================
        # 1. System dimensions
        # =====================================================
        self.B = int(sp.get("num_bs", 6))

        self.num_embb_slices = int(sp["num_embb"])
        self.num_urllc_slices = int(sp["num_urllc"])

        self.num_ue_1embb = int(sp["num_ue_1embb"])
        self.num_ue_1urllc = int(sp["num_ue_1urllc"])

        self.num_slices = (
            self.num_embb_slices +
            self.num_urllc_slices
        )

        self.num_ues_max = max(
            self.num_ue_1embb,
            self.num_ue_1urllc
        )

        self.num_sensing_slices = int(
            sp.get("num_sensing_slices", sp["num_target"])
        )

        self.K = (
            self.num_embb_slices * self.num_ue_1embb
            + self.num_urllc_slices * self.num_ue_1urllc
        )

        self.target_shape = SliceLayout(sp).target_shape
        self.M = int(np.prod(self.target_shape))

        self.slice_type = np.concatenate([
            np.zeros(self.num_embb_slices, dtype=np.int32),
            np.ones(self.num_urllc_slices, dtype=np.int32)
        ])

        self.embb_slice_idx = np.where(
            self.slice_type == 0
        )[0]

        self.urllc_slice_idx = np.where(
            self.slice_type == 1
        )[0]

        self.nPrb = list(sp.get("nPrb"))
        self.max_prb = max(self.nPrb)

        self.bw = list(sp.get("bwp"))

        self.bw_bs_hz = (
            float(sp.get("bandwidth_mhz_bs", 20.0))
            * 1e6
        )

        # =====================================================
        # 2. Radio parameters
        # =====================================================
        self.prb_bw_hz = (
            float(sp.get("prbBW", 180)) * 1e3
        )

        self.bw_hz = [
            self.prb_bw_hz * 2**w
            for w in self.bw
        ]

        self.fc_hz = (
            float(sp.get("carrier_frequency_ghz", 3.5))
            * 1e9
        )

        self.dt = (
            float(sp["slot_duration_ms"]) * 1e-3
        )

        self.lambda_m = (
            SPEED_OF_LIGHT_M_S / self.fc_hz
        )

        self.pEachBWP = (
            np.asarray(sp["pEach"], dtype=float) * 1e-3
        )

        self.p_max_w = float(
            np.dot(self.pEachBWP, self.nPrb)
        )

        # Thermal noise
        if "noise_power_per_prb_watt" in sp:

            self.sigma2_w = float(
                sp["noise_power_per_prb_watt"]
            )

        else:

            n0_dbm_hz = float(
                sp.get("noise_psd_dbm_hz", -174.0)
            )

            nf_db = float(
                sp.get("noise_figure_db", 7.0)
            )

            sigma2_dbm = (
                n0_dbm_hz
                + nf_db
                + 10.0 * np.log10(self.prb_bw_hz)
            )

            self.sigma2_w = (
                10.0 ** (sigma2_dbm / 10.0) * 1e-3
            )

        # =====================================================
        # 3. Channel and interference
        # =====================================================
        ci = sp.get("channel_and_interference", {})

        self.shadowing_std_db = float(
            ci.get("shadowing_std_db", 6.0)
        )

        self.target_settings = ci

        self.rcs_sqm, self.Km = target_properties(
            ci, self.M, seed
        )

        self.num_antennas_bs = int(
            ci.get("num_antennas_bs", 64)
        )

        self.eta0_c2s = float(
            ci.get("c2s_leakage_eta0", 1e-3)
        )

        self.alpha_c2s = float(
            ci.get("c2s_leakage_alpha", 1.0)
        )

        self.s2c_leakage = float(
            ci.get("s2c_leakage_factor", 1e-2)
        )

        self.eta_ibi = float(
            ci.get("ibi_coupling_eta", 1e-2)
        )

        # =====================================================
        # 4. UE parameters
        # =====================================================
        ue_cfg = sp.get("ue_parameters", {})

        self.ue_ant_gain_lin = float(
            ue_cfg.get("antenna_gain_rx_linear", 1.0)
        )

        self.ue_min_dist_bs = float(
            ue_cfg.get("min_distance_to_bs_m", 10.0)
        )

        # =====================================================
        # 5. UE mobility configuration
        # =====================================================
        self.mobility_scenario = mobility_scenario.lower()

        if self.mobility_scenario not in self.MOBILITY_SPEEDS:
            raise ValueError(
                f"Unknown mobility scenario: "
                f"{mobility_scenario}. "
                f"Choose from {list(self.MOBILITY_SPEEDS.keys())}"
            )

        (
            self.ue_speed_min,
            self.ue_speed_max
        ) = self.MOBILITY_SPEEDS[self.mobility_scenario]

        # =====================================================
        # 6. Spatial scenario
        # =====================================================
        sc = sp.get("scenario", {})

        self.area_x = float(
            sc.get("area_size_x_m", 500.0)
        )

        self.area_y = float(
            sc.get("area_size_y_m", 500.0)
        )

        self.area_z = float(
            sc.get("area_size_z_m", 100.0)
        )

        self.d_max = float(
            sc.get(
                "diagonal_max_m",
                math.sqrt(
                    self.area_x**2
                    + self.area_y**2
                    + self.area_z**2
                )
            )
        )

        self.bs_h = float(
            sc.get("bs_height_m", 25.0)
        )

        self.ue_h = float(
            sc.get("ue_height_m", 1.5)
        )

        self.tgt_h_min = float(
            sc.get("target_height_min_m", 10.0)
        )

        self.tgt_h_max = float(
            sc.get("target_height_max_m", 50.0)
        )

        self.tgt_v_min = float(
            sc.get("target_velocity_min_mps", 0.0)
        )

        self.tgt_v_max = float(
            sc.get("target_velocity_max_mps", 60.0)
        )

        # =====================================================
        # 7. EKF Constant Velocity model
        # =====================================================
        dt = self.dt

        self.F = np.block([
            [np.eye(3), dt * np.eye(3)],
            [np.zeros((3, 3)), np.eye(3)]
        ])

        q_s = 0.4

        if cfg_ekf is not None:

            ekf_p = cfg_ekf.get(
                "ekf_parameters", cfg_ekf
            )

            q_s = float(
                ekf_p.get(
                    "process_noise", {}
                ).get(
                    "continuous_noise_spectral_density",
                    0.4
                )
            )

        self.q_s = q_s

        self.Q_m = q_s * np.block([
            [
                (dt**3 / 3.0) * np.eye(3),
                (dt**2 / 2.0) * np.eye(3)
            ],
            [
                (dt**2 / 2.0) * np.eye(3),
                dt * np.eye(3)
            ]
        ])

        # =====================================================
        # 8. Initialize entities
        # =====================================================
        self.base_stations = self._init_base_stations()
        self.ues = self._init_ues()
        self.targets = self._init_targets()

        self.current_slot = 0

    # =========================================================
    # Initialize BS
    # =========================================================
    def _init_base_stations(self) -> List[BaseStation]:

        bs_list = []

        if self.B == 6:

            positions = [
                [
                    self.area_x * 0.5,
                    self.area_y * 0.5,
                    self.bs_h
                ],
                [
                    self.area_x * 0.2,
                    self.area_y * 0.2,
                    self.bs_h
                ],
                [
                    self.area_x * 0.8,
                    self.area_y * 0.2,
                    self.bs_h
                ],
                [
                    self.area_x * 0.2,
                    self.area_y * 0.8,
                    self.bs_h
                ],
                [
                    self.area_x * 0.8,
                    self.area_y * 0.8,
                    self.bs_h
                ]
            ]

        else:

            r_ring = min(
                self.area_x,
                self.area_y
            ) * 0.35

            angles = np.linspace(
                0,
                2 * np.pi,
                self.B,
                endpoint=False
            )

            positions = [
                [
                    self.area_x * 0.5 + r_ring * np.cos(a),
                    self.area_y * 0.5 + r_ring * np.sin(a),
                    self.bs_h
                ]
                for a in angles
            ]

        for b_idx, pos in enumerate(positions):

            bs_list.append(
                BaseStation(
                    bs_id=b_idx,
                    position=np.array(
                        pos, dtype=np.float64
                    ),
                    max_tx_power_w=self.p_max_w
                )
            )

        return bs_list

    # =========================================================
    # Initialize UE
    # =========================================================
    def _init_ues(self):

        ue_matrix = []

        bs_positions = self.get_bs_positions()

        ue_id = 0

        for s in range(self.num_slices):

            num_ue_per_slice = (
                self.num_ue_1embb
                if self.slice_type[s] == 0
                else self.num_ue_1urllc
            )

            service_type = (
                "embb"
                if self.slice_type[s] == 0
                else "urllc"
            )

            slice_users = []

            for u in range(num_ue_per_slice):

                # Select serving BS
                serving_bs_id = int(
                    self.rng.integers(0, self.B)
                )

                serving_bs_pos = bs_positions[
                    serving_bs_id
                ]

                # Find valid initial position
                for attempt in range(10000):

                    if self.mobility_scenario == "stable":

                        distance = self.rng.uniform(
                            500.0,500.0
                        )

                        theta = self.rng.uniform(
                            0.0, 2.0 * np.pi
                        )

                        x = (
                            serving_bs_pos[0]
                            + distance * np.cos(theta)
                        )

                        y = (
                            serving_bs_pos[1]
                            + distance * np.sin(theta)
                        )

                    else:

                        x = self.rng.uniform(
                            0.0, self.area_x
                        )

                        y = self.rng.uniform(
                            0.0, self.area_y
                        )

                    # Check area boundaries
                    if not (
                        0.0 <= x <= self.area_x
                        and 0.0 <= y <= self.area_y
                    ):
                        continue

                    candidate = np.array([x, y])

                    # Check minimum BS distance
                    distances = np.linalg.norm(
                        bs_positions[:, :2] - candidate,
                        axis=1
                    )

                    if np.all(
                        distances >= self.ue_min_dist_bs
                    ):
                        break

                else:

                    raise RuntimeError(
                        "Unable to initialize UE. "
                        "Check area dimensions and "
                        "BS distance constraints."
                    )

                position = np.array(
                    [x, y, self.ue_h],
                    dtype=np.float64
                )

                # Initialize velocity
                if self.mobility_scenario == "stable":

                    velocity = np.zeros(
                        3, dtype=np.float64
                    )

                else:

                    speed = self.rng.uniform(
                        self.ue_speed_min,
                        self.ue_speed_max
                    )

                    direction = self.rng.uniform(
                        0.0,
                        2.0 * np.pi
                    )

                    velocity = np.array([
                        speed * np.cos(direction),
                        speed * np.sin(direction),
                        0.0
                    ], dtype=np.float64)

                ue = UserEquipment(
                    ue_id=ue_id,
                    slice_id=s,
                    service_type=service_type,
                    position=position,
                    velocity=velocity,
                    serving_bs_id=serving_bs_id
                )

                slice_users.append(ue)

                ue_id += 1

            ue_matrix.append(slice_users)

        return ue_matrix

    # =========================================================
    # Initialize sensing targets
    # =========================================================
    def _init_targets(self) -> List[SensingTarget]:

        target_list = []

        for m in range(self.M):

            x_m = self.rng.uniform(
                0.0, self.area_x
            )

            y_m = self.rng.uniform(
                0.0, self.area_y
            )

            z_m = self.rng.uniform(
                self.tgt_h_min,
                self.tgt_h_max
            )

            v_mag = self.rng.uniform(
                self.tgt_v_min,
                self.tgt_v_max
            )

            theta = self.rng.uniform(
                0.0, 2.0 * np.pi
            )

            vx_m = v_mag * np.cos(theta)
            vy_m = v_mag * np.sin(theta)

            vz_m = self.rng.uniform(
                -0.5, 0.5
            )

            state_m = np.array([
                x_m, y_m, z_m,
                vx_m, vy_m, vz_m
            ], dtype=np.float64)

            target_list.append(
                SensingTarget(
                    target_id=m,
                    state=state_m,
                    rcs=self.rcs_sqm[m],
                    init_aoi=0
                )
            )

        return target_list

    # =========================================================
    # Reset
    # =========================================================
    def reset(self, seed: Optional[int] = None) -> Dict:

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.rcs_sqm, self.Km = target_properties(
            self.target_settings,
            self.M,
            seed
        )

        self.ues = self._init_ues()
        self.targets = self._init_targets()

        self.current_slot = 0

        return {
            "slot": 0,
            "target_states": self.get_target_states(),
            "bs_positions": self.get_bs_positions(),
            "ue_positions": self.get_ue_positions(),
            "ue_velocities": self.get_ue_velocities(),
            "ue_mask": self.get_ue_mask(),
            "aoi": self.get_aoi()
        }

    # =========================================================
    # Update UE mobility
    # =========================================================
    def step_ues(self) -> None:

        if self.mobility_scenario == "stable":
            return

        dt = self.dt

        for users in self.ues:

            for ue in users:

                # Update position
                new_position = (
                    ue.position + ue.velocity * dt
                )

                # Boundary reflection
                for axis, lo, hi in (
                    (0, 0.0, self.area_x),
                    (1, 0.0, self.area_y)
                ):

                    length = hi - lo

                    relative_pos = (
                        (new_position[axis] - lo)
                        % (2.0 * length)
                    )

                    if relative_pos <= length:

                        new_position[axis] = (
                            lo + relative_pos
                        )

                    else:

                        new_position[axis] = (
                            hi - (relative_pos - length)
                        )

                        ue.velocity[axis] *= -1.0

                ue.position = new_position

    # =========================================================
    # Update sensing targets
    # =========================================================
    def step_targets(self) -> None:

        for tgt in self.targets:

            noise = self.rng.multivariate_normal(
                np.zeros(6),
                self.Q_m
            )

            state = (
                self.F @ tgt.state + noise
            )

            for axis, lo, hi in (
                (0, 0.0, self.area_x),
                (1, 0.0, self.area_y),
                (2, self.tgt_h_min, self.tgt_h_max)
            ):

                if state[axis] < lo or state[axis] > hi:

                    state[axis + 3] *= -1.0

                    state[axis] = np.clip(
                        state[axis],
                        lo,
                        hi
                    )

            tgt.state = state

        self.current_slot += 1

    # =========================================================
    # Getters
    # =========================================================
    def get_bs_positions(self) -> np.ndarray:

        return np.stack([
            bs.position
            for bs in self.base_stations
        ])

    def get_ue_positions(self) -> np.ndarray:

        ue_pos = np.zeros(
            (
                self.num_slices,
                self.num_ues_max,
                3
            ),
            dtype=np.float32
        )

        for s, users in enumerate(self.ues):

            for u, ue in enumerate(users):

                ue_pos[s, u] = ue.position

        return ue_pos

    def get_ue_velocities(self) -> np.ndarray:

        ue_vel = np.zeros(
            (
                self.num_slices,
                self.num_ues_max,
                3
            ),
            dtype=np.float32
        )

        for s, users in enumerate(self.ues):

            for u, ue in enumerate(users):

                ue_vel[s, u] = ue.velocity

        return ue_vel

    def get_ue_mask(self):

        ue_mask = np.zeros(
            (
                self.num_slices,
                self.num_ues_max
            ),
            dtype=np.float32
        )

        for s, users in enumerate(self.ues):

            ue_mask[s, :len(users)] = 1.0

        return ue_mask

    def get_target_states(self) -> np.ndarray:

        return np.stack([
            tgt.state
            for tgt in self.targets
        ]).reshape(
            *self.target_shape,
            6
        )

    def get_target_positions(self) -> np.ndarray:

        return np.stack([
            tgt.position
            for tgt in self.targets
        ]).reshape(
            *self.target_shape,
            3
        )

    def get_aoi(self) -> np.ndarray:

        return np.array(
            [
                tgt.aoi
                for tgt in self.targets
            ],
            dtype=np.float64
        ).reshape(self.target_shape)

    def get_distance_bs_target(self) -> np.ndarray:

        bs_pos = self.get_bs_positions()
        tgt_pos = self.get_target_positions()

        return np.linalg.norm(
            bs_pos[:, None, None, :]
            - tgt_pos[None, :, :, :],
            axis=3
        )

    def get_distance_bs_ue(self) -> np.ndarray:

        bs_pos = self.get_bs_positions()
        ue_pos = self.get_ue_positions()

        distance = np.linalg.norm(
            bs_pos[:, None, None, :]
            - ue_pos[None, :, :, :],
            axis=-1
        )

        return distance.astype(np.float32)

    def get_process_noise_cov(self):

        return self.Q_m.copy()

    def __repr__(self) -> str:

        return (
            f"Scenario("
            f"B={self.B}, "
            f"S={self.num_slices}, "
            f"K={self.K}, "
            f"M={self.M}, "
            f"W={len(self.nPrb)}, "
            f"Rmax={self.max_prb}, "
            f"mobility={self.mobility_scenario}, "
            f"slot={self.current_slot})"
        )
