import numpy as np
from comUtils.physical_parameters import aperture_choices
from comUtils.common import wrap_angle 


class BSMeasurement:
    """
    This class is in each BS, implementing the measurement based on the aggregated SINR
    Argument :
        ekf_config : (dict) configuration for EKF system
            state_dim : (int) number of state's dimension
            measurement_dim : (int) number of measurement's dimension
            gamma_0 : (float) reference SINR
            sigma_r_0 : (float) reference range variance
            sigma_theta_0 : (float) reference azumuth variance
            sigma_phi_0 : (float) reference elevation variance
            ap_theta_ratio : (float) ratio between aperture of the BS and reference on azimuth
            ap_phi_ratio : (float) ratio between aperture of the BS and reference on elevation
    """
    def __init__(self, bs_id, ekf_config, seed=42):

        self.bs_id = bs_id
        self.state_dim = ekf_config["state_dim"]
        self.measurement_dim = ekf_config["measurement_dim"]
        self.bs_position = []
        # Reuse the constant zero-mean vector for repeated measurements.
        self._noise_mean = np.zeros(3, dtype=float)

        self.gamma_ref = float(ekf_config["measurement_noise"]["gamma_0_linear"])

        self.sigma_r_0 = ekf_config["measurement_noise"]["sigma_range_0"]
        self.sigma_theta_0 = ekf_config["measurement_noise"]["sigma_azimuth_0_rad"]
        self.sigma_phi_0 = ekf_config["measurement_noise"]["sigma_elevation_0_rad"]

        aperture = ekf_config["measurement_noise"]["aperture"]
        self.ap_theta_choices = aperture_choices(aperture["d_ap_theta_ratio"], "d_ap_theta_ratio")
        self.ap_phi_choices = aperture_choices(aperture["d_ap_phi_ratio"], "d_ap_phi_ratio")
        self.reset(seed)
        noise_config = ekf_config["measurement_noise"]
        # PyYAML may load scientific notation without an exponent sign as text.
        self.range_variance_bounds = (
            float(noise_config["min_range_variance"]),
            float(noise_config["max_range_variance"]),
        )
        self.angle_variance_bounds = (
            float(noise_config["min_angle_variance"]),
            float(noise_config["max_angle_variance"]),
        )

    def reset(self, seed=None):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, self.bs_id)))
        self.ap_theta_ratio = float(rng.choice(self.ap_theta_choices))
        self.ap_phi_ratio = float(rng.choice(self.ap_phi_choices))

    def update_bs_pos(self, bs_pos):
        """
        Only update BS position
        Parameter:
            bs_pos : (float)[3] BS's position
        """
        self.bs_position = bs_pos

    def measurement_function(self, target_state):
        """
        Convert the true target state into ideal range, azimuth, and elevation measurements.
        Argument: 
            target_state (float)[6] : state of the target
        Return:
            measurement (float)[3] : state of the target (with range, azimuth, elevation)
        """
        # Check the number of state's direction
        if (len(target_state) == self.state_dim):
            x, y, z = target_state[:3]
            xb, yb, zb = self.bs_position
            dx = x - xb
            dy = y - yb
            dz = z - zb

            horizontal_sq = dx**2 + dy**2
            horizontal_distance = np.sqrt(horizontal_sq)
            range_ = np.sqrt(horizontal_sq + dz**2)
            azimuth = np.arctan2(dy, dx)
            elevation = np.arctan2(dz, horizontal_distance)

        return np.array([range_, azimuth, elevation])

    def measurement_covariance(self, sensing_sinr):
        """
        Return measurement noise covariance R of the measurement.
        SINR must > 0 (= 0 -> not sense -> not calculate)
        Argument : 
            sensing_sinr (float) : effective SINR
        Return :
            R covariance (np.diag[3][3]) : covariance of the measurement.
        """
        if not np.isfinite(sensing_sinr) or sensing_sinr <= 0:
            raise ValueError("sensing_sinr must be finite and positive to generate a measurement")
        else :
            # The channel returns float32 SINR; divide in float64 before clipping
            # so a tiny positive SINR cannot overflow the intermediate ratio.
            sinr_ratio = self.gamma_ref / float(sensing_sinr)

            sigma_r_sq = np.clip(self.sigma_r_0 ** 2 * sinr_ratio, *self.range_variance_bounds)

            sigma_theta_sq = np.clip(self.sigma_theta_0 ** 2 * (sinr_ratio / self.ap_theta_ratio ** 2), *self.angle_variance_bounds)

            sigma_phi_sq = np.clip(self.sigma_phi_0 ** 2 * (sinr_ratio / self.ap_phi_ratio ** 2), *self.angle_variance_bounds)

            return np.diag([sigma_r_sq, sigma_theta_sq, sigma_phi_sq])
    
    def gen_meas(self, target_state, sensing_sinr, rng=None):
        """
        Generate a noisy sensing measurement.
        Argument : 
            target_state (float)[6] : state of the target
            sensing_sinr (float) : effective SINR
        Return : 
            measurement (float)[3] : measurement result (with noise)
            R (float)[3][3] : covariance matrix
        """
        true_measurement = self.measurement_function(target_state)

        R = self.measurement_covariance(sensing_sinr)

        noise = (np.random if rng is None else rng).multivariate_normal(
            mean=self._noise_mean, cov=R)

        measurement = true_measurement + noise

        # Wrap azimuth and elevation to (-pi, pi].
        measurement[1] = wrap_angle(measurement[1])
        measurement[2] = wrap_angle(measurement[2])

        return measurement, R
