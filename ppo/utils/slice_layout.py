"""Resource slices and their target/UE destinations, sensing slices first."""

import numpy as np


class SliceLayout:
    def __init__(self, system):
        targets = system["num_target"]
        self.num_sensing = system.get("num_sensing_slices", targets)
        if (isinstance(self.num_sensing, bool)
                or not isinstance(self.num_sensing, int)
                or not 1 <= self.num_sensing <= targets):
            raise ValueError("num_sensing_slices must be an integer between 1 and num_target")
        self.num_communication = system["num_embb"] + system["num_urllc"]
        self.num_slices = self.num_sensing + self.num_communication
        # Older configs assign one slice per target; a single slice groups all targets.
        self.target_slices = np.arange(targets) * self.num_sensing // targets
        destinations = [self.num_slices, *self.target_slices.tolist()]
        for s in range(self.num_communication):
            count = system["num_ue_1embb"] if s < system["num_embb"] else system["num_ue_1urllc"]
            destinations.extend([self.num_sensing + s] * count)
        self.destination_slices = np.asarray(destinations, dtype=np.int64)

    def prb_counts(self, sensing, communication):
        """Count shared slice usage from X_s [B,W,M,R] and X_c [B,W,S,U,R]."""
        sensing_counts = np.stack([
            sensing[:, :, self.target_slices == s, :].sum(axis=(2, 3))
            for s in range(self.num_sensing)
        ], axis=2)
        return np.concatenate((sensing_counts, communication.sum(axis=(3, 4))), axis=2)
