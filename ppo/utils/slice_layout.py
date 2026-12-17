"""Resource slices and their target/UE destinations, sensing slices first."""

import numpy as np


class SliceLayout:
    def __init__(self, system):
        self.num_sensing = system["num_sensing_slices"]
        self.targets_per_slice = system["num_target"]
        if (isinstance(self.num_sensing, bool)
                or not isinstance(self.num_sensing, int)
                or self.num_sensing <= 0):
            raise ValueError("num_sensing_slices must be a positive integer")
        if (isinstance(self.targets_per_slice, bool)
                or not isinstance(self.targets_per_slice, int) or self.targets_per_slice <= 0):
            raise ValueError("num_target must be a positive integer counting targets per slice")
        targets = self.num_sensing * self.targets_per_slice
        self.target_shape = (self.num_sensing, self.targets_per_slice)
        self.num_targets = targets
        self.num_communication = system["num_embb"] + system["num_urllc"]
        self.num_slices = self.num_sensing + self.num_communication
        # Global destination IDs use slice-major target order.
        self.target_slices = np.arange(targets) * self.num_sensing // targets
        destinations = [self.num_slices, *self.target_slices.tolist()]
        for s in range(self.num_communication):
            count = system["num_ue_1embb"] if s < system["num_embb"] else system["num_ue_1urllc"]
            destinations.extend([self.num_sensing + s] * count)
        self.destination_slices = np.asarray(destinations, dtype=np.int64)

    def prb_counts(self, sensing, communication):
        """Count usage from grouped sensing [B,W,ST,M,R] or a flattened work array."""
        sensing = np.asarray(sensing)
        if sensing.ndim == 5:
            if sensing.shape[2:4] != self.target_shape:
                raise ValueError("sensing allocation must match [ST,M]")
            sensing = sensing.reshape(*sensing.shape[:2], self.num_targets, sensing.shape[-1])
        elif sensing.ndim != 4 or sensing.shape[2] != self.num_targets:
            raise ValueError("sensing allocation has an invalid target dimension")
        sensing_counts = np.stack([
            sensing[:, :, self.target_slices == s, :].sum(axis=(2, 3))
            for s in range(self.num_sensing)
        ], axis=2)
        return np.concatenate((sensing_counts, communication.sum(axis=(3, 4))), axis=2)
