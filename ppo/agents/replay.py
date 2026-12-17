"""Replay storage with copy isolation and checkpointable contents."""
from collections.abc import Sequence
import copy
import random
import numpy as np
import torch


class _RingStorage(Sequence):
    """Chronological, indexable ring buffer for O(1) random-access sampling."""

    def __init__(self, capacity, items=()):
        self.maxlen = capacity
        self._items = []
        self._start = 0
        for item in items:
            self.append(item)

    def append(self, item):
        if len(self._items) < self.maxlen:
            self._items.append(item)
        else:
            self._items[self._start] = item
            self._start = (self._start + 1) % self.maxlen

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        n = len(self._items)
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(n))]
        if not isinstance(index, int):
            raise TypeError("Replay index must be an integer or slice")
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("Replay index out of range")
        return self._items[(self._start + index) % n]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.buffer = _RingStorage(self.capacity)

    def push(self, *transition):
        self.buffer.append(tuple(np.array(value, copy=True) for value in transition))

    def sample(self, batch_size, device):
        # Unlike random.sample(list(deque), k), no O(capacity) list copy.
        batch = [self.buffer[i] for i in random.sample(range(len(self.buffer)), batch_size)]
        return tuple(
            torch.as_tensor(np.stack(column), dtype=torch.float32, device=device)
            for column in zip(*batch)
        )

    def state_dict(self):
        return {"capacity": self.capacity, "items": copy.deepcopy(list(self.buffer))}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or len(state["items"]) > self.capacity:
            raise ValueError("Replay capacity differs from checkpoint")
        self.buffer = _RingStorage(self.capacity, copy.deepcopy(state["items"]))

    def __len__(self):
        return len(self.buffer)
