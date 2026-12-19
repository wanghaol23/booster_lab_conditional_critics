# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size buffer to store experience tuples (with optional conditioning vectors)."""

    def __init__(self, obs_dim, buffer_size, device, cond_dim: int = 0):
        """Initialize a ReplayBuffer object.
        Arguments:
            buffer_size (int): maximum size of buffer
            cond_dim (int): optional dimension of per-step conditioning vector (e.g. K=6 mode weights)
        """
        self.states = torch.zeros(buffer_size, obs_dim).to(device)
        self.cond_dim = int(cond_dim)
        self.conds = torch.zeros(buffer_size, self.cond_dim).to(device) if self.cond_dim > 0 else None
        self.buffer_size = buffer_size
        self.device = device

        self.step = 0
        self.num_samples = 0

    def insert(self, states, conds=None):
        """Add new states (and optional conditioning vectors) to memory."""

        num_states = states.shape[0]
        start_idx = self.step
        end_idx = self.step + num_states
        if end_idx > self.buffer_size:
            split = self.buffer_size - self.step
            self.states[self.step:self.buffer_size] = states[:split].clone()
            self.states[:end_idx - self.buffer_size] = states[split:].clone()
            if self.conds is not None and conds is not None:
                self.conds[self.step:self.buffer_size] = conds[:split].clone()
                self.conds[:end_idx - self.buffer_size] = conds[split:].clone()
        else:
            self.states[start_idx:end_idx] = states.clone()
            if self.conds is not None and conds is not None:
                self.conds[start_idx:end_idx] = conds.clone()

        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_states) % self.buffer_size

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for _ in range(num_mini_batch):
            sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size)
            yield (self.states[sample_idxs].to(self.device))

    def feed_forward_generator_with_cond(self, num_mini_batch, mini_batch_size):
        if self.conds is None:
            raise RuntimeError("ReplayBuffer was initialized without cond_dim > 0.")
        for _ in range(num_mini_batch):
            sample_idxs = torch.randint(0, self.num_samples, (mini_batch_size,), device=self.device)
            yield self.states[sample_idxs], self.conds[sample_idxs]
