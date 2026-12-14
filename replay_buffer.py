#! /usr/bin/python3

# Prioritized Experience Replay (Schaul et al., 2015): proportional
# prioritization with a sum tree for O(log n) sampling, plus importance
# sampling (IS) weights to correct the bias introduced by non-uniform
# sampling.
#
# Priority signal: |v - z| (value prediction error), computed by the caller
# from the pre-update network outputs; new samples enter with the current
# max priority so they are sampled at least once soon.

import random
import numpy as np

# Array-based binary sum tree: node 1 is the root, leaves are at
# [capacity, 2*capacity), each leaf holding one sample's (already
# alpha-scaled) priority. Works for any capacity (not only powers of 2):
# empty leaves keep priority 0 and are never sampled.
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.data = [None] * capacity
        self.write = 0      # FIFO overwrite once full (same eviction as deque)
        self.n_entries = 0

    def __len__(self):
        return self.n_entries

    def total(self):
        return self.tree[1]

    def _propagate(self, idx, change):
        idx //= 2
        while idx >= 1:
            self.tree[idx] += change
            idx //= 2

    def add(self, priority, sample):
        leaf = self.write + self.capacity
        self.data[self.write] = sample
        self.update(leaf, priority)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, leaf, priority):
        change = priority - self.tree[leaf]
        self.tree[leaf] = priority
        self._propagate(leaf, change)

    # Descend to the leaf whose cumulative range contains s in [0, total].
    def get(self, s):
        idx = 1
        while True:
            left = 2 * idx
            if left >= len(self.tree):
                break  # idx is a leaf
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, epsilon=1e-4):
        # alpha: 0 = uniform sampling, 1 = full prioritization.
        # epsilon: small constant so no sample has zero probability.
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.epsilon = epsilon
        self.max_priority = 1.0  # max of stored alpha-scaled priorities

    def __len__(self):
        return len(self.tree)

    # New samples get the current max priority so fresh experience is
    # guaranteed to be drawn early (its error is unknown until trained on).
    def extend(self, samples):
        for s in samples:
            self.tree.add(self.max_priority, s)

    # Stratified sampling: split [0, total] into n segments and draw one
    # sample per segment (lower variance than n independent draws).
    # beta: IS-weight exponent; anneal from ~0.4 to 1.0 over training.
    # Returns (batch, leaves, is_weights); is_weights is float32, max = 1.
    def sample(self, n, beta):
        batch, leaves, weights = [], [], np.empty(n, dtype=np.float64)
        total = self.tree.total()
        segment = total / n
        for i in range(n):
            s = random.uniform(segment * i, segment * (i + 1))
            leaf, p, data = self.tree.get(s)
            # Numerical corner: s == total can land on a zero leaf; resample.
            while p <= 0.0:
                s = random.uniform(0.0, total)
                leaf, p, data = self.tree.get(s)
            batch.append(data)
            leaves.append(leaf)
            weights[i] = p
        # IS weight w_i = (N * P(i))^-beta, normalized by the max weight
        # (i.e. computed from the minimum probability) so weights <= 1 and
        # the effective learning rate only shrinks.
        probs = weights / total
        n_entries = len(self.tree)
        w = (n_entries * probs) ** (-beta)
        w /= w.max()
        return batch, leaves, w.astype(np.float32)

    # errors: per-sample |v - z|; p = (|err| + eps)^alpha.
    def update_priorities(self, leaves, errors):
        for leaf, err in zip(leaves, errors):
            p = (abs(float(err)) + self.epsilon) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree.update(leaf, p)
