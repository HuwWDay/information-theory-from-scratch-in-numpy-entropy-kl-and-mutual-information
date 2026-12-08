"""
Information Theory from Scratch in NumPy: Entropy, KL and Mutual Information

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - entropy
import numpy as np


def entropy(p, base=2):
    # H(p) with 0 log 0 = 0, in units set by base; accept any shape
    p = np.asarray(p, dtype=float).ravel()
    mask = p > 0
    p_pos = p[mask]
    h = -np.sum(p_pos * (np.log(p_pos) / np.log(base)))
    return float(h + 0.0)


def cross_entropy(p, q, base=2):
    # -sum p log q over p > 0; inf when q is 0 where p is not
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    mask = p > 0
    p_pos = p[mask]
    q_pos = q[mask]
    if np.any(q_pos == 0):
        return float("inf")
    h_ce = -np.sum(p_pos * (np.log(q_pos) / np.log(base)))
    return float(h_ce + 0.0)


def perplexity(p):
    # 2 to the power of the entropy in bits
    return float(2.0 ** entropy(p, base=2))

