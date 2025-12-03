# utils/metrics.py
import numpy as np

def mrr_at_k(ranks, k=10):
    """
    支持单个 int 或 list/ndarray。
    """
    if isinstance(ranks, (list, tuple, np.ndarray)):
        vals = [(1.0/r) if r <= k else 0.0 for r in ranks]
        return float(np.mean(vals)) if len(vals) > 0 else 0.0
    else:
        r = int(ranks)
        return (1.0 / r) if r <= k else 0.0

def recall_at_k(ranks, k=10):
    """
    支持单个 int 或 list/ndarray。
    """
    if isinstance(ranks, (list, tuple, np.ndarray)):
        vals = [1.0 if r <= k else 0.0 for r in ranks]
        return float(np.mean(vals)) if len(vals) > 0 else 0.0
    else:
        r = int(ranks)
        return 1.0 if r <= k else 0.0
