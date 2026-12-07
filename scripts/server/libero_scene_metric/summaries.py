"""Pure NumPy summaries, without importing simulator or policy environments."""
import numpy as np


def summary(values):
    values=np.asarray(values).ravel();values=values[np.isfinite(values)]
    if not len(values):return dict(n=0)
    return dict(n=len(values),mean=float(values.mean()),p50=float(np.quantile(values,.5)),
        p95=float(np.quantile(values,.95)),maximum=float(values.max()),minimum=float(values.min()))
