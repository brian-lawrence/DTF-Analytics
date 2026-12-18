"""Definitions used in the original research. No causal estimands."""
import numpy as np
import pandas as pd

def probability_vector(p, n):
    p = np.asarray(p, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability vector")
    if not np.isclose(p.sum(), 1, atol=1e-5, rtol=0):
        raise ValueError("Probabilities do not sum to one")
    return p / p.sum()

def funneling(p_off, p_def, values, actual_cell=None):
    v = np.asarray(values, dtype=float)
    if v.shape != (50,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 50-cell surface")
    po, pd_ = probability_vector(p_off, 50), probability_vector(p_def, 50)
    oet, det = float(po @ v), float(pd_ @ v)
    result = {"oet": oet, "det": det, "dtf": oet - det,
              "total_variation": float(0.5 * np.abs(po - pd_).sum())}
    if actual_cell is not None:
        if not 0 <= int(actual_cell) < 50:
            raise ValueError("Invalid actual cell")
        actual = float(v[int(actual_cell)])
        result.update(actual_xt=actual, ots=oet-actual, rts=det-actual)
    return result

def personalization(p_off, p_def, population, player):
    dtf = funneling(p_off, p_def, population)["dtf"]
    pdtf = funneling(p_off, p_def, player)["dtf"]
    return {"dtf": dtf, "pdtf": pdtf, "psa": pdtf-dtf}

def disruption(p_off, p_def):
    # Ordered: continue, pass, shot, turnover, stoppage.
    d = probability_vector(p_def, 5) - probability_vector(p_off, 5)
    return {"cps": -d[0], "ppu": d[1], "spu": d[2], "tpu": d[3],
            "stoppage_shift": d[4], "ads": .5*np.abs(d).sum()}

def sqs(esv_reference, esv_observed):
    return np.asarray(esv_reference) - np.asarray(esv_observed)

def cluster_ci(df, col, group="game_id", replicates=2000, seed=42):
    """Window-weighted means from whole-game resampling, conditional on fitted models."""
    x = df[[group, col]].dropna()
    stats = x.groupby(group)[col].agg(["sum","count"])
    if len(stats) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(stats), size=(replicates,len(stats)))
    sums, counts = stats["sum"].to_numpy(), stats["count"].to_numpy()
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return tuple(np.quantile(boot, [.025,.975]))

def by_group(df, metric, group):
    res = []
    for key, g in df.groupby(group, observed=True):
        lo, hi = cluster_ci(g, metric)
        res.append({group:key, "mean":g[metric].mean(), "observations":g[metric].count(),
                    "games":g.game_id.nunique(), "ci_lower":lo,"ci_upper":hi})
    return pd.DataFrame(res)
