"""Select one intermediate teacher shift from held-out calibration pairs only."""
import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .config import MIX_GRID, load, write_json
from .score import read_scores, untied, views
from .text import tokenizer


def features(cfg):
    """Chosen minus rejected margins, in the teacher's native tokens including EOS."""
    rows = untied(cfg, "cal")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated calibration ID")
    models = [read_scores(cfg, "teacher", role, "cal") for role in ("sft", "pos")]
    if any(len(side) != len(rows) for model in models for side in model.values()):
        raise ValueError("Teacher score count does not match calibration pairs")
    eos = tokenizer(cfg.teacher).eos_token_id
    data = []
    for i, (_, c, r) in enumerate(views(cfg, "teacher", rows)):
        if c[-1] != eos or r[-1] != eos or c == r:
            continue
        margins = []
        for model in models:
            a, b = model["chosen"][i], model["rejected"][i]
            if len(a) != len(c) or len(b) != len(r):
                raise ValueError(f"Misaligned teacher scores at calibration row {i}")
            margins.append(a.sum(dtype=np.float64)-b.sum(dtype=np.float64))
        data.append((margins[0], len(c)-len(r), cfg.teacher_dpo.beta*(margins[1]-margins[0])))
    return np.asarray(data, dtype=np.float64).reshape(-1, 3), len(rows)


def calibrate(data, seed):
    """Fit nuisance coefficients on four folds, measure preference log loss on the fifth.

    All features are antisymmetric differences oriented towards the preferred answer.
    Omitting an intercept gives the same likelihood as adding the reversed pair with label zero.
    The DPO term has a fixed multiplier for each trial. Only the base and length terms are fitted.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError("Expected finite calibration triples")
    n = len(data)
    if n < 30:
        return {"alpha": .5, "pairs": n, "folds": 0, "log loss": {}, "reason": "fewer than 30 complete pairs"}
    folds = np.arange(n) % 5
    np.random.default_rng(seed).shuffle(folds)
    loss = {}
    for alpha in (0., *MIX_GRID, 1.):
        held_out = np.empty(n)
        for fold in range(5):
            valid = folds == fold
            train = ~valid
            rms = np.sqrt(np.mean(data[train, :2]**2, axis=0))
            x = data[:, :2]/np.where(rms > 0, rms, 1.)
            offset = alpha*data[:, 2]
            design = x[train]
            shift = offset[train]

            def objective(w):
                z = design@w + shift
                return (np.logaddexp(0., -z).mean() + 5e-4*(w@w),
                        -(design.T@expit(-z))/len(z) + 1e-3*w)

            fit = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B")
            if not fit.success or not np.isfinite(fit.x).all():
                raise ValueError(f"Calibration fit failed for alpha {alpha}, fold {fold}: {fit.message}")
            held_out[valid] = np.logaddexp(0., -(x[valid]@fit.x + offset[valid]))
        loss[alpha] = float(held_out.mean())
    # Endpoints already train as separate pilots. Leave the final choice to development.
    chosen = min(MIX_GRID, key=lambda a: (loss[a], abs(a-.5)))
    return {"alpha": chosen, "pairs": n, "folds": 5, "log loss": {str(a): v for a, v in loss.items()},
            "reason": "lowest cross-validated log loss among intermediate weights"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    cfg = load(parser.parse_args(argv).pair)
    data, count = features(cfg)
    result = calibrate(data, cfg.seed) | {"untied": count, "beta": cfg.teacher_dpo.beta, "seed": cfg.seed}
    write_json(cfg.out/"calibration.json", result)
    print("Teacher calibration", result, flush=True)


if __name__ == "__main__":
    main()
