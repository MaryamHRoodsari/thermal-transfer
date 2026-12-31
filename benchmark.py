"""Reproduce the two-site transfer benchmark with five independent seeds."""
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from thermal import adapt, adapt_heat_loss, fit_models, response_delta, simulate

SEEDS = (41, 101, 151, 211, 281)
SCENARIOS = {"capacity": (6., .28), "capacity + heat loss": (6., .48)}
OUT = Path(__file__).parent / "results"


def split_target(rows):
    if rows.shape != (14 * 48, 7):
        raise ValueError("Expected 14 days of half-hourly simulator data")
    return np.split(rows, [3 * 48, 7 * 48])


def score(predict, calibration, test, capacity, conductance):
    """Report one-step error and a paired heater intervention on the same states."""
    x = test[:, :5]
    err = np.abs(test[:, 5] - predict(x))
    cal_err = np.abs(calibration[:, 5] - predict(calibration[:, :5]))
    radius = np.quantile(cal_err, .90, method="higher")
    off, on = x.copy(), x.copy()
    off[:, 4], on[:, 4] = 0., 5.
    effect = predict(on) - predict(off)
    reference = (response_delta(on, capacity, conductance)
                 - response_delta(off, capacity, conductance))
    metrics = dict(mae_c=err.mean(), coverage=(err <= radius).mean(),
                   width_c=2 * radius, effect_mae_k=np.abs(effect - reference).mean(),
                   nonpositive_rate=(effect <= 0).mean())
    for name, mask in [("on", test[:, 6] > 0), ("off", test[:, 6] < 0)]:
        metrics[name + "_n"] = int(mask.sum())
        metrics[name + "_mae_c"] = err[mask].mean() if mask.any() else None
    return metrics


def trial(seed):
    source = simulate(70, seed)[:56 * 48]
    train, calibration = np.split(source, [42 * 48])
    models, _ = fit_models(train, seed)
    for scenario, params in SCENARIOS.items():
        local, cal_b, test = split_target(simulate(14, seed + 1, *params))
        for name, predictor in models.items():
            stages = [("frozen", predictor, calibration, 1., 0.)]
            if name != "Persistence":
                tuned, k = adapt(predictor, local)
                stages.append(("adapted", tuned, cal_b, k, 0.))
                shifted, (scale, loss) = adapt_heat_loss(predictor, local)
                stages.append(("two-term", shifted, cal_b, scale, loss))
            for stage, fn, cal, factor, coefficient in stages:
                yield dict(seed=seed, scenario=scenario, model=name, stage=stage,
                           scale=factor, envelope=coefficient, **score(fn, cal, test, *params))


def run():
    with threadpool_limits(limits=1):
        rows = [r for seed in SEEDS for r in trial(seed)]
    OUT.mkdir(exist_ok=True)
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for scenario in SCENARIOS:
        print(scenario)
        for stage in ("frozen", "adapted", "two-term"):
            for name in ("Persistence", "RC", "Trees", "RC + neural"):
                group = [r for r in rows if (r["scenario"], r["stage"], r["model"])
                         == (scenario, stage, name)]
                if group:
                    print(stage, name, {m: round(float(np.mean([r[m] for r in group])), 4)
                                        for m in ("mae_c", "effect_mae_k", "coverage")})


if __name__ == "__main__":
    run()
