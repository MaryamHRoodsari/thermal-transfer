"""Reproduce the measured-data comparison and export the fixed hybrid ensemble."""

import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from assets import asset
from dynamics import FIELDS, HISTORY, LEAD, Dynamics, sequence, tensors
from export_tree import export
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).parent
SEEDS = (7, 23, 47)


def observations():
    path = asset(
        "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    )
    with ZipFile(path) as z, z.open("energydata_complete.csv") as f:
        data = pd.read_csv(f, usecols=["date", *FIELDS], parse_dates=["date"])
    if not data.date.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Expected consecutive ten-minute observations")
    return data


def partitions(values):
    """No training label or lookback crosses a boundary."""
    n = len(values)
    blocks = np.split(values, [int(n * r) for r in (0.6, 0.7, 0.8)])
    windows = []
    for b in blocks:
        if len(b) < HISTORY + LEAD or not np.isfinite(b).all():
            raise ValueError("Missing or insufficient sensor readings")
        x = np.lib.stride_tricks.sliding_window_view(b, HISTORY, axis=0).swapaxes(1, 2)[
            :-LEAD
        ]
        y = b[HISTORY - 1 + LEAD :, 0] - x[:, -1, 0]
        windows.append((x, y))
    return windows


def fit_neural(train, val, seed, hybrid):
    torch.manual_seed(seed)
    model = Dynamics(hybrid)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    a, b = tensors(train[0])
    y = torch.tensor(train[1], dtype=torch.float32)
    va, vb = tensors(val[0])
    best = np.inf
    for epoch in range(1, 16):
        model.train()
        for ids in torch.randperm(len(a)).split(256):
            loss = torch.nn.functional.smooth_l1_loss(
                model(a[ids], b[ids]), y[ids], beta=0.04
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            error = np.abs(model(va, vb).numpy() - val[1]).mean()
        if error < best:
            best = error
            keep = copy.deepcopy(model)
            chosen = epoch
    return keep, chosen


def evaluate(cal_y, cal_pred, y, pred):
    errors = np.abs(y - pred)
    cal = np.abs(cal_y - cal_pred)
    radius = float(np.sort(cal)[min(len(cal), int(np.ceil((len(cal) + 1) * 0.9))) - 1])
    events = np.abs(y) >= 0.3
    return {
        "mae_c": float(np.mean(errors)),
        "rmse_c": float(np.sqrt(np.mean(errors**2))),
        "coverage": float(np.mean(errors <= radius)),
        "radius_c": radius,
        "event_count": int(events.sum()),
        "event_mae_c": float(errors[events].mean()) if events.any() else None,
        "event_coverage": float(np.mean(errors[events] <= radius))
        if events.any()
        else None,
    }


def benchmark():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frame = observations()
    train, val, cal, test = partitions(frame[FIELDS].to_numpy(dtype=float))

    def flat(x):
        return sequence(x).reshape(len(x), -1)

    result = {
        "source": "UCI 374, Appliances Energy Prediction",
        "readings": len(frame),
        "windows": [len(b[0]) for b in (train, val, cal, test)],
        "test_starts": str(frame.date.iloc[int(0.8 * len(frame))]),
        "last_target": str(frame.date.iloc[-1]),
        "seeds": SEEDS,
        "metrics": {},
        "epochs": {},
    }

    def record(name, a, b):
        result["metrics"][name] = evaluate(cal[1], a, test[1], b)
        print(name, result["metrics"][name], flush=True)

    record("Persistence", np.zeros_like(cal[1]), np.zeros_like(test[1]))
    for name, est in [
        ("Ridge", Ridge(alpha=10)),
        (
            "Boosting",
            HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=7
            ),
        ),
    ]:
        est.fit(flat(train[0]), train[1])
        record(name, est.predict(flat(cal[0])), est.predict(flat(test[0])))
        if name == "Boosting":
            result["max_export_difference_c"] = export(est, flat(cal[0]), flat(test[0]))
    for name, hybrid in [("GRU", False), ("Hybrid GRU", True)]:
        members, epochs = zip(*(fit_neural(train, val, s, hybrid) for s in SEEDS))
        result["epochs"][name] = epochs
        with torch.inference_mode():

            def estimate(x, members=members):
                inputs = tensors(x)
                return torch.stack([m(*inputs) for m in members]).mean(0).numpy()

            record(name, estimate(cal[0]), estimate(test[0]))
    weights_payload = {
        "fields": FIELDS,
        "horizon_minutes": 30,
        "radius_c": result["metrics"]["Hybrid GRU"]["radius_c"],
        "weights": [
            {k: v.tolist() for k, v in m.state_dict().items()} for m in members
        ],
    }
    (ROOT / "hybrid.json").write_text(
        json.dumps(weights_payload, allow_nan=False) + "\n", encoding="utf-8"
    )
    (ROOT / "measured_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        benchmark()
