"""CPU-only forecast service for consecutive ten-minute sensor observations."""

import itertools
import json
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import onnxruntime as rt
from dynamics import FIELDS, HISTORY, predict, restore, sequence
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ROOT = Path(__file__).parent
saved = json.loads((ROOT / "hybrid.json").read_text())
if saved["fields"] != FIELDS or saved["horizon_minutes"] != 30:
    raise ValueError("Unexpected checkpoint metadata")
tree_options = rt.SessionOptions()
tree_options.intra_op_num_threads = 1
tree = rt.InferenceSession(
    str(ROOT / "boosting.onnx"), tree_options, providers=["CPUExecutionProvider"]
)
tree_radius = json.loads((ROOT / "measured_metrics.json").read_text())["metrics"][
    "Boosting"
]["radius_c"]
members = [restore(w) for w in saved["weights"]]
app = FastAPI(title="Thermal Transfer", version="2.0.0")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Temperature = Annotated[float, Field(strict=True, ge=-60, le=80)]


class Reading(Strict):
    time: AwareDatetime
    T1: Temperature
    T2: Temperature
    T3: Temperature
    T6: Temperature
    RH_1: float = Field(strict=True, ge=0, le=100)


class Window(Strict):
    model: Literal["boosting", "hybrid"] = "boosting"
    readings: list[Reading] = Field(min_length=HISTORY, max_length=HISTORY)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "members": len(members), "version": app.version}


@app.get("/metrics")
def metrics():
    return json.loads((ROOT / "measured_metrics.json").read_text())


@app.post("/forecast")
def forecast(request: Window):
    rows = request.readings
    if any(
        b.time - a.time != timedelta(minutes=10) for a, b in itertools.pairwise(rows)
    ):
        raise HTTPException(422, "Use consecutive ten-minute readings, oldest first")
    x = np.array([[getattr(row, key) for key in FIELDS] for row in rows], dtype=float)
    if request.model == "hybrid":
        delta = float(predict(members, x[None])[0])
        radius = saved["radius_c"]
    else:
        features = sequence(x[None]).reshape(1, -1)
        delta = float(tree.run(None, {tree.get_inputs()[0].name: features})[0].item())
        radius = tree_radius
    point = rows[-1].T1 + delta
    return {
        "model": request.model,
        "target": rows[-1].time + timedelta(minutes=30),
        "kitchen_c": point,
        "change_c": delta,
        "lower_c": point - radius,
        "upper_c": point + radius,
        "nominal_coverage": 0.9,
        "advisory": "Research forecast only. Abrupt changes can fall outside this interval.",
    }
