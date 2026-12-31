"""Export the fitted histogram model and check ONNX predictions on both time blocks."""

from pathlib import Path

import numpy as np
import onnxruntime as rt
from skl2onnx import to_onnx

ROOT = Path(__file__).parent


def export(estimator, cal, test):
    graph = to_onnx(estimator, cal[:1].astype(np.float32), target_opset=17)
    raw = graph.SerializeToString()
    options = rt.SessionOptions()
    options.intra_op_num_threads = 1
    session = rt.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    x = np.concatenate((cal, test)).astype("float32")
    forecast = session.run(None, {session.get_inputs()[0].name: x})[0].reshape(-1)
    reference = estimator.predict(x)
    np.testing.assert_allclose(forecast, reference, atol=1e-6, rtol=0.0)
    (ROOT / "boosting.onnx").write_bytes(raw)
    return float(np.max(np.abs(forecast - reference)))
