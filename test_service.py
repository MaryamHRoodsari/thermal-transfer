import unittest
from datetime import UTC, datetime, timedelta

import numpy as np
from api import app
from dynamics import HISTORY, LEAD
from fastapi.testclient import TestClient
from measured import evaluate, partitions


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        start = datetime(2026, 1, 1, 9, tzinfo=UTC)
        self.rows = [
            {
                "time": (start + timedelta(minutes=10 * i)).isoformat(),
                "T1": 19 + i * 0.1,
                "T2": 20,
                "T3": 22,
                "T6": 5,
                "RH_1": 45,
            }
            for i in range(HISTORY)
        ]

    def test_isolated_time_windows(self):
        x = np.tile(np.arange(1000.0)[:, None], (1, 5))
        seen = []
        for windows, targets in partitions(x):
            self.assertTrue(np.all(targets == LEAD))
            self.assertEqual(windows.shape[1], HISTORY)
            if seen:
                self.assertGreater(windows[0, 0, 0], seen[-1])
            seen.append(windows[-1, -1, 0] + LEAD)

    def test_incomplete_measurements(self):
        dirty = np.zeros((1000, 5))
        dirty[5, 3] = np.nan
        with self.assertRaises(ValueError):
            partitions(dirty)

    def test_calibration_not_recomputed_from_test(self):
        a, b = np.arange(20.0), np.zeros(20)
        metrics = [evaluate(a, b, y, b) for y in [a, a + 1000]]
        self.assertEqual(metrics[0]["radius_c"], metrics[1]["radius_c"])
        self.assertNotEqual(metrics[0]["coverage"], metrics[1]["coverage"])

    def test_forecast_contract(self):
        for m in ["hybrid", "boosting"]:
            body = {"readings": self.rows, "model": m}
            r = self.client.post("/forecast", json=body)
            self.assertEqual(r.status_code, 200)
            result = r.json()
            self.assertEqual(result, self.client.post("/forecast", json=body).json())
            self.assertTrue(result["lower_c"] < result["kitchen_c"] < result["upper_c"])
            self.assertEqual(result["model"], m)
            self.assertEqual(
                datetime.fromisoformat(result["target"]),
                datetime(2026, 1, 1, 11, 20, tzinfo=UTC),
            )

    def test_missing_or_reversed(self):
        for rows in [self.rows[1:], self.rows[::-1], self.rows[:1] + self.rows[:11]]:
            self.assertEqual(
                self.client.post("/forecast", json={"readings": rows}).status_code, 422
            )

    def test_invalid_sensor(self):
        for field, value in [
            ("RH_1", 101),
            ("T1", -99),
            ("time", "2026-01-01T09:00:00"),
            ("future", 1),
        ]:
            payload = [{**self.rows[0], field: value}, *self.rows[1:]]
            self.assertEqual(
                self.client.post("/forecast", json={"readings": payload}).status_code,
                422,
            )

    def test_metrics_and_app(self):
        self.assertEqual(self.client.get("/metrics").json()["windows"][-1], 3933)
        self.assertIn("Thermal Transfer", self.client.get("/").text)
