# Thermal Transfer

**Can we adapt a heating forecast to a new building without retraining the neural network?**

A single adjustment works well when heat capacity changes. When the building also loses more heat, adding one coefficient for the indoor–outdoor temperature difference reduces the hybrid model’s 30-minute forecast error from **0.121°C to 0.031°C** in simulation.

![Mean errors for a hybrid forecast when capacity and heat loss both change](results/preview.svg)

[Inspect the notebook](walkthrough.ipynb) · [See the benchmark](benchmark.py) · [Download the raw scores](results/scores.csv)

Open **demo.html** locally to compare heating effects and forecast errors. The interactive report runs offline. The notebook covers the initial single-seed experiment. The Python benchmark extends it with a second shift, a second correction term and five seeds.

## Why measure two things?

A model can predict the next temperature well and still misjudge the effect of turning on a heater. In this simulator, we can evaluate both outcomes from identical starting conditions. The intervention test compares 5 kW of delivered heat with 0 kW for 30 minutes. We record the difference between the predicted and true effects.

| Hybrid model on the second building | Forecast MAE, capacity change | Forecast MAE, both changes | Heater effect MAE, both changes |
|---|---:|---:|---:|
| Frozen | 0.1063°C | 0.2160°C | 0.2190 K |
| One term | 0.0303°C | 0.1210°C | 0.0610 K |
| Two terms | 0.0306°C | 0.0307°C | 0.0063 K |

When only capacity changes, the extra term adds no clear benefit. With both changes, the two-term tree ensemble also performs well at 0.0315°C, but its heater effect error is 0.0256 K. These are descriptive means, with no claim of statistical superiority.

## Design

1. Simulate a single zone with known heater power, nonlinear solar shading, occupancy and stochastic disturbances. Solve the first-order heat balance exactly over each interval with fixed inputs.
2. Fit on 42 days of building A. Compare persistence, constrained thermal regression (RC), Extra Trees and a hybrid. The hybrid learns the solar residual with a small neural network that cannot change the heater coefficient. Calibrate absolute-error bands on the next 14 days. The source simulation uses another 14 days only in the notebook.
3. Increase capacity from 4 to 6 kWh/K in building B. In the stress case, also increase conductance from 0.28 to 0.48 kW/K. Adapt with three days, recalibrate with four and score the same final seven days for every method.
4. Predict the local change as **a × predicted change + b × (outdoor − indoor)**. The scalar version fixes b at zero. Both fit a nonnegative a while leaving original model weights unchanged.
5. Average each metric over five seeds. The CSV includes switch-on and switch-off errors, interval widths, coverage and paired effects. Each seed contributes 336 evaluation intervals per scenario. The two-term hybrid reaches 87.7% coverage in the stress case against a nominal 90%. Calibration remains imperfect.

## Reproduce

Use Python 3.12 in a clean virtual environment. From this directory run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py
python report.py
```

[thermal.py](thermal.py) contains the simulator, estimators and adaptation functions. [Tests](tests/test_physics.py) check physical invariants, chronological isolation, coefficient recovery and unidentifiable inputs.

## Limits

This is an exploratory synthetic benchmark. The simulator makes an affine correction particularly suitable. Inputs include scheduled delivered heat, not electricity consumption. Switching events are known at prediction time. Observational data alone would not reveal both intervention outcomes. The experiment establishes neither field savings nor controller safety. A useful next test would use unseen weather and an independent multi-zone simulator.

**Maryam Roodsari** · Scientific computing and applied machine learning
