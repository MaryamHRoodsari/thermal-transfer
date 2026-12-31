# Thermal Transfer

**Can the model with the lowest average error handle a sudden temperature change?**

Gradient boosting led five models on 3,933 held-out forecasts. Its average absolute error was **0.0533°C**. On the 21 windows with a temperature change of at least 0.3°C, the error rose to **0.326°C**. The nominal 90% interval covered just one of those 21 windows.

[Benchmark code](measured.py) · [Raw scores](measured_metrics.json) · [PyTorch model](dynamics.py) · [FastAPI service](api.py) · [Simulation notebook](walkthrough.ipynb)

![Local forecast application with selectable model and measured-data benchmark](app-preview.png)

## Measured data

The task is to predict kitchen temperature 30 minutes ahead in one monitored home. Model inputs are 12 consecutive readings at ten-minute intervals, covering kitchen, living room, laundry room and north-facing outdoor temperatures plus kitchen humidity. The app supplies illustrative inputs. The metrics come from sensor observations.

| Estimator | MAE °C | RMSE °C | MAE on large changes °C | Coverage of 90% band |
|---|---:|---:|---:|---:|
| Persistence | 0.0594 | 0.0876 | 0.466 | 91.7% |
| Ridge | 0.0667 | 0.0928 | 0.321 | 86.5% |
| Histogram gradient boosting | **0.0533** | **0.0746** | 0.326 | 89.6% |
| GRU ensemble | 0.0539 | 0.0763 | 0.332 | 87.8% |
| Hybrid GRU ensemble | 0.0551 | 0.0782 | 0.327 | 86.7% |

The hybrid combines a positive, convex mixture of sensor temperatures with an offset and a bounded GRU disturbance. The GRU also sees temperature gaps. Only the passive branch has a structural sign constraint. The full model has no physical consistency guarantee. Both recurrent ensembles use seeds 7, 23 and 47. The pure GRU is the ablation.

**Protocol.** Split 19,735 records in time order into 60% training, 10% validation for epoch selection, 10% interval calibration and 20% testing. Build windows separately in each block. Test data run from 30 April to 27 May 2016. Intervals use an absolute residual quantile from calibration. The large-change subset is defined after observing the target. Windows overlap, so 21 windows do not imply 21 independent events. Model differences are descriptive. No transfer or savings claim follows from this one home.

**Source.** L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project derives a different target, time windows, scores and model weights. The original measurements are downloaded only for the benchmark.

## Run the application

Use a fresh Python 3.12 environment. The first command in the thermal project targets Linux x86-64 CPU builds. Other platforms can use their supported PyTorch distribution.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest -v test_service
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [the interface](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). The service also exposes `/health` and `/metrics`. To use Docker instead, run these commands from the repository root.

```bash
docker build -t thermal-transfer .
docker run --rm -p 127.0.0.1:8000:8000 thermal-transfer
```

Use `POST /forecast` with `model` set to `boosting` or `hybrid` and an array named `readings`. Each entry has a timezone-aware ISO timestamp in `time`, four temperatures in °C (`T1`, `T2`, `T3`, `T6`) and relative humidity in percent (`RH_1`). The API rejects missing or out-of-order windows. The point forecast and calibrated limits are advisory. There is no control endpoint.

Rebuild the measured experiment with `python measured.py`. This downloads the UCI archive, verifies its checksum and regenerates the JSON weights, ONNX tree model and score report. The export check compares 5,893 calibration and test predictions against scikit-learn at 0.000001°C tolerance. The separate simulation below asks an intervention question that measured data cannot answer alone.

## Controlled transfer experiment

**Can we adapt a heating forecast to a new building without retraining the neural network?**

A single adjustment works well when heat capacity changes. When the building also loses more heat, adding one coefficient for the indoor–outdoor temperature difference reduces the hybrid model’s 30-minute forecast error from **0.121°C to 0.031°C** in simulation.

![Mean errors for a hybrid forecast when capacity and heat loss both change](results/preview.svg)

[Inspect the notebook](walkthrough.ipynb) · [See the benchmark](benchmark.py) · [Download the raw scores](results/scores.csv)

Open **demo.html** locally to compare heating effects and forecast errors. The interactive report runs offline. The notebook covers the initial single-seed experiment. The Python benchmark extends it with a second shift, a second correction term and five seeds.

### Why measure two things?

A model can predict the next temperature well and still misjudge the effect of turning on a heater. In this simulator, we can evaluate both outcomes from identical starting conditions. The intervention test compares 5 kW of delivered heat with 0 kW for 30 minutes. We record the difference between the predicted and true effects.

| Hybrid model on the second building | Forecast MAE, capacity change | Forecast MAE, both changes | Heater effect MAE, both changes |
|---|---:|---:|---:|
| Frozen | 0.1063°C | 0.2160°C | 0.2190 K |
| One term | 0.0303°C | 0.1210°C | 0.0610 K |
| Two terms | 0.0306°C | 0.0307°C | 0.0063 K |

When only capacity changes, the extra term adds no clear benefit. With both changes, the two-term tree ensemble also performs well at 0.0315°C, but its heater effect error is 0.0256 K. These are descriptive means, with no claim of statistical superiority.

### Design

1. Simulate a single zone with known heater power, nonlinear solar shading, occupancy and stochastic disturbances. Solve the first-order heat balance exactly over each interval with fixed inputs.
2. Fit on 42 days of building A. Compare persistence, constrained thermal regression (RC), Extra Trees and a hybrid. The hybrid learns the solar residual with a small neural network that cannot change the heater coefficient. Calibrate absolute-error bands on the next 14 days. The source simulation uses another 14 days only in the notebook.
3. Increase capacity from 4 to 6 kWh/K in building B. In the stress case, also increase conductance from 0.28 to 0.48 kW/K. Adapt with three days, recalibrate with four and score the same final seven days for every method.
4. Predict the local change as **a × predicted change + b × (outdoor − indoor)**. The scalar version fixes b at zero. Both fit a nonnegative a while leaving original model weights unchanged.
5. Average each metric over five seeds. The CSV includes switch-on and switch-off errors, interval widths, coverage and paired effects. Each seed contributes 336 evaluation intervals per scenario. The two-term hybrid reaches 87.7% coverage in the stress case against a nominal 90%. Calibration remains imperfect.

### Reproduce the simulator

Use Python 3.12 in a clean virtual environment. From this directory run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py
python report.py
```

[thermal.py](thermal.py) contains the simulator, estimators and adaptation functions. [Tests](tests/test_physics.py) check physical invariants, chronological isolation, coefficient recovery and unidentifiable inputs.

### Simulator limits

This is an exploratory synthetic benchmark. The simulator makes an affine correction particularly suitable. Inputs include scheduled delivered heat, not electricity consumption. Switching events are known at prediction time. Observational data alone would not reveal both intervention outcomes. The experiment establishes neither field savings nor controller safety. A useful next test would use unseen weather and an independent multi-zone simulator.

**Maryam Roodsari** · Scientific computing and applied machine learning
