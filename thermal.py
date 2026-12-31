"""One-zone simulator and one-step predictors. Units are kW, kWh, hours and °C.

Feature columns are indoor temperature, outdoor temperature, incident irradiance,
occupancy and delivered heat. Two evaluation columns hold the target and heat step.
"""
import numpy as np
from scipy.optimize import lsq_linear
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DT = 0.5


def response_delta(x, capacity=4.0, conductance=0.28):
    indoor, outdoor, sun, occupied, heat = x.T
    solar_gain = 4.0 * sun * (1 - 0.78 / (1 + np.exp(-35 * (sun - 0.50))))
    gains = heat + solar_gain + 0.65 * occupied
    relaxation = -np.expm1(-DT * conductance / capacity)
    return relaxation * (outdoor - indoor + gains / conductance)

def simulate(days, seed, capacity=4.0, conductance=0.28):
    rng = np.random.default_rng(seed)
    n = days * 48
    day = np.arange(n) / 48
    hour = day % 1 * 24
    outdoor = 10 + 3*np.sin(2*np.pi*day/8) + 5*np.sin(2*np.pi*(hour-9)/24)
    sun = np.maximum(0, np.sin(np.pi*(hour-6)/12)) * rng.uniform(.25, .95, n)
    occupied = ((hour >= 8) & (hour < 18)).astype(float)
    indoor = 20.
    prev = 0.
    rows = []
    for t in range(n):
        setpoint = 18.5 + 2.5 * occupied[t]
        heat = 5. if indoor < setpoint else 0.
        if abs(indoor - setpoint) < 1 and rng.random() < .18:
            heat = 5. - heat
        x = np.array([indoor, outdoor[t], sun[t], occupied[t], heat])
        target = indoor + response_delta(x, capacity, conductance) + rng.normal(0, .035)
        rows.append([*x, target, heat-prev])
        indoor, prev = target, heat
    return np.array(rows)


def design(x):
    indoor, outdoor, sun, occupied, heat = x.T
    return np.column_stack([outdoor-indoor, heat, sun, occupied, np.ones(len(x))])

def fit_models(rows, seed=41):
    x = rows[:, :5]
    delta = rows[:, 5] - x[:, 0]
    a = design(x)
    fit = lsq_linear(a, delta, bounds=([0,0,0,0,-np.inf], [1]+[np.inf]*4))
    if not fit.success:
        raise RuntimeError(fit.message)
    beta = fit.x
    net = make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(12,), activation='tanh', solver='lbfgs',
        max_iter=1500, alpha=.005, tol=1e-7, random_state=seed))
    net.fit(x[:,2:3], delta - a @ beta)
    trees = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=4,
                                n_jobs=1, random_state=seed).fit(x, delta)

    def rc(z):
        return z[:,0] + design(z) @ beta

    def hybrid(z):
        return rc(z) + net.predict(z[:,2:3])
    return {'Persistence': lambda z: z[:,0], 'RC': rc,
            'Trees': lambda z: z[:,0] + trees.predict(z), 'RC + neural': hybrid}, beta


def adapt(predict, rows):
    changes = predict(rows[:,:5]) - rows[:,0]
    observed = rows[:,5] - rows[:,0]
    energy = changes @ changes
    if energy < 1e-8:
        raise ValueError('Insufficient signal to estimate a local response')
    factor = max(0., float(changes @ observed / energy))

    def local_model(z):
        return z[:,0] + factor * (predict(z) - z[:,0])
    return local_model, factor


def adapt_heat_loss(predict, rows):
    """Fit separate change and envelope terms with no knowledge of target physics.

    The scalar correction assumes the same heat loss per degree. When that fails,
    a second term proportional to the outdoor–indoor difference can compensate.
    Allow negative corrections for buildings with better insulation.
    """
    def basis(x):
        return np.column_stack((predict(x) - x[:, 0], x[:, 1] - x[:, 0]))

    a = basis(rows[:, :5])
    if np.linalg.matrix_rank(a) < 2:
        raise ValueError("Both adaptation terms need independent variation")
    result = lsq_linear(a, rows[:, 5] - rows[:, 0],
                        bounds=([0., -np.inf], [np.inf, np.inf]))
    if not result.success:
        raise RuntimeError(result.message)

    def local_model(x):
        return x[:, 0] + basis(x) @ result.x

    return local_model, result.x
