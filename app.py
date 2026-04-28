from flask import Flask, render_template, jsonify, request
import numpy as np
from scipy.integrate import odeint
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import json
import os

app = Flask(__name__)

# TODO: add proper error handling later
# for now just letting it crash if something breaks

COUNTRIES = ['India', 'Germany', 'Brazil', 'South Korea']
OWID_URL = 'https://covid.ourworldindata.org/data/owid-covid-data.csv'


# ---- ODE functions ----
# note: odeint wants f(y, t, ...) NOT f(t, y, ...)
# got this wrong the first time and spent an hour debugging

def sir_ode(y, t, beta, gamma, N):
    S, I, R = y
    inf = beta * S * I / N
    return -inf, inf - gamma * I, gamma * I

def seir_ode(y, t, beta, sigma, gamma, N):
    S, E, I, R = y
    inf = beta * S * I / N
    return -inf, inf - sigma * E, sigma * E - gamma * I, gamma * I


@app.route('/api/sir', methods=['POST'])
def sir_endpoint():
    data = request.get_json()

    # pull params from request, use sensible defaults
    N = float(data.get('population', 1000000))
    I0 = float(data.get('I0', 100))
    E0 = float(data.get('E0', 200))
    beta = float(data.get('beta', 0.3))
    gamma = float(data.get('gamma', 0.05))
    sigma = float(data.get('sigma', 0.15))
    days = int(data.get('days', 200))
    model_type = data.get('model', 'SIR')

    t = np.linspace(0, days, days + 1)

    if model_type == 'SIR':
        init = (N - I0, I0, 0.0)
        sol = odeint(sir_ode, init, t, args=(beta, gamma, N))
        S, I, R = sol.T
        E = np.zeros(len(t))
    else:
        init = (N - I0 - E0, E0, I0, 0.0)
        sol = odeint(seir_ode, init, t, args=(beta, sigma, gamma, N))
        S, E, I, R = sol.T

    peak_day = int(np.argmax(I))
    R0 = round(beta / gamma, 2)

    # HIT only makes sense when R0 > 1
    if R0 > 1:
        herd_threshold = round((1 - 1/R0) * 100, 1)
    else:
        herd_threshold = 0.0

    steps = [
        f"R₀ = β/γ = {beta}/{gamma} = <b>{R0}</b>. {'Epidemic grows (R₀ > 1).' if R0 > 1 else 'Epidemic dies out (R₀ ≤ 1).'}",
        f"Initial conditions: N={int(N):,}, I₀={int(I0)}, S₀={int(N - I0):,}.",
        f"scipy.odeint integrates the system over {days} days (Lsoda solver).",
        f"Peak: <b>{int(np.max(I)):,} infected on day {peak_day}</b>.",
        f"Herd immunity threshold = 1 − 1/R₀ = <b>{herd_threshold}%</b>.",
        "Limitation: β is fixed here. Real epidemics have time-varying β — lockdowns, behaviour change, new variants all shift it.",
    ]

    return jsonify({
        'days': t.tolist(),
        'S': S.tolist(),
        'E': E.tolist(),
        'I': I.tolist(),
        'R': R.tolist(),
        'peak_infected': float(np.max(I)),
        'peak_day': peak_day,
        'R0': R0,
        'attack_rate': round(float(R[-1]) / N * 100, 1),
        'herd_immunity_threshold': herd_threshold,
        'steps': steps,
        'model': model_type,
    })


# ---- LSTM stuff ----

class ForecastLSTM(nn.Module):
    def __init__(self, hidden, n_layers):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        # dropout only works with more than 1 layer
        drop = 0.2 if n_layers > 1 else 0.0
        self.lstm = nn.LSTM(1, hidden, n_layers, batch_first=True, dropout=drop)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        h0 = torch.zeros(self.n_layers, x.size(0), self.hidden)
        c0 = torch.zeros(self.n_layers, x.size(0), self.hidden)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


def make_windows(arr, window_size):
    X, y = [], []
    for i in range(len(arr) - window_size):
        X.append(arr[i : i + window_size])
        y.append(arr[i + window_size])
    return np.array(X), np.array(y)


def fetch_owid(country):
    import pandas as pd
    df = pd.read_csv(
        OWID_URL,
        usecols=['location', 'date', 'new_cases_smoothed']
    )
    df = df[df['location'] == country].dropna(subset=['new_cases_smoothed'])
    df = df.reset_index(drop=True)
    return df['new_cases_smoothed'].values.astype(float), df['date'].tolist()


def fetch_fallback(country):
    # load bundled synthetic data when offline
    fpath = os.path.join(os.path.dirname(__file__), 'static', 'sample_data.json')
    with open(fpath) as f:
        blob = json.load(f)
    entry = blob[country]
    series = np.array(entry['new_cases'], dtype=float)
    labels = ['day ' + str(i) for i in entry['days']]
    return series, labels


def load_data(country):
    try:
        series, dates = fetch_owid(country)
        src = 'Our World in Data — ' + country + ' (CC BY 4.0)'
        return series, dates, src, True
    except Exception:
        series, labels = fetch_fallback(country)
        src = 'offline fallback — synthetic curve (' + country + ')'
        return series, labels, src, False


@app.route('/api/lstm', methods=['POST'])
def lstm_endpoint():
    data = request.get_json()

    country = data.get('country', 'India')
    W = int(data.get('window', 14))
    epochs = int(data.get('epochs', 80))
    horizon = int(data.get('horizon', 30))
    hidden = int(data.get('hidden', 64))
    n_layers = int(data.get('layers', 2))

    series, labels, src, is_real = load_data(country)
    series = np.clip(series, 0, None)

    n = len(series)
    split = int(n * 0.8)

    # scale to [0,1] — raw case counts are too large for stable training
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(series[:split].reshape(-1, 1)).flatten()
    # keep W extra points at the start of test for the context window
    test_scaled = scaler.transform(series[split - W :].reshape(-1, 1)).flatten()

    X_train, y_train = make_windows(train_scaled, W)
    X_test, _ = make_windows(test_scaled, W)

    Xt = torch.FloatTensor(X_train).unsqueeze(-1)
    yt = torch.FloatTensor(y_train).unsqueeze(-1)
    Xv = torch.FloatTensor(X_test).unsqueeze(-1)

    net = ForecastLSTM(hidden, n_layers)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    loss_log = []
    net.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        loss = loss_fn(net(Xt), yt)
        loss.backward()
        opt.step()
        # log every 10% of training
        if ep % max(1, epochs // 10) == 0:
            loss_log.append({'epoch': ep, 'loss': round(loss.item(), 6)})

    net.eval()
    with torch.no_grad():
        pred_scaled = net(Xv).squeeze().numpy()

    test_preds = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    test_actual = series[split:]

    # autoregressive forecast
    # each step uses the previous prediction as input
    # error compounds — gets unreliable after ~2 weeks
    buf = list(test_scaled[-W:])
    fcast = []
    for _ in range(horizon):
        inp = torch.FloatTensor(buf[-W:]).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            next_val = net(inp).item()
        fcast.append(next_val)
        buf.append(next_val)

    forecast = scaler.inverse_transform(
        np.array(fcast).reshape(-1, 1)
    ).flatten().tolist()

    steps = [
        '<b>Data</b>: ' + ('real OWID data' if is_real else 'synthetic fallback') + ' — ' + src,
        f'<b>Normalise</b>: MinMaxScaler scales everything to [0,1]. Needed because raw case counts can be in the millions.',
        f'<b>Sliding window</b>: each input = {W} consecutive days, target = next day. Gives {len(X_train):,} training samples.',
        f'<b>Model</b>: {n_layers}-layer LSTM with {hidden} hidden units. Dropout=0.2. Adam lr=0.001.',
        f'<b>Training</b>: {epochs} epochs. Loss usually drops fast in the first third then levels off.',
        '<b>Forecast</b>: autoregressive — each predicted value is fed back as the next input. Errors compound over time.',
        '<b>vs SIR/SEIR</b>: LSTM picks up on patterns in the data (waves, lockdown effects) without knowing any biology. Trade-off: no interpretable parameters.',
    ]

    return jsonify({
        'train_labels': [str(x) for x in labels[:split]],
        'train_actual': series[:split].tolist(),
        'test_labels': [str(x) for x in labels[split:]],
        'test_actual': test_actual.tolist(),
        'test_preds': test_preds.tolist(),
        'forecast_labels': ['+' + str(i+1) + 'd' for i in range(horizon)],
        'forecast': forecast,
        'loss_history': loss_log,
        'split': split,
        'steps': steps,
        'source': src,
        'is_real': is_real,
        'country': country,
    })


@app.route('/api/presets')
def presets():
    return jsonify({
        'COVID-19 (Alpha)': {'beta': 0.35, 'gamma': 0.05, 'sigma': 0.20, 'I0': 100, 'E0': 300, 'days': 300},
        'COVID-19 (Delta)': {'beta': 0.55, 'gamma': 0.05, 'sigma': 0.20, 'I0': 100, 'E0': 300, 'days': 300},
        'Influenza':        {'beta': 0.25, 'gamma': 0.10, 'sigma': 0.33, 'I0': 50,  'E0': 100, 'days': 180},
        'Measles':          {'beta': 1.20, 'gamma': 0.10, 'sigma': 0.125,'I0': 10,  'E0': 20,  'days': 200},
    })


@app.route('/api/countries')
def countries():
    return jsonify(COUNTRIES)


@app.route('/')
def index():
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True, port=5050)
