# epi-model-demo

A small teaching tool I built to demonstrate the difference between mechanistic (SIR/SEIR) and data-driven (LSTM) approaches to epidemic modelling. Originally a Jupyter notebook that I cleaned up into a Flask app so I could show it in class without fighting with kernel restarts.

## what it does

Three tabs:

**SIR/SEIR** — classic compartmental ODE model. Sliders for β, γ, σ, population. Shows compartment curves, R₀, peak day, herd immunity threshold. Step-by-step explanation below the chart. Presets for COVID Alpha/Delta, influenza, measles.

**LSTM** — trains a 2-layer LSTM on real COVID-19 case data (from Our World in Data, CC BY 4.0). Shows train/test split, predictions on held-out data, and an autoregressive forecast. Also shows the loss curve during training. Falls back to synthetic data if you're offline.

**Compare** — overlays both on the same axes so you can see where they agree and where the fixed-β assumption of SIR/SEIR breaks down.

## running it

```bash
pip install -r requirements.txt
python app.py
```

open `http://localhost:5050`

training the LSTM takes ~20 seconds on CPU (no GPU needed for this size). if you want to speed it up drop epochs to 30 — accuracy suffers a bit but it's fine for teaching.

## data

Real data comes from [Our World in Data](https://ourworldindata.org/coronavirus) — specifically the `new_cases_smoothed` column (7-day rolling average). Citation:

> Mathieu, E., Ritchie, H., Ortiz-Ospina, E. et al. A global database of COVID-19 vaccinations. *Nat Hum Behav* (2021). https://doi.org/10.1038/s41562-021-01122-8

Licence: CC BY 4.0. The app fetches the CSV directly on startup. If there's no network it falls back to `static/sample_data.json` which is a synthetic curve generated from SIR + Gaussian noise — it clearly labels which one you're looking at.

Countries available: Sweden, India, Germany, Brazil, South Korea.

## notes / known issues

- the autoregressive forecast gets wobbly past ~2 weeks. this is expected and actually a useful teaching point about error compounding. i left it in on purpose.
- LSTM won't generalise to unseen epidemic regimes (a variant that behaves very differently from training data). SIR/SEIR won't capture time-varying β. neither is "the answer" — depends what you're trying to do.
- i haven't added uncertainty quantification to the LSTM. Monte Carlo dropout would be the easy way to do it but felt out of scope for a teaching demo.
- the model weights aren't saved between runs. if you want to compare different hyperparameters you'll have to note them down manually.

## stack

- Flask + scipy (ODE integration)
- PyTorch (LSTM)
- scikit-learn (MinMaxScaler)
- Plotly.js (charts, no server-side rendering needed)

## references

- Kermack & McKendrick (1927) — the original SIR paper
- Anderson & May (1991), *Infectious Diseases of Humans* — good textbook if you want the theory
- Hochreiter & Schmidhuber (1997) — original LSTM paper
