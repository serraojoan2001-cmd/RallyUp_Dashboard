# 🏸 RallyUp — Badminton Matchmaking Analytics Dashboard

A multi-page Streamlit dashboard analysing primary-research survey data for **RallyUp**, a badminton
queuing/matchmaking company in the Sharjah–Karama corridor of Dubai. Focus: competitive games in a fun,
social environment, with no partner-hunting.

## Pages
- **Executive Overview** (`app.py`) — headline KPIs and competitive positioning
- **Classification** — predicts who converts, with feature importance + live predictor
- **Clustering** — customer segments via k-means, elbow-validated, with a rich cluster map
- **Regression** — drivers of commitment, price rating, and NPS
- **Association Mining** — Apriori rules: which traits co-occur and which predict conversion
- **Geographic** — demand mapped across the corridor, with a launch-priority score
- **Marketing** — positioning vs competitors, NPS, offers
- **Persona & Predictive** — persona fingerprints and expected-converts modelling
- **Deep Drill-down** — live filters + court-grouping quality

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data
`data/survey_clean.csv` — 500 feature-engineered responses (synthetic pilot data).
`data/survey_raw.csv` — the pre-cleaning version, for reference.
Replace the clean CSV with real survey data (same columns) and every page recalculates.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. Go to share.streamlit.io → New app → point at `app.py` → Deploy.

The light theme and colour scheme are enforced in code (`utils/common.py`), so no hidden `.streamlit`
config file is required for GitHub's web uploader.
