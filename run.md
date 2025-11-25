# Retention Dashboard

This repo contains a simple FastAPI backend and a Streamlit frontend for exploring churn predictions.

Prerequisites
- Python 3.10+
- artifacts/ directory containing:
- logreg_pipeline.joblib
- scored_customers.csv

Run backend locally

```bash
cd \src\app
python -m venv .venv
.venv\Scripts\activate # on Windows or source .venv/bin/activate # 
venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000
```

Run Streamlit frontend

```bash
cd \src\app
.venv\Scripts\activate
streamlit run frontend/streamlit_app.py
```

Notes
- The backend expects the joblib pipeline to accept the same feature columns used when training. If you send mismatched columns to /score you'll get an error.
- For local quick exploration you can keep `use_backend` unchecked and Streamlit will read artifacts/scored_customers.csv directly.