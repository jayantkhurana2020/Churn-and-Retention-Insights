"""
Streamlit front-end for interactive exploration. It loads artifacts/scored_customers.csv locally by default.
It can also call the backend API for live scoring or to fetch customer lists if you deploy the backend.
"""

import streamlit as st
import pandas as pd
import requests
from pathlib import Path
import altair as alt

BASE_DIR = Path(__file__).resolve().parent.parent 
ARTIFACTS = BASE_DIR / "artifacts"
SCORED_CSV = ARTIFACTS / "scored_customers.csv"

st.set_page_config(page_title="Churn Retention Dashboard", layout="wide")

st.title("Churn Retention Dashboard")

use_backend = st.sidebar.checkbox("Use backend API for live queries", value=False)
backend_url = st.sidebar.text_input("Backend base URL", value="http://localhost:8000")

if SCORED_CSV.exists() and not use_backend:
    df = pd.read_csv(SCORED_CSV)
else:
    # try to fetch a sample from backend
    try:
        resp = requests.get(f"{backend_url}/top_risky?n=50", timeout=5)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
    except Exception:
        st.error("Could not load data from artifacts/scored_customers.csv or backend. Place artifacts in the artifacts/ folder or enable backend and run it.")
        st.stop()

# Sidebar filters
countries = sorted(df['country'].unique().tolist())
sel_country = st.sidebar.selectbox("Country", options=["All"] + countries)
sel_risk = st.sidebar.multiselect("Global risk tiers", options=["Low","Medium","High"], default=["High","Medium","Low"])

# Filter data
dff = df.copy()
if sel_country != "All":
    dff = dff[df['country'] == sel_country]
if sel_risk:
    dff = dff[dff['risk_tier'].isin(sel_risk)]

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Customers", f"{len(dff)}")
col2.metric("Avg Churn Prob", f"{dff['churn_probability'].mean():.3f}")
col3.metric("% High Risk", f"{(dff['risk_tier']=='High').mean()*100:.1f}%")

# Churn distribution chart
st.subheader("Churn probability distribution")
chart = alt.Chart(dff).mark_bar().encode(
    alt.X("churn_probability:Q", bin=alt.Bin(maxbins=40)),
    y='count()'
).properties(width=800, height=300)
st.altair_chart(chart, use_container_width=True)

# Country comparison
st.subheader("Country comparison (boxplots)")
box = alt.Chart(df).transform_calculate(
    country='datum.country'
).mark_boxplot(extent=1.5).encode(
    x='country:N',
    y='churn_probability:Q'
).properties(width=900, height=350)
st.altair_chart(box, use_container_width=True)

# Top risky table
st.subheader("Top risky customers")
top = df.sort_values('churn_probability', ascending=False).groupby('country').head(10)
st.dataframe(top[['country','churn_probability','risk_tier','local_risk_tier','global_norm_score']])

# Live scoring widget
st.sidebar.subheader("Score a custom customer")
if st.sidebar.button("Score sample from top risky"):
    sample = top.iloc[0].to_dict()
    st.sidebar.write(sample)

if st.sidebar.button("Score custom (use backend)"):
    st.sidebar.write("Provide JSON features in the text box")

features_text = st.sidebar.text_area("Features JSON (for backend scoring)", value='{"feature1": 1, "feature2": "A"}', height=200)
if st.sidebar.button("Send to /score"):
    try:
        payload = {"features": eval(features_text)}
        resp = requests.post(f"{backend_url}/score", json=payload, timeout=5)
        resp.raise_for_status()
        st.sidebar.write(resp.json())
    except Exception as e:
        st.sidebar.error(f"scoring error: {e}")