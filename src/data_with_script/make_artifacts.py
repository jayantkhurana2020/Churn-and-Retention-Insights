import argparse, json, joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    ap = argparse.ArgumentParser(description="Train LR from synthetic_customers.csv and export artifacts.")
    ap.add_argument("--input", type=str, default="synthetic_customers_only.csv",
        help="Path to CSV (default: synthetic_customers_only.csv)"
    )
    ap.add_argument("--target", type=str, default="label_churn_risk", help="Target column (1=risk, 0=not)")
    ap.add_argument("--user_id_col", type=str, default="user_id", help="User ID column (optional)")
    ap.add_argument("--outdir", type=str, default="artifacts",
        help="Output directory (default: artifacts/)"
    )
    # Always percentile-based tiers; allow adjusting quantiles if desired
    ap.add_argument("--low_q", type=float, default=0.33, help="Quantile for Low/Med split (default 0.33)")
    ap.add_argument("--high_q", type=float, default=0.66, help="Quantile for Med/High split (default 0.66)")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"CSV not found: {in_path}")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # --- Load data
    df = pd.read_csv(in_path)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in {in_path.name}")

    # Separate X, y
    drop_cols = [args.target]
    user_id_col = args.user_id_col if args.user_id_col in df.columns else None
    if user_id_col:
        drop_cols.append(user_id_col)

    y = df[args.target].values
    X = df.drop(columns=drop_cols, errors="ignore")

    # Auto-detect numeric vs categorical
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]

    # --- Preprocess & model
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          # NOTE: keep as-is per your codebase; if your sklearn errors, switch to sparse=False
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])

    lr = LogisticRegression(class_weight="balanced", max_iter=1000)
    model = CalibratedClassifierCV(lr, method="sigmoid", cv=3)
    pipe = Pipeline([("pre", pre), ("clf", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    pipe.fit(X_train, y_train)

    # --- Metrics
    proba = pipe.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, proba))
    ap = float(average_precision_score(y_test, proba))
    k = max(1, int(0.10 * len(proba)))  # top 10%
    top_idx = np.argsort(-proba)[:k]
    p_at_10 = float(precision_score(y_test[top_idx], np.ones_like(top_idx)))

    metrics = {"roc_auc": auc, "pr_auc": ap, "precision_at_10pct": p_at_10}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved:", out / "metrics.json")

    # --- Coefficients (feature drivers)
    coefs = []
    for cc in pipe.named_steps["clf"].calibrated_classifiers_:
        base_lr = cc.estimator
        coefs.append(base_lr.coef_[0])
    coef_mean = np.mean(np.stack(coefs, axis=0), axis=0)

    oh = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["oh"]
    num_names = numeric
    cat_names = list(oh.get_feature_names_out(categorical)) if len(categorical) else []
    feature_names = num_names + cat_names

    coef_df = pd.DataFrame({"feature": feature_names, "coef": coef_mean}).sort_values("coef", ascending=False)
    coef_df.to_csv(out / "logreg_coefficients.csv", index=False)
    print("Saved:", out / "logreg_coefficients.csv")

    # --- Score full dataset
    full_proba = pipe.predict_proba(X)[:, 1]
    scored = pd.DataFrame({
        (user_id_col or "row_id"): df[user_id_col] if user_id_col else np.arange(len(df)),
        "churn_probability": full_proba
    })

    # GLOBAL: percentile-based risk tiers (always on)
    low_thr  = float(np.quantile(full_proba, args.low_q))
    high_thr = float(np.quantile(full_proba, args.high_q))
    bins = [-0.001, low_thr, high_thr, 1.0]
    labels = ["Low", "Medium", "High"]
    scored["risk_tier"] = pd.cut(
        scored["churn_probability"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # --- Cross-country calibration (Local tiers + normalized score)
    if "country" in df.columns:
        scored["country"] = df["country"].values
    else:
        scored["country"] = "IN"

    # (A) Local tiers per country (33/66 percentile split inside each country)
    def _local_tier(s: pd.Series) -> pd.Series:
        q1 = s.quantile(0.33)
        q2 = s.quantile(0.66)
        return pd.cut(s, bins=[-0.001, q1, q2, 1.0], labels=["Low","Medium","High"], include_lowest=True)

    scored["local_risk_tier"] = (
        scored.groupby("country")["churn_probability"].transform(_local_tier)
    )

    # (B) Cross-country normalization (z-score within each country)
    stats = scored.groupby("country")["churn_probability"].agg(["mean","std"])
    stats.columns = ["mu_country","sigma_country"]
    scored = scored.merge(stats, left_on="country", right_index=True, how="left")
    scored["global_norm_score"] = (
        (scored["churn_probability"] - scored["mu_country"])
        / scored["sigma_country"].replace(0, np.nan)
    )

    scored.to_csv(out / "scored_customers.csv", index=False)
    print("Saved:", out / "scored_customers.csv")

    # --- Save model
    joblib.dump(pipe, out / "logreg_pipeline.joblib")
    print("Saved:", out / "logreg_pipeline.joblib")

    # Convenience: copy original CSV into artifacts for one-bundle portability
    df.to_csv(out / "synthetic_customers.csv", index=False)
    print("Saved:", out / "synthetic_customers.csv")

    # Final summary to console
    print("\n=== SUMMARY ===")
    print("Metrics:", metrics)
    print(f"Artifacts written to: {out.resolve()}")
    print("Percentile thresholds used:", {"low_q": args.low_q, "high_q": args.high_q, "low": low_thr, "high": high_thr})
    print("Top +5 risk-increasing features:")
    print(coef_df.head(5).to_string(index=False))
    print("\nTop +5 risk-decreasing features:")
    print(coef_df.tail(5).sort_values('coef').to_string(index=False))


if __name__ == "__main__":
    main()
