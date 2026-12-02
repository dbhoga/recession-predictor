import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

SERIES = {"T10Y3M": "spread", "UNRATE": "unrate", "ICSA": "claims", "USREC": "recession"}
FEATURES = ["spread", "sahm", "claims_yoy"]
HORIZON = 12
TRAIN_END = "2005-12-31"
THRESHOLD = 0.5


def fetch(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
    return df.iloc[:, 0].resample("MS").mean()


def build_dataset(raw):
    df = pd.DataFrame(index=raw.index)
    df["spread"] = raw["spread"]
    smooth = raw["unrate"].rolling(3).mean()
    df["sahm"] = smooth - smooth.shift(1).rolling(12).min()
    df["claims_yoy"] = raw["claims"].pct_change(12, fill_method=None) * 100
    df["recession"] = raw["recession"]
    future = pd.concat([raw["recession"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    df["target"] = future.max(axis=1).where(future.notna().all(axis=1))
    return df.dropna(subset=FEATURES)


def recession_starts(rec):
    rec = rec.fillna(0)
    return rec.index[(rec == 1) & (rec.shift(1) == 0)]


def lead_times(df, starts):
    out = {}
    for start in starts:
        window = df.loc[start - pd.DateOffset(months=18):start - pd.DateOffset(months=1), "prob"]
        signal = window[window >= THRESHOLD]
        out[start] = (start.year - signal.index[0].year) * 12 + start.month - signal.index[0].month if len(signal) else None
    return out


def plot(df, path="recession_probability.png"):
    fig, ax = plt.subplots(figsize=(12, 5))
    rec = df["recession"].fillna(0)
    ax.fill_between(df.index, 0, 1, where=rec == 1, color="grey", alpha=0.3, step="mid", label="NBER recession")
    ax.plot(df.index, df["prob"], color="#1f4e79", lw=1.6, label=f"P(recession in next {HORIZON} months)")
    ax.axhline(THRESHOLD, color="#c0392b", ls="--", lw=1, label="50% threshold")
    ax.axvline(pd.Timestamp(TRAIN_END), color="black", ls=":", lw=1)
    ax.text(pd.Timestamp(TRAIN_END), 1.02, " out-of-sample →", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Probability")
    ax.set_title("U.S. Recession Probability Model (Logistic Regression)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def run(raw):
    df = build_dataset(raw)
    train = df.loc[:TRAIN_END].dropna(subset=["target"])
    test = df.loc[TRAIN_END:].iloc[1:].dropna(subset=["target"])

    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[FEATURES], train["target"])
    df["prob"] = model.predict_proba(df[FEATURES])[:, 1]

    coefs = pd.Series(model[-1].coef_[0], index=FEATURES)
    test_prob = df.loc[test.index, "prob"]

    print(f"Data: {df.index[0]:%b %Y} – {df.index[-1]:%b %Y}")
    print(f"Train through {TRAIN_END[:4]}, test after\n")
    print("Standardized coefficients:")
    print(coefs.round(3).to_string(), "\n")
    print(f"Out-of-sample AUC:   {roc_auc_score(test['target'], test_prob):.3f}")
    print(f"Out-of-sample Brier: {brier_score_loss(test['target'], test_prob):.3f}\n")

    for start, lead in lead_times(df, recession_starts(df["recession"])).items():
        msg = f"{lead} months early" if lead else "missed"
        print(f"Recession starting {start:%b %Y}: {msg}")

    latest = df.iloc[-1]
    print(f"\nLatest ({df.index[-1]:%b %Y}) recession probability: {latest['prob']:.1%}")
    print(f"Chart saved to {plot(df)}")
    return df


if __name__ == "__main__":
    raw = pd.concat({name: fetch(sid) for sid, name in SERIES.items()}, axis=1)
    run(raw)
