# U.S. Recession Predictor

A logistic regression model that estimates the probability of a U.S. recession starting within the next 12 months, using live economic data from the Federal Reserve (FRED).

![Recession probability chart](recession_probability.png)

## Results

<!-- Fill these in after you run the script -->
- **Out-of-sample AUC:** X.XX (trained on 1983–2005, tested on 2006–present)
- **2008 Financial Crisis:** flagged X months before it started
- **2020 COVID recession:** X
- **Current recession probability:** X%

## How it works

The model uses three leading indicators that economists watch:

| Feature | Source | Why it matters |
|---|---|---|
| Yield curve spread (10yr − 3mo Treasury) | `T10Y3M` | Inversions have come before every U.S. recession since the 1960s |
| Sahm rule indicator | `UNRATE` | Rise in the 3-month average unemployment rate vs. its 12-month low |
| Jobless claims, year-over-year % change | `ICSA` | Layoffs pick up before the broader economy turns |

The target is whether an NBER recession (`USREC`) begins in any of the next 12 months. The model is trained only on data through 2005, so everything after that is a true out-of-sample test, including the 2008 and 2020 recessions.

## Run it

```bash
pip install -r requirements.txt
python recession_predictor.py
```

No API key needed. Data downloads directly from FRED every time you run it, so the latest probability is always current.

## Limitations

- Only four recessions since 1983, so the sample is small.
- COVID was an external shock, and no economic model would have predicted it from these indicators.
- Recession dates come from NBER, which announces them months after the fact.

## Tools

Python, pandas, scikit-learn, matplotlib
