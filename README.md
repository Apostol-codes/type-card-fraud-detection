# Credit Card Fraud Detection

A machine learning project that spots fraudulent card payments, built on realistic synthetic data so it can be shared publicly with no real customer information.

## The problem

Fraud is rare. In this dataset only about **0.3%** of payments are fraudulent. That makes it hard to catch: a model that simply says "never fraud" would be 99.7% accurate and completely useless. So the real question is how much fraud you can catch without drowning your analysts in false alarms.

## What's in here

| File | What it does |
|---|---|
| `generate_data.py` | Creates ~760,000 synthetic card payments from 4,000 made-up customers over 90 days, with fraud built in |
| `train_model.py` | Trains and compares two models, then prints how well each one does |
| `export_dashboard_data.py` | Saves the results for the interactive dashboard |
| `requirements.txt` | The Python libraries needed |

## How the fake data works

Each customer gets their own spending habits: how much they usually spend, how often, and which shops they go back to. A share of cards then get "compromised", and a fraudster makes a short burst of payments following one of four real-world patterns:

- **Card testing**: several tiny online payments to check the card works, followed by one big purchase
- **Online spending spree**: high-value electronics, jewellery or gambling payments with no card present
- **Cloned card used abroad**: a physical copy of the card used far from home
- **Quiet fraud**: small, ordinary-looking payments, designed to be hard to catch

To keep it honest, some genuine customers also travel abroad and make unusual purchases, so the model can't just flag anything out of the ordinary.

## Signals the model uses

Like a real bank, the model looks at each payment in the context of the customer's own history:

- Amount, and how it compares with this customer's usual spending
- Merchant category, and whether this card has used that merchant before
- Whether the card was physically present, and whether the payment was foreign
- Distance from home and hour of day
- How many payments the card made in the last hour and last 24 hours, and the time since the previous one

## Models

1. **Logistic regression**: a simple, explainable baseline
2. **Gradient boosting**: a stronger model that can learn combinations of signals (for example foreign *and* new merchant *and* night-time)

The data is split **by time**: models learn from the first 70 days and are tested on the last 20 days they've never seen, which is how a fraud model is really used.

## Results (test period)

| Model | PR-AUC | Fraud caught | Alert accuracy | False alarms |
|---|---|---|---|---|
| Gradient boosting | **0.920** | 81% | 95% | 23 |
| Logistic regression | 0.661 | 96% | 8% | 5,970 |

*At an alert threshold of 0.5. The dashboard lets you move the threshold and see the trade-off.*

**What this shows:**

- Gradient boosting is far better overall. At the same threshold, the logistic regression catches a bit more fraud, but only 8% of its alerts are real, so analysts would wade through about 6,000 false alarms in 20 days.
- Card testing is the easiest to catch (98%), with online sprees and cloned cards abroad around 72 to 76%. **Quiet fraud is the hardest** (about 4%), because it's designed to look like normal spending. That mirrors real life.
- Whether a payment is foreign, how far it is from home and the merchant category are the strongest signals.

## Key terms

- **Recall (fraud caught)**: of all the fraud that happened, how much the model flagged
- **Precision (alert accuracy)**: of the payments flagged, how many were really fraud
- **PR-AUC**: one score that sums up precision and recall across every threshold; good for rare events like fraud

## Run it yourself

```bash
pip install -r requirements.txt
python generate_data.py           # makes data/transactions.csv
python train_model.py             # trains and compares the models
python export_dashboard_data.py   # saves results for the dashboard
```

## About me

I'm a financial crime and RegTech consultant based in London, with a background in criminology, investigations and due diligence. This project is part of exploring how data science can support fraud detection.

[Connect on LinkedIn](https://www.linkedin.com/in/nikita-apostol-885522254/)
