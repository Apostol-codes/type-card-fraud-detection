"""
Generate realistic synthetic credit card transactions with fraud patterns built in.

Every customer gets a "home" location, a usual spending level and favourite
shops. Over 90 days they make ordinary purchases. A small share of cards are
"compromised": a fraudster then makes a short burst of purchases that follow
common real-world fraud patterns (card testing, online electronics sprees,
foreign card-present use). Some genuine customers also travel abroad or make
big one-off purchases, so the model has to learn the difference rather than
just spotting anything unusual.

Output: data/transactions.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_CUSTOMERS = 4000
DAYS = 90
COMPROMISED_SHARE = 0.15   # share of cards that suffer a fraud episode
TRAVELLER_SHARE = 0.06     # genuine customers who go abroad at some point

rng = np.random.default_rng(SEED)
START = pd.Timestamp("2026-01-01")

CATEGORIES = {
    # name: (typical amount in GBP, card present?, share of genuine spend)
    "grocery":        (35, 0.95, 0.28),
    "restaurants":    (28, 0.90, 0.14),
    "fuel":           (55, 0.98, 0.10),
    "transport":      (12, 0.70, 0.10),
    "online_retail":  (45, 0.00, 0.16),
    "subscriptions":  (12, 0.00, 0.07),
    "electronics":    (180, 0.40, 0.04),
    "travel":         (260, 0.10, 0.03),
    "jewellery":      (220, 0.80, 0.02),
    "gambling":       (40, 0.00, 0.03),
    "pharmacy":       (18, 0.95, 0.03),
}
CAT_NAMES = list(CATEGORIES)
CAT_WEIGHTS = np.array([v[2] for v in CATEGORIES.values()])
CAT_WEIGHTS = CAT_WEIGHTS / CAT_WEIGHTS.sum()


def genuine_hour(n):
    # Most spending happens in the day and evening; little overnight.
    hours = np.arange(24)
    w = np.exp(-0.5 * ((hours - 14) / 4.5) ** 2) + 0.03
    return rng.choice(hours, size=n, p=w / w.sum())


def make_customers():
    return pd.DataFrame({
        "customer_id": np.arange(N_CUSTOMERS),
        "spend_level": rng.lognormal(0, 0.45, N_CUSTOMERS),   # multiplies amounts
        "txns_per_day": rng.gamma(2.0, 0.9, N_CUSTOMERS) + 0.3,
        "online_lover": rng.random(N_CUSTOMERS) < 0.3,
    })


def genuine_transactions(c):
    n = rng.poisson(c.txns_per_day * DAYS)
    weights = CAT_WEIGHTS.copy()
    if c.online_lover:
        weights[CAT_NAMES.index("online_retail")] *= 2.2
        weights = weights / weights.sum()
    cats = rng.choice(CAT_NAMES, size=n, p=weights)
    base = np.array([CATEGORIES[k][0] for k in cats])
    amount = base * c.spend_level * rng.lognormal(0, 0.55, n)
    cp_prob = np.array([CATEGORIES[k][1] for k in cats])
    card_present = rng.random(n) < cp_prob
    day = rng.integers(0, DAYS, n)
    ts = START + pd.to_timedelta(day, "D") + pd.to_timedelta(genuine_hour(n), "h") \
        + pd.to_timedelta(rng.integers(0, 3600, n), "s")
    # Most purchases close to home; a few further away (commuting, day trips)
    distance = np.where(card_present, rng.exponential(6, n), 0.0)
    distance += np.where(rng.random(n) < 0.02, rng.uniform(50, 400, n), 0)
    # A pool of favourite merchants means repeat visits are common
    merchant = np.where(rng.random(n) < 0.7,
                        rng.integers(0, 25, n),          # regular shops
                        rng.integers(25, 5000, n))       # anywhere else
    return pd.DataFrame({
        "customer_id": c.customer_id, "timestamp": ts, "category": cats,
        "amount": amount.round(2), "card_present": card_present,
        "distance_from_home_km": distance.round(1), "foreign": False,
        "merchant_id": [f"{k}_{m}" for k, m in zip(cats, merchant)],
        "is_fraud": 0,
    })


def travel_episode(c):
    """A genuine customer goes abroad for a few days: looks unusual, isn't fraud."""
    start_day = rng.integers(5, DAYS - 7)
    n = rng.integers(6, 20)
    cats = rng.choice(["restaurants", "transport", "grocery", "travel", "jewellery"],
                      size=n, p=[0.4, 0.25, 0.2, 0.1, 0.05])
    base = np.array([CATEGORIES[k][0] for k in cats])
    ts = START + pd.to_timedelta(start_day + rng.uniform(0, 6, n), "D")
    return pd.DataFrame({
        "customer_id": c.customer_id, "timestamp": ts, "category": cats,
        "amount": (base * c.spend_level * rng.lognormal(0.1, 0.6, n)).round(2),
        "card_present": rng.random(n) < 0.85,
        "distance_from_home_km": rng.uniform(300, 9000, n).round(1),
        "foreign": True,
        "merchant_id": [f"{k}_abroad_{m}" for k, m in zip(cats, rng.integers(0, 10**6, n))],
        "is_fraud": 0,
    })


def fraud_episode(c):
    """A burst of fraud once the card details are stolen."""
    pattern = rng.choice(["card_testing", "online_spree", "cloned_card_abroad", "quiet"],
                         p=[0.3, 0.35, 0.2, 0.15])
    start = START + pd.to_timedelta(rng.uniform(3, DAYS - 2), "D")

    if pattern == "card_testing":
        # Several tiny online payments to check the card works, then a big one
        n = rng.integers(3, 8)
        cats = ["online_retail"] * n + ["electronics"]
        amounts = list(rng.uniform(0.5, 3.0, n)) + [rng.uniform(300, 1500)]
        gaps = np.cumsum(rng.exponential(0.15, n + 1))           # hours
        cp = [False] * (n + 1)
        dist = [0.0] * (n + 1)
        foreign = list(rng.random(n + 1) < 0.4)
    elif pattern == "online_spree":
        n = rng.integers(2, 6)
        cats = list(rng.choice(["electronics", "online_retail", "jewellery", "gambling"],
                               size=n, p=[0.4, 0.3, 0.15, 0.15]))
        amounts = list(rng.lognormal(5.6, 0.6, n))                # ~£270 typical
        gaps = np.cumsum(rng.exponential(1.0, n))
        cp = [False] * n
        dist = [0.0] * n
        foreign = list(rng.random(n) < 0.5)
    elif pattern == "cloned_card_abroad":
        n = rng.integers(2, 6)
        cats = list(rng.choice(["electronics", "jewellery", "grocery", "fuel"],
                               size=n, p=[0.35, 0.3, 0.2, 0.15]))
        amounts = list(rng.lognormal(5.2, 0.7, n))
        gaps = np.cumsum(rng.exponential(2.0, n))
        cp = [True] * n
        dist = list(rng.uniform(500, 9000, n))
        foreign = [True] * n
    else:
        # "Quiet" fraud that mimics normal spending: hard to catch on purpose
        n = rng.integers(1, 3)
        cats = list(rng.choice(["online_retail", "restaurants", "subscriptions"], size=n))
        amounts = list(rng.lognormal(3.6, 0.5, n))
        gaps = np.cumsum(rng.exponential(10, n))
        cp = [False] * n
        dist = [0.0] * n
        foreign = [False] * n

    # Fraudsters lean towards night-time hours
    ts = start + pd.to_timedelta(np.array(gaps), "h")
    night_shift = rng.random(len(ts)) < 0.45
    ts = pd.DatetimeIndex([t.normalize() + pd.Timedelta(hours=int(rng.integers(0, 5)),
                                                         minutes=int(rng.integers(0, 60)))
                           if s else t for t, s in zip(ts, night_shift)])
    k = len(cats)
    return pd.DataFrame({
        "customer_id": c.customer_id, "timestamp": ts, "category": cats,
        "amount": np.round(amounts, 2), "card_present": cp,
        "distance_from_home_km": np.round(dist, 1), "foreign": foreign,
        "merchant_id": [f"{cat}_fraud_{m}" for cat, m in zip(cats, rng.integers(0, 10**6, k))],
        "is_fraud": 1, "fraud_pattern": pattern,
    })


def add_behaviour_features(df):
    """Features a real bank would compute from a customer's own history."""
    df = df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)
    df["hour"] = df.timestamp.dt.hour
    df["is_night"] = df.hour.between(0, 5).astype(int)

    g = df.groupby("customer_id", group_keys=False)
    # How many payments this card made in the previous 1 hour and 24 hours
    ones = pd.Series(1, index=df.index)
    for window, name in [("1h", "txns_last_1h"), ("24h", "txns_last_24h")]:
        counts = (df.assign(one=ones).set_index("timestamp")
                    .groupby("customer_id")["one"].rolling(window).sum()
                    .reset_index(drop=True))
        df[name] = (counts.values - 1).astype(int)   # exclude the current payment

    # Amount compared with this customer's own past average (no peeking ahead)
    past_mean = g["amount"].apply(lambda s: s.expanding().mean().shift(1))
    df["amount_vs_usual"] = (df.amount / past_mean).fillna(1.0).round(3)

    # First time this card has been used at this merchant?
    df["new_merchant"] = (~df.duplicated(["customer_id", "merchant_id"])).astype(int)

    # Hours since the previous payment on this card
    df["hours_since_last"] = (g["timestamp"].diff().dt.total_seconds() / 3600).fillna(48).round(2)
    return df


def main():
    customers = make_customers()
    parts = []
    compromised = rng.random(N_CUSTOMERS) < COMPROMISED_SHARE
    travellers = rng.random(N_CUSTOMERS) < TRAVELLER_SHARE
    for i, c in customers.iterrows():
        parts.append(genuine_transactions(c))
        if travellers[i]:
            parts.append(travel_episode(c))
        if compromised[i]:
            parts.append(fraud_episode(c))
    df = pd.concat(parts, ignore_index=True)
    df["fraud_pattern"] = df["fraud_pattern"].fillna("none")
    df = add_behaviour_features(df)
    df.insert(0, "transaction_id", np.arange(len(df)))
    df["card_present"] = df.card_present.astype(int)
    df["foreign"] = df.foreign.astype(int)

    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print(f"{len(df):,} transactions, {df.is_fraud.sum():,} fraud "
          f"({df.is_fraud.mean():.2%})")
    print(df.groupby("fraud_pattern").size())


if __name__ == "__main__":
    main()
