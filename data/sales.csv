"""
Creates a SAMPLE retail sales dataset (synthetic) with the same columns as the
well-known Kaggle "Sample - Superstore" dataset.

Use this only to try the project quickly. For your resume, download the real
Superstore CSV from Kaggle, save it as data/sales.csv and re-run analysis.py.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

# sub-category: (category, typical unit price, base profit margin)
PRODUCTS = {
    "Chairs": ("Furniture", 260, 0.12), "Tables": ("Furniture", 480, 0.05),
    "Bookcases": ("Furniture", 330, 0.10), "Furnishings": ("Furniture", 60, 0.22),
    "Phones": ("Technology", 220, 0.18), "Accessories": ("Technology", 55, 0.25),
    "Copiers": ("Technology", 1200, 0.30), "Machines": ("Technology", 800, 0.08),
    "Paper": ("Office Supplies", 25, 0.40), "Binders": ("Office Supplies", 30, 0.30),
    "Storage": ("Office Supplies", 90, 0.12), "Art": ("Office Supplies", 20, 0.28),
}
REGIONS = {"West": 0.32, "East": 0.28, "Central": 0.23, "South": 0.17}
SEGMENTS = {"Consumer": 0.52, "Corporate": 0.30, "Home Office": 0.18}
SHIP = ["Standard Class", "Second Class", "First Class", "Same Day"]

# order dates: 2021-2024, more orders later in the year and in later years
days = pd.date_range("2021-01-01", "2024-12-31")
w = np.array([1 + 0.25 * (d.year - 2021) + (0.6 if d.month in (11, 12) else 0) for d in days])
order_dates = rng.choice(days, size=N, p=w / w.sum())

subs = rng.choice(list(PRODUCTS), size=N)
rows = []
for i in range(N):
    cat, price, margin = PRODUCTS[subs[i]]
    qty = int(rng.integers(1, 8))
    disc = float(rng.choice([0, 0.1, 0.2, 0.3, 0.4, 0.5], p=[0.45, 0.12, 0.18, 0.1, 0.1, 0.05]))
    sales = price * qty * (1 - disc) * rng.uniform(0.85, 1.15)
    profit = sales * (margin - 0.8 * disc) + rng.normal(0, sales * 0.03)
    od = pd.Timestamp(order_dates[i])
    rows.append({
        "Order ID": f"US-{od.year}-{100000 + i}",
        "Order Date": od.strftime("%Y-%m-%d"),
        "Ship Date": (od + pd.Timedelta(days=int(rng.integers(1, 8)))).strftime("%Y-%m-%d"),
        "Ship Mode": rng.choice(SHIP, p=[0.6, 0.2, 0.15, 0.05]),
        "Customer ID": f"C-{int(rng.integers(1, 800)):04d}",
        "Segment": rng.choice(list(SEGMENTS), p=list(SEGMENTS.values())),
        "Region": rng.choice(list(REGIONS), p=list(REGIONS.values())),
        "Category": cat, "Sub-Category": subs[i],
        "Sales": round(sales, 2), "Quantity": qty, "Discount": disc, "Profit": round(profit, 2),
    })

df = pd.DataFrame(rows)

# add a little mess on purpose so the cleaning step has something to do
df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)       # duplicates
df.loc[df.sample(20, random_state=2).index, "Segment"] = np.nan              # missing values

df.to_csv("data/sales.csv", index=False)
print(f"Saved data/sales.csv with {len(df)} rows")
