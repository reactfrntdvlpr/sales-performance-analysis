"""
Sales Performance Analysis
Steps: load -> clean -> SQL analysis -> charts -> simple ML model -> insights
Run:   python analysis.py
"""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA = Path("data/sales.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
insights = []


def note(text):
    print(text)
    insights.append(text)


# ---------------------------------------------------------------- 1. LOAD
try:
    df = pd.read_csv(DATA)
except UnicodeDecodeError:           # the Kaggle Superstore file needs this
    df = pd.read_csv(DATA, encoding="latin-1")
note(f"Rows loaded: {len(df)}")

# --------------------------------------------------------------- 2. CLEAN
before = len(df)
df = df.drop_duplicates()
note(f"Duplicates removed: {before - len(df)}")

df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Segment"] = df["Segment"].fillna("Unknown")
df = df.dropna(subset=["Sales", "Profit"])
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
df["Profit Margin"] = df["Profit"] / df["Sales"]
note(f"Rows after cleaning: {len(df)}")

# ----------------------------------------------------------------- 3. SQL
con = sqlite3.connect(":memory:")
df.drop(columns=["Order Date"]).assign(OrderDate=df["Order Date"].dt.strftime("%Y-%m-%d")) \
  .to_sql("sales", con, index=False)


def q(sql):
    return pd.read_sql(sql, con)


yearly = q("""
    WITH y AS (
        SELECT Year, ROUND(SUM(Sales), 0) AS revenue, ROUND(SUM(Profit), 0) AS profit
        FROM sales GROUP BY Year)
    SELECT Year, revenue, profit,
           ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY Year))
                 / LAG(revenue) OVER (ORDER BY Year), 1) AS yoy_growth_pct
    FROM y ORDER BY Year""")
note("\nRevenue and YoY growth:\n" + yearly.to_string(index=False))

subcat = q("""
    SELECT Category, "Sub-Category" AS sub_category,
           ROUND(SUM(Sales), 0) AS revenue, ROUND(SUM(Profit), 0) AS profit,
           ROUND(100.0 * SUM(Profit) / SUM(Sales), 1) AS margin_pct
    FROM sales GROUP BY Category, "Sub-Category" ORDER BY profit DESC""")
note("\nProfit by sub-category:\n" + subcat.to_string(index=False))

discount = q("""
    SELECT CASE WHEN Discount = 0 THEN '0%'
                WHEN Discount <= 0.2 THEN '1-20%'
                WHEN Discount <= 0.3 THEN '21-30%'
                ELSE 'Above 30%' END AS discount_band,
           COUNT(*) AS orders, ROUND(SUM(Profit), 0) AS profit,
           ROUND(100.0 * SUM(Profit) / SUM(Sales), 1) AS margin_pct
    FROM sales GROUP BY discount_band
    ORDER BY MIN(Discount)""")
note("\nDiscount vs profit:\n" + discount.to_string(index=False))

region = q("""SELECT Region, ROUND(SUM(Sales),0) AS revenue, ROUND(SUM(Profit),0) AS profit,
              ROUND(100.0*SUM(Profit)/SUM(Sales),1) AS margin_pct
              FROM sales GROUP BY Region ORDER BY profit DESC""")
note("\nRegion performance:\n" + region.to_string(index=False))

monthly = q("SELECT Month, ROUND(SUM(Sales),0) AS revenue FROM sales GROUP BY Month ORDER BY Month")

# -------------------------------------------------------------- 4. CHARTS
plt.style.use("seaborn-v0_8-whitegrid")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(monthly["Month"], monthly["revenue"], color="#2A7F9E", linewidth=2)
ax.set_title("Monthly revenue"); ax.set_ylabel("Revenue")
ax.set_xticks(range(0, len(monthly), 6)); ax.set_xticklabels(monthly["Month"][::6], rotation=45)
fig.tight_layout(); fig.savefig(OUT / "1_monthly_revenue.png", dpi=150); plt.close(fig)

s = subcat.sort_values("profit")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(s["sub_category"], s["profit"], color=["#C0392B" if p < 0 else "#2A7F9E" for p in s["profit"]])
ax.set_title("Profit by sub-category"); ax.set_xlabel("Profit")
fig.tight_layout(); fig.savefig(OUT / "2_profit_by_subcategory.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(discount["discount_band"], discount["margin_pct"],
       color=["#C0392B" if m < 0 else "#1F3A5F" for m in discount["margin_pct"]])
ax.set_title("Profit margin by discount band"); ax.set_ylabel("Margin %")
fig.tight_layout(); fig.savefig(OUT / "3_discount_vs_margin.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(region["Region"], region["profit"], color="#1F3A5F")
ax.set_title("Profit by region"); ax.set_ylabel("Profit")
fig.tight_layout(); fig.savefig(OUT / "4_profit_by_region.png", dpi=150); plt.close(fig)

# ----------------------------------------------------------------- 5. ML
# Question: can we predict whether an order will be profitable?
df["Profitable"] = (df["Profit"] > 0).astype(int)
features = ["Category", "Sub-Category", "Region", "Segment", "Discount", "Quantity", "Sales"]
X = pd.get_dummies(df[features], columns=["Category", "Sub-Category", "Region", "Segment"])
y = df["Profitable"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
pred = model.predict(X_test)
note(f"\nProfitable-order model accuracy: {accuracy_score(y_test, pred):.2%}")
note(classification_report(y_test, pred, target_names=["Loss", "Profit"]))
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
note("Top 5 features driving profitability:\n" + imp.round(3).to_string())

# -------------------------------------------------------- 6. KEY FINDINGS
best, worst = subcat.iloc[0], subcat.iloc[-1]
high = discount.iloc[-1]
note("\nKEY FINDINGS")
note(f"- {best['sub_category']} is the most profitable sub-category ({best['margin_pct']}% margin).")
note(f"- {worst['sub_category']} earns the lowest profit ({worst['margin_pct']}% margin).")
note(f"- Orders with discounts above 30% have a {high['margin_pct']}% margin versus "
     f"{discount.iloc[0]['margin_pct']}% with no discount.")
note(f"- {region.iloc[0]['Region']} is the most profitable region.")

(OUT / "insights.txt").write_text("\n".join(insights), encoding="utf-8")
print("\nDone. Charts and insights.txt saved in the outputs/ folder.")
