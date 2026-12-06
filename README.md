# Sales Performance Analysis (Python + SQL + Machine Learning)

An end-to-end analysis of retail sales data: clean the data, answer business questions with SQL, visualise the results, and build a simple model that predicts whether an order will make a profit.

## Business questions
1. How are revenue and profit growing year over year?
2. Which sub-categories make money and which lose it?
3. How much do discounts hurt profit?
4. Which regions perform best?
5. Can we predict whether an order will be profitable?

## Dataset
Sample - Superstore, a public practice dataset of a US retailer (9,994 orders from 2014 to 2017). Source: Kaggle.

## Tools
Python (Pandas, Matplotlib, scikit-learn), SQL (SQLite: CTEs, window functions, CASE), Git

## Project structure
```
data/sales.csv        dataset
analysis.py           full pipeline: clean -> SQL -> charts -> ML -> findings
outputs/              charts (PNG) and insights.txt
requirements.txt
```

## How to run
```
pip install -r requirements.txt
python analysis.py
```

## What the code does
- **Cleaning:** removes duplicate rows, fixes date types, fills missing values.
- **SQL:** year-over-year growth with `LAG()`, profit by sub-category, discount bands with `CASE`, region summary.
- **Charts:** monthly revenue, profit by sub-category, margin by discount band, profit by region.
- **ML:** Random Forest classifier on Discount, Sales, Quantity, Category, Region and Segment, evaluated on a 20% test split.

## Findings
- Sales grew 29.5% in 2016 and 20.4% in 2017, after a small dip of 2.8% in 2015.
- Orders with discounts above 30% had a -48.2% profit margin, versus 29.5% for orders with no discount.
- Copiers had the best margin (37.2%). Tables (-8.6%), Bookcases (-3.0%) and Supplies (-2.5%) lost money overall.
- West was the most profitable region (14.9% margin); Central had the lowest margin (7.9%).
- The Random Forest model predicts whether an order is profitable with 94% accuracy. Discount was the strongest factor.
- Limitation: the model catches about 80% of loss-making orders, so around 1 in 5 are missed.

## Ideas to extend
Add a Power BI dashboard from the same data, try Logistic Regression for comparison, or add a customer segmentation (RFM) step.
