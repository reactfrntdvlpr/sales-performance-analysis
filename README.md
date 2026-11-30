# Sales Performance Analysis (Python + SQL + Machine Learning)

An end-to-end analysis of retail sales data: clean the data, answer business
questions with SQL, visualise the results, and build a simple model that predicts
whether an order will make a profit.

## Business questions
1. How are revenue and profit growing year over year?
2. Which sub-categories make money and which lose it?
3. How much do discounts hurt profit?
4. Which regions perform best?
5. Can we predict whether an order will be profitable?

## Tools
Python (Pandas, Matplotlib, scikit-learn), SQL (SQLite: CTEs, window functions, CASE), Git

## Project structure
```
data/sales.csv              dataset (see note below)
generate_sample_data.py     creates a sample dataset to try the project
analysis.py                 full pipeline: clean -> SQL -> charts -> ML -> findings
outputs/                    charts (PNG) and insights.txt
requirements.txt
```

## How to run
```
pip install -r requirements.txt
python generate_sample_data.py     # only if you do not have data/sales.csv
python analysis.py
```

## Important note about the data
The included `data/sales.csv` is SAMPLE data created by `generate_sample_data.py`.
It uses the same columns as the Kaggle "Sample - Superstore" dataset. To work with
real data, download Superstore from Kaggle, save it as `data/sales.csv` and run
`python analysis.py` again. Then update the numbers below with your real results.

## What the code does
- **Cleaning:** removes duplicate rows, fixes date types, fills missing Segment values.
- **SQL:** YoY growth with `LAG()`, profit by sub-category, discount bands with `CASE`, region summary.
- **Charts:** monthly revenue, profit by sub-category, margin by discount band, profit by region.
- **ML:** Random Forest classifier on Discount, Sales, Quantity, Category, Region and Segment,
  evaluated on a 20% test split.

## Findings on the sample data (replace with your real data results)
- Revenue grew every year; the biggest jump was 2023 (+31%).
- Orders with discounts above 30% had a -17% margin versus +17% with no discount.
- Tables and Machines were loss-making; Copiers had the best margin.
- The model reached about 96% accuracy; Discount was the strongest driver.

## Ideas to extend
Add a Power BI dashboard from the same data, try Logistic Regression for comparison,
or add a customer segmentation (RFM) step.
