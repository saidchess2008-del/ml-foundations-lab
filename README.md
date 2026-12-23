# ml-foundations-lab

A practical repository focused on Python, NumPy, Pandas, and data preparation techniques for machine learning.

## Structure
— `week_01_numpy_pandas_eda/day1_numpy_practice.py` — basic operations with NumPy arrays
— `week_01_numpy_pandas_eda/day2_matrices_similarity.py` — broadcasting, Z-score, matrix operations, Euclidean distance, and cosine similarity
— `week_01_numpy_pandas_eda/day3_pandas.py` — practical exercises and an EDA (Exploratory Data Analysis) scenario using Pandas

## Daily Progress

### Days 1–2 — NumPy and Linear Algebra
- **Files:** `week_01_numpy_pandas_eda/day1_numpy_practice.py`, `week_01_numpy_pandas_eda/day2_matrices_similarity.py`
- **Topics covered:** broadcasting for rows and columns, standardization (Z-score), matrix multiplication and transposition, as well as distance and similarity metrics.

### Day 3 — Pandas, EDA, and Consolidation
- **Certificate:** Kaggle Pandas (Dec 23, 2026)
- **File:** `week_01_numpy_pandas_eda/day3_pandas.py`
- **Daily Tasks:**
  1. **Missing Value Audit:** Calculate the proportion of `NaN` values ​​per column; fill numerical fields with the median and categorical fields with `'Unknown'`; verify that `isna().sum().sum() == 0`.
  2. **Outlier Analysis:** Determine boundaries using the IQR method (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`), apply clipping, and compare the output of `describe()` before and after.
  3. **Aggregations and Grouping:** Generate a summary for a key category (including `count`, `mean`, `median`, and `max`) and sort the top segments.
  4. **Feature Engineering:** Create 1–2 new features (e.g., ratios between variables or quantile-based bins using `pd.qcut`).
  5. **Conclusions:** Document the primary data issues and hypotheses for a baseline model in a comment or report.
- **Acceptance Criteria:** The script runs without errors; no temporary files (such as `.venv` or `__pycache__`) are present; the CI pipeline for the `main` branch passes successfully.