# 🚗 Used Car Price Valuation Tool

An end-to-end machine learning application that estimates the market value of a used car and tells you whether a seller's asking price is a **Great Deal**, a **Fair Price**, or **Overpriced**.

Built with Scikit-Learn and Streamlit, with SHAP explainability and a natural-language query interface powered by PandasAI.

![Valuation Tool](Images_Of_Model/Screenshot%202026-02-05%20203336.png)

## 📊 Overview

The project analyses 4,009 used-car listings across 57 brands to model price depreciation, then serves a Random Forest Regressor through an interactive two-tab web app.

**Key Features**

- **Data Cleaning** — parses currency and mileage strings into numerics, encodes accident and title history as binary flags, and removes outliers outside the $2,000–$150,000 range.
- **Feature Engineering** — derives vehicle age from model year, and collapses 1,898 high-cardinality model names into the top 50 plus an `Other` bucket to prevent feature explosion.
- **Machine Learning** — a Scikit-Learn `Pipeline` combining a `ColumnTransformer` and `OneHotEncoder` with a `RandomForestRegressor`, expanding 8 raw inputs into 159 encoded features.
- **Explainability** — SHAP `TreeExplainer` waterfall plots show exactly how each feature pushed a valuation above or below the baseline.
- **Generative AI** — ask the dataset questions in plain English (e.g. *"Compare average price of Acura vs BMW"*), with a pandas fallback so core questions work even without an LLM configured.
- **Market Insights** — interactive Plotly price-distribution histograms per brand.

## 📈 Model Performance

Evaluated on a held-out test set of 744 listings (80/20 split, `random_state=42`):

| Metric | Value |
| --- | --- |
| R² Score | 0.68 |
| Mean Absolute Error | $9,746 |
| Training rows | 2,974 |
| Test rows | 744 |

The model uses 8 features and deliberately ignores `engine`, `ext_col`, and `int_col`. Trim-level variation within a single model name is the main unmodelled driver of the remaining error.

## 🛠️ Tech Stack

**Python** · **Pandas** · **NumPy** · **Scikit-Learn** · **SHAP** · **Streamlit** · **Plotly** · **PandasAI**

## 📂 Project Structure

```
├── app.py                  # Streamlit application (valuation + market insights)
├── requirements.txt        # Python dependencies
├── dataset/
│   └── used_cars.csv       # Raw listings dataset
├── Notebooks/
│   └── used_cars_price_predict.ipynb   # EDA, cleaning, and model training
├── model/
│   └── car_model.pkl       # Trained pipeline (generated — see setup below)
└── Images_Of_Model/        # Application screenshots
```

## 🚀 How to Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/praneeth5500/End-to-End-Price-Prediction-System-with-GenAI-Integration.git
```

**2. Install the dependencies**

```bash
pip install -r requirements.txt
```

**3. Generate the trained model**

The trained `car_model.pkl` is not included in this repository because it exceeds GitHub's file size limit. Generate it by running every cell in `Notebooks/used_cars_price_predict.ipynb` — the final cell writes the model to `model/car_model.pkl`, which is where the app loads it from. Training takes under a minute.

**4. Launch the app**

```bash
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## 🤖 Optional: Enable the GenAI Query Interface

The **Ask the Data** feature answers brand price comparisons out of the box using a built-in pandas fallback. To unlock free-form natural-language questions, install an LLM backend and provide an OpenAI API key:

```bash
pip install pandasai-litellm
```

Then set your key as an environment variable — never paste it into `app.py`, or it will be committed to the repository:

```bash
setx OPENAI_API_KEY "your-key-here"
```

## 📸 Screenshots

**Market Insights — price distribution by brand**

![Market Insights](Images_Of_Model/Screenshot%202026-02-05%20203257.png)

**Ask the Data — natural-language querying**

![Ask the Data](Images_Of_Model/Screenshot%202026-02-05%20203316.png)
