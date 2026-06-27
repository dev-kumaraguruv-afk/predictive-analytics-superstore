# Predictive Analytics Using Historical Data 📈
**Virtual Internship Project**

## 📌 Project Overview
This project builds a predictive analytics framework to forecast future sales trends from historical retail data. It cleans and transforms raw transactional data into daily sales time-series, performs feature engineering (calendar components and lag variables), and compares a **Machine Learning Regression Model (Random Forest)** against a **Statistical Time-Series Model (ARIMA)**.

---

## 🚀 Project Structure
* `predictive_analytics.ipynb`: Interactive Jupyter / Google Colab notebook split into 8 modular phases.
* `main.py`: Standalone Python script running the complete pipeline end-to-end and saving plots locally.
* `generate_sample_data.py`: Helper script to generate a synthetic `Superstore.csv` dataset for instant local testing.
* `requirements.txt`: Python packages required for local execution.

---

## 🛠️ Installation & Quick Start

### 1. Run via Google Colab
Upload `predictive_analytics.ipynb` directly to [Google Colab](https://colab.research.google.com/) and run cells sequentially!

### 2. Run Locally in Terminal
```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python main.py
```

---

## 📊 Model Evaluation Summary
The models are evaluated on unseen test data using standard metrics:
* **MAE (Mean Absolute Error):** Average dollar error per daily prediction.
* **RMSE (Root Mean Squared Error):** Penalizes large forecast errors.
* **R² Score:** Proportion of variance explained by the model.

---

## 💡 Key Internship Takeaways
1. **Feature Engineering Impact:** Adding calendar indicators (`Month`, `DayOfWeek`) and demand memory (`Lag_1`, `Lag_7`) allows tree-based regressors to capture holiday spikes far more accurately than basic ARIMA models.
2. **Business Application:** Accurate daily demand forecasting helps store managers streamline stock replenishment, prevent stockouts during peak Q4 sales, and optimize labor allocation.
