import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from generate_sample_data import generate_superstore_data

def run_predictive_pipeline():
    print("==================================================")
    print("  PROJECT: PREDICTIVE ANALYTICS USING HISTORICAL DATA")
    print("==================================================\n")
    
    # Phase 1: Load Data
    data_path = "Superstore.csv"
    if not os.path.exists(data_path):
        print("[Phase 1] Dataset not found locally. Generating synthetic Superstore dataset...")
        generate_superstore_data(data_path)
    else:
        print("[Phase 1] Loading existing Superstore.csv dataset...")
        
    df = pd.read_csv(data_path, encoding="latin1")
    print(f"[Phase 1] Raw data loaded successfully. Shape: {df.shape}")
    
    # Phase 2: Clean Data
    print("\n[Phase 2] Cleaning data and aggregating daily sales...")
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df = df.drop_duplicates().sort_values(by='Order Date')
    
    daily_sales = df.groupby('Order Date')['Sales'].sum().reset_index()
    daily_sales.columns = ['Date', 'Sales']
    daily_sales.set_index('Date', inplace=True)
    print(f"[Phase 2] Data cleaned and aggregated. Days tracked: {len(daily_sales)}")
    
    # Phase 3: Visualize Historical Trend
    print("\n[Phase 3] Saving historical trend visualization to 'historical_trend.png'...")
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 6))
    plt.plot(daily_sales.index, daily_sales['Sales'], color='#1f77b4', linewidth=1.5)
    plt.title('Superstore Daily Sales Over Time (Historical Trend)', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Sales ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig("historical_trend.png")
    plt.close()
    print("[Phase 3] Plot saved successfully.")
    
    # Phase 4: Feature Engineering
    print("\n[Phase 4] Engineering time-based features (Calendar components & Lags)...")
    reg_df = daily_sales.copy()
    reg_df['Year'] = reg_df.index.year
    reg_df['Month'] = reg_df.index.month
    reg_df['Day'] = reg_df.index.day
    reg_df['DayOfWeek'] = reg_df.index.dayofweek
    reg_df['Lag_1'] = reg_df['Sales'].shift(1)
    reg_df['Lag_7'] = reg_df['Sales'].shift(7)
    reg_df = reg_df.dropna()
    
    # Phase 5: Train Models
    print("\n[Phase 5] Training Models (Random Forest vs ARIMA)...")
    train_size = int(len(reg_df) * 0.8)
    
    # Regression split
    train_reg, test_reg = reg_df.iloc[:train_size], reg_df.iloc[train_size:]
    features = ['Year', 'Month', 'Day', 'DayOfWeek', 'Lag_1', 'Lag_7']
    X_train, y_train = train_reg[features], train_reg['Sales']
    X_test, y_test = test_reg[features], test_reg['Sales']
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    
    # Time-series split
    train_ts = daily_sales['Sales'].iloc[:train_size]
    test_ts = daily_sales['Sales'].iloc[train_size:]
    
    arima_model = ARIMA(train_ts, order=(1, 1, 1))
    arima_fit = arima_model.fit()
    arima_predictions = arima_fit.forecast(steps=len(test_ts))
    
    # Phase 6: Evaluate Accuracy
    print("\n[Phase 6] Evaluating Model Accuracy Metrics...")
    rf_mae = mean_absolute_error(y_test, rf_predictions)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
    rf_r2 = r2_score(y_test, rf_predictions)
    
    arima_mae = mean_absolute_error(test_ts, arima_predictions)
    arima_rmse = np.sqrt(mean_squared_error(test_ts, arima_predictions))
    arima_r2 = r2_score(test_ts, arima_predictions)
    
    print("\n================ MODEL COMPARISON RESULTS ================")
    print(f"Random Forest Regressor -> MAE: ${rf_mae:.2f} | RMSE: ${rf_rmse:.2f} | R²: {rf_r2:.4f}")
    print(f"ARIMA Time-Series Model -> MAE: ${arima_mae:.2f} | RMSE: ${arima_rmse:.2f} | R²: {arima_r2:.4f}")
    print("==========================================================")
    
    # Phase 7: Visualize Predictions
    print("\n[Phase 7] Saving actual vs predicted comparison graph to 'predictions_comparison.png'...")
    plt.figure(figsize=(14, 7))
    plt.plot(test_reg.index, y_test, label='Actual Sales', color='black', alpha=0.6, linewidth=2)
    plt.plot(test_reg.index, rf_predictions, label='Random Forest Predictions', color='green', linestyle='--', linewidth=1.5)
    plt.plot(test_reg.index, arima_predictions, label='ARIMA Predictions', color='red', linestyle=':', linewidth=1.5)
    plt.title('Actual Sales vs Model Predictions (Test Period)', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig("predictions_comparison.png")
    plt.close()
    print("[Phase 7] Plot saved successfully.")
    
    print("\n[Phase 8] Pipeline Execution Completed Successfully!")

if __name__ == "__main__":
    run_predictive_pipeline()
