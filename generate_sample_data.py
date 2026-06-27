import pandas as pd
import numpy as np

def generate_superstore_data(filename="Superstore.csv", num_days=1000):
    """
    Generates a synthetic Superstore dataset for demonstration and local testing.
    Creates columns: Order Date, Category, Region, Sales, Discount, Profit.
    """
    np.random.seed(42)
    date_range = pd.date_range(start="2021-01-01", periods=num_days, freq="D")
    
    records = []
    categories = ["Technology", "Furniture", "Office Supplies"]
    regions = ["East", "West", "Central", "South"]
    
    for date in date_range:
        # Generate 1 to 5 transactions per day
        num_transactions = np.random.randint(1, 6)
        for _ in range(num_transactions):
            cat = np.random.choice(categories)
            reg = np.random.choice(regions)
            
            # Base sales with seasonality (higher in Q4 / November & December)
            month_factor = 1.5 if date.month in [11, 12] else 1.0
            day_factor = 1.2 if date.dayofweek in [5, 6] else 1.0
            base_sales = np.random.uniform(50, 500)
            sales = round(base_sales * month_factor * day_factor, 2)
            
            discount = round(np.random.choice([0.0, 0.1, 0.2, 0.3]), 2)
            profit = round(sales * np.random.uniform(0.1, 0.4) - (sales * discount), 2)
            
            records.append({
                "Order Date": date.strftime("%Y-%m-%d"),
                "Category": cat,
                "Region": reg,
                "Sales": sales,
                "Discount": discount,
                "Profit": profit
            })
            
    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    print(f"Sample dataset generated successfully: '{filename}' ({len(df)} rows)")

if __name__ == "__main__":
    generate_superstore_data()
