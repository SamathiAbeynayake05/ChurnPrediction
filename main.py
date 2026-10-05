import pandas as pd
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

missing_count = pd.to_numeric(df['TotalCharges'], errors='coerce').isna().sum()
print(missing_count)
