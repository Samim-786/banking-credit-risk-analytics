import pandas as pd
import sqlite3

df = pd.read_csv("data/credit_default_cleaned.csv")

conn = sqlite3.connect("data/credit_risk.db")

df.to_sql(
    "credit_customers",
    conn,
    if_exists="replace",
    index=False
)

print("Database created successfully!")

conn.close()