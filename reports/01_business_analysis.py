import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/credit_default_cleaned.csv")


# 1. Default Rate by Credit Segment
credit_default = (
    df.groupby(pd.qcut(df["credit_limit"], 5))["default"]
    .mean()
    .mul(100)
)

plt.figure(figsize=(10, 5))
credit_default.plot(kind="bar")
plt.title("Default Rate by Credit Limit")
plt.xlabel("Credit Limit Segment")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/default_rate_credit_limit.png", dpi=300)
plt.close()


# 2. Default Rate by Repayment Status
pay_default = (
    df.groupby("pay_sep")["default"]
    .mean()
    .mul(100)
)

plt.figure(figsize=(10, 5))
pay_default.plot(kind="bar")
plt.title("Default Rate by September Repayment Status")
plt.xlabel("September Repayment Status")
plt.ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("reports/default_rate_repayment_status.png", dpi=300)
plt.close()


# 3. Default Distribution
default_counts = df["default"].value_counts()

plt.figure(figsize=(7, 5))
default_counts.plot(kind="bar")
plt.title("Customer Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/default_distribution.png", dpi=300)
plt.close()


print("Business charts generated successfully!")