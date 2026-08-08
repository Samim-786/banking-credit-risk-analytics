from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=350)

X = dataset.data.features
y = dataset.data.targets

df = X.copy()
df["default_payment_next_month"] = y.iloc[:, 0]

df.to_csv("data/credit_default.csv", index=False)

print("Dataset saved!")
print("Shape:", df.shape)
print(df.head())