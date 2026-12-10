import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# 1. data padho
df = pd.read_csv("data/sales.csv", parse_dates=["date"])

# 2. date se nayi columns banao
df["dow"] = df["date"].dt.dayofweek          # Monday=0 ... Sunday=6
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["dow"] >= 5).astype(int)

# 3. text ko numbers mein badlo
X = pd.get_dummies(df[["dow", "month", "is_weekend",
                       "holiday", "occasion", "item"]])
y = df["servings_sold"]                      # jo predict karna hai

# 4. 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. model train karo
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 6. accuracy check
pred = model.predict(X_test)
print("MAE (average galti):", round(mean_absolute_error(y_test, pred), 2))

# 7. model save karo
joblib.dump((model, X.columns.tolist()), "model.pkl")
print("Model saved as model.pkl")