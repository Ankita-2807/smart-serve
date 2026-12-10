import pandas as pd
import joblib

model, columns = joblib.load("model.pkl")
ITEMS = ["Masala Dosa", "Cold Coffee", "Paneer Roll"]

def predict(date, holiday, occasion):
    d = pd.to_datetime(date)
    rows = []
    for item in ITEMS:
        rows.append({
            "dow": d.dayofweek,
            "month": d.month,
            "is_weekend": int(d.dayofweek >= 5),
            "holiday": int(holiday),
            "occasion": occasion,
            "item": item,
        })
    X = pd.get_dummies(pd.DataFrame(rows))
    X = X.reindex(columns=columns, fill_value=0)   # training jaisi columns
    result = model.predict(X)
    return {item: int(p) for item, p in zip(ITEMS, result)}