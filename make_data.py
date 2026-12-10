import pandas as pd
import numpy as np
import os

np.random.seed(42)                       # har baar same random numbers aaye

os.makedirs("data", exist_ok=True)       # data folder na ho to bana de

dates = pd.date_range("2026-01-01", "2026-06-30")   # 6 mahine ki dates

# har item ki normal roz ki sales
base = {"Masala Dosa": 60, "Cold Coffee": 40, "Paneer Roll": 50}

# festival wali dates
festivals = [
    "2026-01-10", "2026-01-14", "2026-01-18", "2026-01-26",
    "2026-02-14", "2026-02-15", "2026-02-22",
    "2026-03-04", "2026-03-07", "2026-03-15", "2026-03-21",
    "2026-04-04", "2026-04-14", "2026-04-19",
    "2026-05-09", "2026-05-17",
    "2026-06-06", "2026-06-14",
] 

rows = []
for d in dates:
    is_fest = str(d.date()) in festivals
    for item, b in base.items():
        s = b
        if d.weekday() >= 5:      # Saturday/Sunday
            s = s * 1.3           # 30% zyada
        if is_fest:
            s = s * 1.5           # 50% zyada
        s = s + np.random.randint(-8, 8)   # thoda random upar-neeche
        rows.append([
            d.date(), d.day_name(), item, int(s),
            int(is_fest), "Festival" if is_fest else "None"
        ])

df = pd.DataFrame(rows, columns=["date", "day", "item",
                                 "servings_sold", "holiday", "occasion"])
df.to_csv("data/sales.csv", index=False)
print("Done! Total rows:", len(df))