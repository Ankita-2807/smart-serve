"""
Smart Serve - Food Demand Prediction (green theme)
Run with:  streamlit run app.py
Needs predict.py (+ model.pkl) and data/sales.csv from the same folder.
"""
import importlib
import os
import shutil
import subprocess
import sys

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Serve", page_icon="🍃", layout="centered")

# ----------------------------------------------------------------------------
# Load Ankita's model. If model.pkl was saved with another scikit-learn version,
# show a clear fix instead of a long error.
# ----------------------------------------------------------------------------
try:
    import predict as pm
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load the model (`predict.py` / `model.pkl`).\n\n"
        "Most likely `model.pkl` was saved with a different scikit-learn version. "
        "Open a terminal in this folder and run `python train.py`, then restart the app.\n\n"
        f"Details: {e}"
    )
    st.stop()


def sales_path() -> str:
    """Use data/sales.csv if it exists, else sales.csv in this folder."""
    for p in ("data/sales.csv", "sales.csv"):
        if os.path.exists(p):
            return p
    os.makedirs("data", exist_ok=True)
    return "data/sales.csv"


def html(block: str) -> None:
    """Render HTML (strip indentation so Markdown does not treat it as code)."""
    st.markdown(" ".join(l.strip() for l in block.splitlines() if l.strip()), unsafe_allow_html=True)


def csv_items() -> list:
    """Menu items found in sales.csv (so a new CSV with new dishes works)."""
    try:
        items = pd.read_csv(sales_path())["item"].dropna().astype(str).str.strip()
        return [i for i in dict.fromkeys(items) if i]
    except Exception:  # noqa: BLE001
        return []


def use_csv_items() -> list:
    """Tell predict.py which items to forecast, based on the data the model learns from."""
    found = csv_items()
    if found:
        pm.ITEMS = found
    return pm.ITEMS


ITEMS = use_csv_items()


def retrain():
    """Run train.py, reload the model. Returns (ok, message)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(here, "train.py")):
        return False, "train.py was not found next to app.py."
    run = subprocess.run([sys.executable, "train.py"], cwd=here, capture_output=True, text=True)
    if run.returncode != 0:
        return False, run.stderr[-400:] or "train.py failed."
    importlib.reload(pm)  # load the freshly trained model.pkl
    use_csv_items()
    mae = next((l.strip() for l in run.stdout.splitlines() if "MAE" in l), "")
    return True, mae


ALIASES = {"dates": "date", "day_date": "date", "dish": "item", "menu_item": "item", "item_name": "item",
           "name": "item", "servings": "servings_sold", "sold": "servings_sold", "quantity": "servings_sold",
           "qty": "servings_sold", "units": "servings_sold", "units_sold": "servings_sold"}


def clean_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn an uploaded CSV into the format train.py expects, or raise ValueError with a clear reason."""
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns=ALIASES)
    missing = [c for c in ("date", "item", "servings_sold") if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing) + ". Your CSV needs at least: date, item, servings_sold.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["servings_sold"] = pd.to_numeric(df["servings_sold"], errors="coerce")
    df["item"] = df["item"].astype(str).str.strip()
    df = df.dropna(subset=["date", "servings_sold"])
    df = df[(df["item"] != "") & (df["item"].str.lower() != "nan") & (df["servings_sold"] >= 0)]
    if len(df) < 30:
        raise ValueError(f"Only {len(df)} usable rows found. Please upload at least 30 rows (about a month of sales).")
    df["servings_sold"] = df["servings_sold"].round().astype(int)
    df["day"] = df["date"].dt.day_name()
    if "holiday" in df.columns:
        df["holiday"] = df["holiday"].astype(str).str.strip().str.lower().isin(["1", "1.0", "yes", "y", "true"]).astype(int)
    else:
        df["holiday"] = 0
    if "occasion" in df.columns:
        df["occasion"] = df["occasion"].fillna("None").astype(str).str.strip().replace("", "None")
    else:
        df["occasion"] = "None"
    df["date"] = df["date"].dt.date
    return df[["date", "day", "item", "servings_sold", "holiday", "occasion"]]


def sample_csv() -> str:
    days = pd.date_range("2026-06-01", periods=14)
    base = {"Veg Thali": 55, "Masala Chai": 80, "Samosa": 45}
    rows = [[d.date(), it, b + (10 if d.dayofweek >= 5 else 0)] for d in days for it, b in base.items()]
    return pd.DataFrame(rows, columns=["date", "item", "servings_sold"]).to_csv(index=False)


# ----------------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
:root{
  --deep:#2E5A0E; --deep2:#3F7A15; --leaf:#4C8A2A; --lime:#8BE04B;
  --sage:#E4EEDA; --mist:#EEF5E6; --pale:#D3E5C2; --ink:#1F3A0C; --muted:#6C8559;
}
html, body, .stApp, [class*="st-"], button, input, textarea{
  font-family:'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
/* keep Streamlit's own icon font (arrows, +/-, upload) */
[data-testid="stIconMaterial"], span[class*="material-symbols"]{
  font-family:"Material Symbols Rounded","Material Symbols Outlined" !important; font-feature-settings:"liga";
}
[data-testid="stRadioGroup"] label[data-selected="true"] > div > div:first-child{
  background:var(--deep) !important; border-color:var(--deep) !important;
}
.stApp{ background:var(--sage); color:var(--ink); }
header[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer{ visibility:hidden; }
.block-container{ max-width:720px; padding-top:1.4rem; padding-bottom:4rem; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; border-radius:30px; padding:26px 26px 30px; color:#fff;
  background:
    radial-gradient(120% 90% at 85% 8%, rgba(139,224,75,.38) 0%, rgba(139,224,75,0) 55%),
    radial-gradient(90% 80% at 10% 100%, rgba(18,52,6,.65) 0%, rgba(18,52,6,0) 60%),
    linear-gradient(160deg,#3F7A15 0%,#2E5A0E 55%,#244A09 100%);
  box-shadow:0 18px 40px rgba(46,90,14,.28);
}
.hero:before, .hero:after{ content:""; position:absolute; border-radius:50%; background:rgba(255,255,255,.07); }
.hero:before{ width:230px; height:230px; right:-70px; top:-60px; }
.hero:after{ width:150px; height:150px; right:70px; bottom:-70px; background:rgba(139,224,75,.12); }
.hero .row{ display:flex; justify-content:space-between; align-items:center; position:relative; z-index:1; }
.hero .brand{ font-weight:600; font-size:15px; letter-spacing:.2px; display:flex; align-items:center; gap:8px; }
.hero .dot{ width:10px; height:10px; border-radius:50%; background:var(--lime); box-shadow:0 0 0 4px rgba(139,224,75,.25); }
.pill{ display:inline-block; padding:7px 14px; border-radius:999px; font-size:12px; font-weight:500;
  background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.22); color:#fff; }
.hero h1{ position:relative; z-index:1; margin:44px 0 0; font-weight:300; font-size:19px; color:rgba(255,255,255,.82); padding:0; }
.hero .big{ position:relative; z-index:1; font-weight:500; font-size:40px; line-height:1.1; margin:2px 0 18px; letter-spacing:-.5px; }
.hero .search{ position:relative; z-index:1; display:flex; align-items:center; gap:12px; padding:14px 18px;
  border-radius:18px; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.2); font-size:14px; color:rgba(255,255,255,.9); }
.hero .search .spark{ margin-left:auto; width:34px; height:34px; border-radius:12px; background:rgba(255,255,255,.2);
  display:flex; align-items:center; justify-content:center; }

/* ---------- section titles ---------- */
.sec{ display:flex; justify-content:space-between; align-items:baseline; margin:26px 4px 10px; }
.sec b{ font-size:17px; font-weight:600; color:var(--ink); }
.sec span{ font-size:13px; color:var(--muted); }

/* ---------- white cards (keyed containers) ---------- */
.st-key-card-plan, .st-key-card-chart, .st-key-card-feedback{
  background:#fff; border-radius:26px; padding:20px 20px 14px; box-shadow:0 6px 22px rgba(46,90,14,.08);
}
.st-key-card-chart{ padding-bottom:6px; }

/* ---------- inputs ---------- */
label, .stMarkdown p, [data-testid="stWidgetLabel"] p{ color:var(--ink); font-weight:600; font-size:13.5px; }
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
.stDateInput > div > div, .stNumberInput > div > div{
  background:var(--mist) !important; border:1.5px solid transparent !important; border-radius:16px !important;
}
div[data-baseweb="select"]:focus-within > div, div[data-baseweb="input"]:focus-within,
div[data-baseweb="base-input"]:focus-within{ border-color:var(--leaf) !important; box-shadow:0 0 0 3px rgba(139,224,75,.35) !important; }
[data-testid="stSelectbox"] div[role="group"]{
  background:var(--mist) !important; border:1.5px solid transparent !important; border-radius:16px !important;
}
[data-testid="stSelectbox"] div[role="group"]:focus-within{
  border-color:var(--leaf) !important; box-shadow:0 0 0 3px rgba(139,224,75,.35) !important;
}
[data-testid="stButton"], [data-testid="stButton"] > div{ width:100% !important; }
input{ color:var(--ink) !important; }
[data-testid="stCheckbox"][data-selected="true"] label > div:not([data-testid]){
  background:var(--deep) !important; border-color:var(--deep) !important; border-radius:7px !important;
}

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button{
  width:100%; border:none; border-radius:999px; padding:.85rem 1.4rem; font-weight:600; font-size:15px;
  background:var(--deep); color:#fff; box-shadow:0 8px 18px rgba(46,90,14,.25); transition:all .15s ease;
}
.stButton > button:hover{ background:var(--deep2); color:#fff; transform:translateY(-1px); }
.stButton > button:active{ transform:translateY(0); }
.stButton > button:focus:not(:active){ color:#fff; border:none; box-shadow:0 0 0 3px rgba(139,224,75,.5); }
.stButton > button p{ color:#fff; font-weight:600; }

/* ---------- dish cards ---------- */
.dishes{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }
.dish{ position:relative; overflow:hidden; border-radius:24px; padding:18px 16px 16px; background:#fff;
  box-shadow:0 6px 22px rgba(46,90,14,.08); }
.dish:before{ content:""; position:absolute; right:-34px; top:-34px; width:110px; height:110px; border-radius:50%;
  background:radial-gradient(circle at 30% 30%, var(--pale), rgba(211,229,194,.2)); }
.dish .tag{ position:relative; font-size:11px; font-weight:600; color:var(--leaf); text-transform:uppercase; letter-spacing:.6px; }
.dish .name{ position:relative; font-size:16px; font-weight:600; margin:4px 0 14px; color:var(--ink); }
.dish .num{ position:relative; font-size:44px; line-height:1; font-weight:700; color:var(--deep); letter-spacing:-1px; }
.dish .num small{ font-size:13px; font-weight:500; color:var(--muted); margin-left:6px; letter-spacing:0; }

/* ---------- prep list ("your bag") ---------- */
.bag{ background:#fff; border-radius:26px; padding:8px 18px 14px; box-shadow:0 6px 22px rgba(46,90,14,.08); }
.bag .head{ display:flex; justify-content:space-between; padding:14px 0 4px; font-size:12px; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.5px; }
.bag .line{ display:flex; align-items:center; gap:14px; padding:14px 0; border-bottom:1px solid #EAF1E2; }
.bag .badge{ width:42px; height:42px; border-radius:14px; background:var(--pale); display:flex; align-items:center; justify-content:center; font-size:20px; }
.bag .mid{ flex:1; }
.bag .mid b{ display:block; font-size:15px; font-weight:600; }
.bag .track{ height:6px; border-radius:99px; background:#E7F0DE; margin-top:8px; overflow:hidden; }
.bag .track i{ display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,var(--leaf),var(--lime)); }
.bag .qty{ min-width:54px; text-align:center; font-weight:700; font-size:15px; color:var(--deep); background:var(--mist); border-radius:999px; padding:7px 12px; }
.bag .total{ display:flex; justify-content:space-between; padding-top:14px; font-weight:600; font-size:15px; }
.bag .total span:last-child{ color:var(--deep); font-weight:700; }

/* ---------- waste saved ---------- */
.saved{ position:relative; overflow:hidden; border-radius:26px; padding:22px 24px; color:#fff;
  background:linear-gradient(150deg,#3F7A15,#2E5A0E); box-shadow:0 14px 30px rgba(46,90,14,.28); }
.saved:after{ content:""; position:absolute; right:-40px; bottom:-50px; width:170px; height:170px; border-radius:50%; background:rgba(139,224,75,.18); }
.saved .l{ font-size:13px; color:rgba(255,255,255,.8); font-weight:500; }
.saved .v{ font-size:46px; font-weight:700; line-height:1.1; margin:6px 0 4px; letter-spacing:-1px; }
.saved .v small{ font-size:14px; font-weight:500; margin-left:6px; color:var(--lime); letter-spacing:0; }
.saved .n{ font-size:12.5px; color:rgba(255,255,255,.72); position:relative; z-index:1; }


/* ---------- expander, uploader, radio ---------- */
[data-testid="stExpander"]{ background:#fff; border:none !important; border-radius:26px !important; box-shadow:0 6px 22px rgba(46,90,14,.08); overflow:hidden; }
[data-testid="stExpander"] summary{ font-weight:600; padding:14px 20px; }
[data-testid="stExpanderDetails"]{ padding:0 20px 18px; }
[data-testid="stFileUploaderDropzone"]{ background:var(--mist) !important; border:1.5px dashed #B9D2A3 !important; border-radius:16px !important; }
[data-testid="stFileUploaderDropzone"] button{ background:var(--deep) !important; color:#fff !important; border-radius:999px !important; border:none !important; box-shadow:none !important; width:auto !important; padding:.4rem 1rem !important; }

/* ---------- misc ---------- */
.empty{ text-align:center; padding:26px 18px; border-radius:24px; background:rgba(255,255,255,.55); color:var(--muted);
  font-size:14px; border:1.5px dashed #B9D2A3; }
.stCaption, [data-testid="stCaptionContainer"]{ color:var(--muted); }
div[data-testid="stAlert"]{ border-radius:18px; }
.foot{ text-align:center; color:var(--muted); font-size:12px; margin-top:34px; }
"""
html(f"<style>{CSS}</style>")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
html("""
<div class="hero">
  <div class="row">
    <div class="brand"><span class="dot"></span>Smart Serve</div>
    <span class="pill">AI · ML forecast</span>
  </div>
  <h1>Cook fresh, waste less</h1>
  <div class="big">Prepare the<br>perfect amount</div>
  <div class="search"><span>Pick a date to see tomorrow's servings</span>
    <span class="spark">✦</span></div>
</div>
""")

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
html('<div class="sec"><b>Your sales data</b><span>Optional</span></div>')
with st.expander("Use my own sales CSV"):
    st.caption("Your file needs these columns: date, item, servings_sold. Optional: holiday (0/1) and occasion.")
    up = st.file_uploader("Upload CSV", type="csv", key="upload", label_visibility="collapsed")
    mode = st.radio("What should happen to the current data?", ["Replace it with my file", "Add my file to it"], horizontal=True)
    st.download_button("Download a sample CSV", sample_csv(), "sample_sales.csv", "text/csv")
    if up is not None and st.button("Use this data and retrain", key="apply"):
        try:
            new = clean_csv(pd.read_csv(up))
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
        else:
            path = sales_path()
            backup = os.path.join(os.path.dirname(os.path.abspath(path)), "sales_backup.csv")
            had_old = os.path.exists(path)
            if had_old:
                shutil.copyfile(path, backup)
            data = new
            if mode.startswith("Add") and had_old:
                old = pd.read_csv(path)
                old["date"] = pd.to_datetime(old["date"], errors="coerce").dt.date
                data = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=["date", "item"], keep="last")
            data.to_csv(path, index=False)
            with st.spinner("Training the model on your data..."):
                ok, msg = retrain()
            if ok:
                ITEMS = pm.ITEMS
                st.session_state.pop("result", None)
                st.success(f"Done. Learned from {len(data):,} rows and {len(ITEMS)} items ({', '.join(ITEMS[:6])}). {msg}")
            else:
                if had_old:
                    shutil.copyfile(backup, path)  # put the old data back
                use_csv_items()
                st.error("Could not retrain on that file, so your old data was kept. " + msg)

html('<div class="sec"><b>Plan your day</b><span>Step 1</span></div>')
with st.container(key="card-plan"):
    c1, c2 = st.columns(2, gap="medium")
    date = c1.date_input("Date")
    occasion = c2.selectbox("Occasion", ["None", "Festival", "Birthday Party"])
    c3, c4 = st.columns(2, gap="medium")
    cost = c3.number_input("Cost per plate (₹)", min_value=0, value=40, step=5)
    over_pct = c4.number_input("Earlier over-cooking (%)", min_value=0, max_value=200, value=25, step=5)
    holiday = st.checkbox("Holiday?")
    go = st.button("Predict servings", key="predict")

if go:
    res = pm.predict(date, holiday, occasion)
    st.session_state["result"] = {"res": res, "date": date, "holiday": holiday, "occasion": occasion,
                                  "cost": cost, "over_pct": over_pct}


def historical_average(day) -> dict:
    """Average servings sold per item on the same weekday, from sales.csv."""
    try:
        sales = pd.read_csv(sales_path(), parse_dates=["date"])
        same = sales[sales["date"].dt.dayofweek == pd.Timestamp(day).dayofweek]
        return same.groupby("item")["servings_sold"].mean().round().to_dict()
    except Exception:  # noqa: BLE001  (missing or empty file)
        return {}

# ----------------------------------------------------------------------------
# Results (kept in session so they stay on screen after pressing Save below)
# ----------------------------------------------------------------------------
out = st.session_state.get("result")
if out:
    res = out["res"]
    df = pd.DataFrame(res.items(), columns=["Item", "Servings"])
    total = int(df.Servings.sum())
    top = int(df.Servings.max()) or 1
    when = pd.Timestamp(out["date"]).strftime("%A, %d %b %Y")
    occ_txt = out["occasion"] if out["occasion"] != "None" else ("Holiday" if out["holiday"] else "Regular day")

    html(f'<div class="sec"><b>Forecast</b><span>{when} · {occ_txt}</span></div>')

    cards = "".join(
        f'<div class="dish"><div class="tag">Cook</div><div class="name">{r.Item}</div>'
        f'<div class="num">{int(r.Servings)}<small>servings</small></div></div>'
        for r in df.itertuples()
    )
    html(f'<div class="dishes">{cards}</div>')

    html('<div class="sec"><b>Prep list</b><span>Total ' + str(total) + " servings</span></div>")
    lines = "".join(
        f'<div class="line"><div class="badge">🍽️</div><div class="mid"><b>{r.Item}</b>'
        f'<div class="track"><i style="width:{int(r.Servings) / top * 100:.0f}%"></i></div></div>'
        f'<div class="qty">{int(r.Servings)}</div></div>'
        for r in df.itertuples()
    )
    html(
        f'<div class="bag"><div class="head"><span>Item</span><span>Recommended servings</span></div>'
        f'{lines}<div class="total"><span>Total to prepare</span><span>{total}</span></div></div>'
    )

    # historical (same weekday average from sales.csv) vs predicted
    hist = historical_average(out["date"])
    cmp_df = pd.DataFrame(
        {
            "Historical average": [hist.get(i, 0) for i in df.Item],
            "Predicted": df.Servings.tolist(),
        },
        index=df.Item.tolist(),
    )
    html('<div class="sec"><b>Historical vs predicted</b><span>Same weekday</span></div>')
    with st.container(key="card-chart"):
        st.bar_chart(cmp_df, color=["#B7D49A", "#2E5A0E"], stack=False, height=280)

    # waste saved = (old over-production - predicted) x cost per plate
    old = round(total * (1 + out["over_pct"] / 100))
    saved_plates = old - total
    saved_money = saved_plates * out["cost"]
    html("<div style='height:16px'></div>")
    html(
        f'<div class="saved"><div class="l">Waste saved</div>'
        f'<div class="v">₹{saved_money:,}<small>approx</small></div>'
        f'<div class="n">({old} cooked before − {total} predicted) = {saved_plates} plates × ₹{out["cost"]} per plate</div></div>'
    )
else:
    html('<div style="height:16px"></div>')
    html('<div class="empty">Choose a date and press <b>Predict servings</b> to see what to cook.</div>')

# ----------------------------------------------------------------------------
# Feedback form (adds a row to sales.csv, then run `python train.py` to learn)
# ----------------------------------------------------------------------------
html('<div class="sec"><b>How much actually sold?</b><span>Teach the model</span></div>')
with st.container(key="card-feedback"):
    f1, f2 = st.columns(2, gap="medium")
    item = f1.selectbox("Item", ITEMS)
    actual = f2.number_input("Servings sold", min_value=0, step=1)
    if st.button("Save", key="save"):
        path = sales_path()
        row = pd.DataFrame([[date, date.strftime("%A"), item, int(actual), int(holiday), occasion]])
        # make sure the file ends with a newline so the new row starts on its own line
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "rb+") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) not in (b"\n", b"\r"):
                    fh.write(b"\n")
        row.to_csv(path, mode="a", header=False, index=False)
        with st.spinner("Saved. Updating the model with your new data..."):
            ok, msg = retrain()
        if ok:
            st.success(f"Saved and model retrained. {msg} Press Predict again to see updated numbers.")
        else:
            st.success(f"Saved to {path}.")
            st.warning("The model could not be retrained automatically. Run `python train.py` yourself.\n\n" + msg)

html('<div class="foot">Smart Serve · dummy data for now, retrains on real restaurant data</div>')