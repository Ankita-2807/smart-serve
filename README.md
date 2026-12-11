# Smart Serve: Food Demand Prediction
https://smart-serve-eqmk2duqsdb3eb7ubiuyzx.streamlit.app/

**Cook what will sell.** Smart Serve predicts how many servings of each dish a restaurant, canteen or cafe should prepare on a given day, so less food is wasted and fewer customers leave unhappy.

## The idea

The idea for Smart Serve came from **Nidhi Sharma**: use machine learning to replace guesswork in food preparation, taking into account the day of the week, holidays and special occasions, and show the owner how much waste (and money) the forecast saves.

Nidhi also designed the app and wrote the user interface. **Ankita** built the dataset and the machine learning model that powers the forecasts.

## Team

| Name | GitHub | Contribution |
| --- | --- | --- |
| Nidhi Sharma | [sharmanidhiii](https://github.com/sharmanidhiii) | Project idea and concept, app design, Streamlit UI (`app.py`), CSV upload and feedback flow |
| Ankita | [Ankita-2807](https://github.com/Ankita-2807) | Dataset, data pre-processing, ML model training and prediction (`make_data.py`, `train.py`, `predict.py`) |

## What it does

- Pick a **date**, mark it as a **holiday** and choose the **occasion** (None, Festival, Birthday Party).
- Press **Predict servings** to get the recommended servings for every menu item.
- See a **historical vs predicted** chart for the same weekday.
- See a **waste saved** card: (old over-production − predicted servings) × cost per plate.
- Enter **how much actually sold**; the model retrains on the new data automatically.
- **Upload your own sales CSV** (`date`, `item`, `servings_sold`, optional `holiday` and `occasion`) and get forecasts for your own menu.

## How it works

1. `make_data.py` creates a dummy sales dataset (weekend and festival effects included).
2. `train.py` pre-processes the data (day of week, month, weekend flag, holiday, occasion, item) and trains a Random Forest regressor.
3. `predict.py` loads the trained model and returns servings for each item.
4. `app.py` is the Streamlit app that ties everything together.

## Run it

```
pip install pandas scikit-learn streamlit joblib
python train.py
streamlit run app.py
```

Run `python train.py` once on your own computer before starting the app. A saved `model.pkl` only loads with the scikit-learn version it was created with.

## Project structure

```
smart-serve/
  data/sales.csv     sales history used for training
  make_data.py       creates the dummy dataset
  train.py           trains the model and saves model.pkl
  predict.py         prediction function used by the app
  app.py             Streamlit user interface
```

## Note on the data

The included dataset is dummy data made for this project. The model retrains on real restaurant data when it is available, either by uploading a CSV in the app or by saving daily feedback.

## Built with

Python, pandas, scikit-learn, Streamlit. Parts of the code were written with help from Claude (an AI assistant by Anthropic).
