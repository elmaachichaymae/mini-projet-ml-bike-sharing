import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "cnt"
CAT = ["season", "mnth", "hr", "weekday", "weathersit"]
NUM = ["temp", "hum", "windspeed"]
BIN = ["yr", "holiday", "workingday"]

def load_split(path="hour.csv", test_size=0.2):
    df = pd.read_csv(path).sort_values(["dteday", "hr"]).reset_index(drop=True)
    cut = int(len(df) * (1 - test_size))
    X, y = df[CAT + NUM + BIN], df[TARGET]
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

def build_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), NUM),
        ("bin", "passthrough", BIN),
    ])
