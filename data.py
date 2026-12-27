"""Load, clean, and split the UCI credit card data."""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLEANED_PATH, DATA_PATH, FEATURES, RANDOM_STATE, RAW_TARGET, TARGET, TEST_SIZE


def clean(df):
    df = df.rename(columns={RAW_TARGET: TARGET})
    df = df.drop(columns=["ID"])
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_data(path=DATA_PATH):
    return clean(pd.read_csv(path))


def split_data(df):
    x = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def summary(df):
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "defaults": int(df[TARGET].sum()),
        "default_rate": round(float(df[TARGET].mean()), 4),
        "nulls": int(df.isna().sum().sum()),
    }


def default_rate_by(df, column):
    rates = df.groupby(column)[TARGET].mean().round(4)
    counts = df.groupby(column)[TARGET].size()
    return pd.DataFrame({"clients": counts, "default_rate": rates})


def save_cleaned(df, path=CLEANED_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    data = load_data()
    print(summary(data))
    print(default_rate_by(data, "PAY_0"))
    print(default_rate_by(data, "EDUCATION"))
    save_cleaned(data)
