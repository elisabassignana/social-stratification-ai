import os
import pandas as pd
from decouple import config

def fix_column_names(df):

    # income
    income_map = {"Less": "Low", "Betw": "Middle", "More": "High"}
    df['income'] = df['income'].str[:4].map(income_map)

    # account
    df = df.rename(columns={'A-AC': 'account'})

    # use cases
    usecases = config("usecases").split(";")
    old_cols = [f"A-UC_{i}" for i in range(1, len(usecases) + 1)]
    new_cols = [f"UC:{name}" for name in usecases]
    rename_map = dict(zip(old_cols, new_cols))
    df = df.rename(columns=rename_map)

    return df


def load_data(country: str) -> pd.DataFrame:

    if country.lower() == "all":
        countries = config('country').split(';')
        frames = []
        for c in countries:
            path = os.path.join("data", f"{c}.csv")
            df = pd.read_csv(path)
            df["country"] = c
            df = fix_column_names(df)
            frames.append(df)
            print(f"  Loaded {len(df):,} rows from {path}")
        return pd.concat(frames, ignore_index=True)
    else:
        path = os.path.join("data", f"{country.lower()}.csv")
        df = pd.read_csv(path)
        df["country"] = country
        df = fix_column_names(df)
        print(f"  Loaded {len(df):,} rows from {path}")
        return df
