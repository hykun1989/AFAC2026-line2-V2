"""Check user.csv data types and value examples."""
import pandas as pd
user = pd.read_csv("data/A推荐/user.csv")
for c in user.columns:
    vals = user[c].unique()[:5]
    print(f"{c}: dtype={user[c].dtype}, unique={user[c].nunique()}, examples={vals}")
