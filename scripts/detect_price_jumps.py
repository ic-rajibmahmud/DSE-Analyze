import pandas as pd
from pathlib import Path

SRC = Path("DSE_Data.csv")
OUT = Path("data/price_jumps_10x.xlsx")

df = pd.read_csv(SRC)
df["Trading_Code"] = df["Trading_Code"].astype(str).str.strip()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.sort_values(["Trading_Code", "Date"]).reset_index(drop=True)

df["prev_close"] = df.groupby("Trading_Code")["Close"].shift(1)
df["ratio"] = df["Close"] / df["prev_close"]

jumps = df[(df["ratio"] >= 10) | (df["ratio"] <= 0.1)].copy()
jumps["change_pct"] = (jumps["ratio"] - 1) * 100
jumps = jumps[["Trading_Code", "Date", "prev_close", "Close", "ratio", "change_pct", "Volume"]]
jumps = jumps.sort_values(["Trading_Code", "Date"]).reset_index(drop=True)

print(f"Found {len(jumps)} price-jump rows across {jumps['Trading_Code'].nunique()} symbols")
print(jumps.head(10).to_string(index=False))

OUT.parent.mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
    jumps.to_excel(writer, sheet_name="price_jumps", index=False)
    # Summary by symbol
    summary = (jumps.groupby("Trading_Code")
               .agg(events=("Date", "count"), first_date=("Date", "min"), last_date=("Date", "max"))
               .sort_values("events", ascending=False))
    summary.to_excel(writer, sheet_name="summary_by_symbol")

print(f"Saved to {OUT}")
