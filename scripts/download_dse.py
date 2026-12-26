import datetime as dt
from pathlib import Path

import pandas as pd

from bdshare import get_basic_historical_data, get_current_trading_code

START = "2025-01-01"
END = "2026-12-25"
OUT_ROOT = Path("data/raw")


def main() -> None:
    codes_df = get_current_trading_code()
    symbols = codes_df["symbol"].tolist()
    print(f"Found {len(symbols)} symbols")

    for i, symbol in enumerate(symbols, 1):
        try:
            df = get_basic_historical_data(START, END, symbol)
        except Exception as exc:
            print(f"[{i}/{len(symbols)}] {symbol}: fetch failed: {exc}")
            continue

        if df is None or df.empty:
            print(f"[{i}/{len(symbols)}] {symbol}: no data")
            continue

        # Ensure a date column exists for partitioning
        if "date" not in df.columns:
            df = df.reset_index().rename(columns={"index": "date"})

        df["symbol"] = symbol
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        for (year, month), group in df.groupby([df["date"].dt.year, df["date"].dt.month]):
            out_dir = OUT_ROOT / str(int(year)) / f"{int(month):02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{symbol}.csv"
            group.to_csv(out_file, index=False)

        print(f"[{i}/{len(symbols)}] {symbol}: {len(df)} rows saved")


if __name__ == "__main__":
    main()
