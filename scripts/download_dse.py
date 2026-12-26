import datetime as dt
from pathlib import Path

import polars as pl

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
            pdf = pl.from_pandas(get_basic_historical_data(START, END, symbol))
        except Exception as exc:
            print(f"[{i}/{len(symbols)}] {symbol}: fetch failed: {exc}")
            continue

        if pdf.height == 0:
            print(f"[{i}/{len(symbols)}] {symbol}: no data")
            continue

        # Normalize columns
        if "date" not in pdf.columns:
            # bdshare may set date as index; reset not possible here, skip
            pass

        pdf = pdf.with_columns([
            pl.col("date").cast(pl.Utf8),
            pl.lit(symbol).alias("symbol"),
        ])
        pdf = pdf.with_columns(pl.col("date").str.to_date("%Y-%m-%d").alias("date"))

        for (year, month), sub in pdf.group_by([pl.col("date").dt.year().alias("yr"), pl.col("date").dt.month().alias("mo")]):
            out_dir = OUT_ROOT / str(int(year)) / f"{int(month):02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{symbol}.csv"
            sub.select([
                pl.col("date").dt.strftime("%Y-%m-%d").alias("date"),
                pl.col("open"),
                pl.col("high"),
                pl.col("low"),
                pl.col("close"),
                pl.col("volume"),
                pl.col("symbol"),
            ]).write_csv(out_file)

        print(f"[{i}/{len(symbols)}] {symbol}: {pdf.height} rows saved")


if __name__ == "__main__":
    main()
