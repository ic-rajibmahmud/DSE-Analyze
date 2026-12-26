import polars as pl
from pathlib import Path

SRC = Path("DSE_Data.csv")
OUT_ROOT = Path("data/raw")


def main() -> None:
    df = pl.read_csv(SRC)

    # Clean symbol names
    df = df.with_columns(pl.col("Trading_Code").str.strip_chars().alias("Trading_Code"))

    # Parse date
    df = df.with_columns(pl.col("Date").str.to_date("%Y-%m-%d").alias("Date"))

    # Keep 1999-2024
    df = df.filter((pl.col("Date").dt.year() >= 1999) & (pl.col("Date").dt.year() <= 2024))
    if df.height == 0:
        print("No rows in 1999-2024 range")
        return

    print(f"Rows after year filter: {df.height}")

    # Dedup keeping first per (code, date)
    df = df.unique(subset=["Trading_Code", "Date"], keep="first")
    print(f"Rows after dedup: {df.height}")
    print(f"Symbols: {df['Trading_Code'].n_unique()}")
    print(f"Year range: {df['Date'].dt.year().min()} - {df['Date'].dt.year().max()}")

    # Fill missing volume with 0
    df = df.with_columns(pl.col("Volume").fill_null(0.0))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    dfg = df.with_columns([
        pl.col("Date").dt.year().alias("yr"),
        pl.col("Date").dt.month().alias("mo"),
    ])

    for (symbol, year, month), sub in dfg.group_by(["Trading_Code", "yr", "mo"]):
        out_dir = OUT_ROOT / str(year) / f"{month:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{symbol}.csv"

        out_df = sub.select([
            pl.col("Date").dt.strftime("%Y-%m-%d").alias("date"),
            pl.col("Open").alias("open"),
            pl.col("High").alias("high"),
            pl.col("Low").alias("low"),
            pl.col("Close").alias("close"),
            pl.col("Volume").alias("volume"),
            pl.lit(symbol).alias("symbol"),
        ])
        out_df.write_csv(out_file)

    print(f"Saved partitioned CSVs to {OUT_ROOT}")


if __name__ == "__main__":
    main()
