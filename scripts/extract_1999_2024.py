import pandas as pd
from pathlib import Path

SRC = Path("DSE_Data.csv")
OUT_ROOT = Path("data/raw")


def main() -> None:
    df = pd.read_csv(SRC)

    # Clean symbol names
    df["Trading_Code"] = df["Trading_Code"].astype(str).str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Keep only 1999-2024
    df = df[(df["Date"].dt.year >= 1999) & (df["Date"].dt.year <= 2024)].copy()
    if df.empty:
        print("No rows in 1999-2024 range")
        return

    print(f"Rows after year filter: {len(df)}")

    # Dedup keeping first occurrence per (code, date)
    df = df.drop_duplicates(subset=["Trading_Code", "Date"], keep="first")
    print(f"Rows after dedup: {len(df)}")
    print(f"Symbols: {df['Trading_Code'].nunique()}")
    print(f"Year range: {df['Date'].dt.year.min()} - {df['Date'].dt.year.max()}")

    # Fill missing volume with 0
    df["Volume"] = df["Volume"].fillna(0)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for (year, month, symbol), group in df.groupby(
        [df["Date"].dt.year, df["Date"].dt.month, "Trading_Code"]
    ):
        out_dir = OUT_ROOT / str(int(year)) / f"{int(month):02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{symbol}.csv"

        out_df = pd.DataFrame({
            "date": group["Date"].dt.strftime("%Y-%m-%d"),
            "open": group["Open"],
            "high": group["High"],
            "low": group["Low"],
            "close": group["Close"],
            "volume": group["Volume"],
            "symbol": symbol,
        })
        out_df.to_csv(out_file, index=False)

    print(f"Saved partitioned CSVs to {OUT_ROOT}")


if __name__ == "__main__":
    main()
