import argparse
from pathlib import Path

import duckdb
import polars as pl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DSE CSV data to Parquet and/or DuckDB")
    parser.add_argument("--source", default="data/raw", help="Source directory with partitioned CSVs")
    parser.add_argument("--format", choices=["parquet", "duckdb", "both"], default="parquet",
                        help="Output format")
    parser.add_argument("--output", default=None,
                        help="Output path (parquet file or duckdb file). Default depends on format.")
    parser.add_argument("--table", default="ohlcv", help="DuckDB table name")
    parser.add_argument("--compression", default="zstd", help="Parquet compression codec")
    return parser.parse_args()


def csv_glob(source: str) -> str:
    return str(Path(source).resolve() / "**" / "*.csv").replace("\\", "/")


def to_parquet(source: str, output: Path, compression: str) -> None:
    glob = csv_glob(source)
    lf = pl.scan_csv(glob, ignore_errors=True)
    lf = lf.with_columns(pl.col("date").str.to_date("%Y-%m-%d").alias("date"))
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing Parquet to {output} ...")
    lf.sink_parquet(str(output), compression=compression)
    print("Parquet write complete.")


def to_duckdb(source: str, output: Path, table: str) -> None:
    glob = csv_glob(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(output))
    print(f"Loading CSVs into DuckDB table '{table}' at {output} ...")
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(f"""
        CREATE TABLE {table} AS
        SELECT
            CAST(date AS DATE) AS date,
            open, high, low, close, volume, symbol
        FROM read_csv_auto('{glob}')
    """)
    count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"Loaded {count} rows into {table}.")
    con.close()


def main() -> None:
    args = parse_args()
    source = args.source

    if args.format in ("parquet", "both"):
        out = Path(args.output) if (args.output and args.format == "parquet") else Path("data/parquet/dse_ohlcv.parquet")
        if args.format == "both" and args.output:
            out = Path(args.output).with_suffix(".parquet")
        to_parquet(source, out, args.compression)

    if args.format in ("duckdb", "both"):
        out = Path(args.output) if (args.output and args.format == "duckdb") else Path("data/dse.duckdb")
        if args.format == "both" and args.output:
            out = Path(args.output).with_suffix(".duckdb")
        to_duckdb(source, out, args.table)


if __name__ == "__main__":
    main()
