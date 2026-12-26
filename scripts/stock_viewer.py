import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import pandas as pd
from datetime import datetime

PARQUET = Path(__file__).parent.parent / "data" / "parquet" / "dse_ohlcv.parquet"


def load_data():
    try:
        df = pd.read_parquet(PARQUET)
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as e:
        messagebox.showerror("Error", f"Could not load parquet: {e}")
        return None


def show_data():
    symbol = combo_symbol.get()
    start_s = entry_start.get()
    end_s = entry_end.get()

    df = load_data()
    if df is None:
        return

    # Filter by symbol
    df = df[df["symbol"] == symbol]
    if df.empty:
        messagebox.showinfo("Info", f"No data for {symbol}")
        return

    # Parse dates
    try:
        start_d = datetime.strptime(start_s, "%Y-%m-%d") if start_s else df["date"].min()
    except ValueError:
        messagebox.showerror("Error", "Start date format wrong. Use YYYY-MM-DD")
        return
    try:
        end_d = datetime.strptime(end_s, "%Y-%m-%d") if end_s else df["date"].max()
    except ValueError:
        messagebox.showerror("Error", "End date format wrong. Use YYYY-MM-DD")
        return

    # Filter range
    mask = (df["date"] >= start_d) & (df["date"] <= end_d)
    sub = df.loc[mask].sort_values("date")

    if sub.empty:
        messagebox.showinfo("Info", "No data in this date range.")
        return

    # Show in treeview
    for row in tree.get_children():
        tree.delete(row)

    for _, r in sub.iterrows():
        tree.insert("", "end", values=(
            r["date"].strftime("%Y-%m-%d"),
            f"{r['open']:.2f}",
            f"{r['high']:.2f}",
            f"{r['low']:.2f}",
            f"{r['close']:.2f}",
            f"{r['volume']:,.0f}"
        ))


root = tk.Tk()
root.title("DSE Ticker Viewer")
root.geometry("900x600")

# Symbol selector
lbl_symbol = tk.Label(root, text="Select Ticker:")
lbl_symbol.pack(anchor="w", padx=10, pady=5)

df = load_data()
symbols = sorted(df["symbol"].unique()) if df is not None else []

combo_symbol = ttk.Combobox(root, values=symbols, state="readonly", width=30)
if symbols:
    combo_symbol.current(0)
combo_symbol.pack(anchor="w", padx=10, pady=5)

# Date range
frame_dates = tk.LabelFrame(root, text="Date Range (YYYY-MM-DD)")
frame_dates.pack(fill="x", padx=10, pady=5)

lbl_start = tk.Label(frame_dates, text="Start:")
lbl_start.pack(side="left", padx=5)
entry_start = tk.Entry(frame_dates, width=12)
entry_start.pack(side="left", padx=2)
entry_start.insert(0, "1999-01-01")

lbl_end = tk.Label(frame_dates, text="End:")
lbl_end.pack(side="left", padx=5)
entry_end = tk.Entry(frame_dates, width=12)
entry_end.pack(side="left", padx=2)
entry_end.insert(0, "2026-12-24")

# View button
btn_view = tk.Button(root, text="Show Data", command=show_data, bg="green", fg="white")
btn_view.pack(anchor="w", padx=10, pady=5)

# Treeview
columns = ("date", "open", "high", "low", "close", "volume")
tree = ttk.Treeview(root, columns=columns, show="headings", height=15)

for col in columns:
    tree.heading(col, text=col.capitalize())
    tree.column(col, width=100, anchor="center")

scroll = tk.Scrollbar(root, orient="vertical", command=tree.yview)
tree.configure(yscrollcommand=scroll.set)

tree.pack(fill="both", expand=True, padx=10, pady=5)
scroll.pack(side="right", fill="y")

# Initial load
show_data()

root.mainloop()
