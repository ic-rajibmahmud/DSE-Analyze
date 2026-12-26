import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("# DSE Stock Forecasting Model\n\n"
   "Load data from Parquet, explore trends, engineer features, train baselines and a neural model, and generate buy/sell signals.")

code("""import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 5)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
if DEVICE.type == 'cuda':
    print(torch.cuda.get_device_name(0))
""")

md("## 1. Load Data from Parquet")
code("""PARQUET_PATH = '../data/parquet/dse_ohlcv.parquet'
df = pl.read_parquet(PARQUET_PATH)
print(df.shape)
print(df.head())
print('Symbols:', df['symbol'].n_unique())
print('Date range:', df['date'].min(), 'to', df['date'].max())
""")

md("## 2. Exploratory Data Analysis")
code("""sample_syms = ['GP', 'SQURPHARMA', 'BRACBANK']
fig, axes = plt.subplots(len(sample_syms), 1, figsize=(14, 4*len(sample_syms)), sharex=True)
for ax, sym in zip(axes, sample_syms):
    sub = df.filter(pl.col('symbol') == sym).sort('date')
    pdf = sub.to_pandas()
    ax.plot(pd.to_datetime(pdf['date']), pdf['close'], label='Close')
    ax.set_title(sym)
    ax.set_ylabel('Close')
    ax.legend()
plt.tight_layout()
plt.show()
""")

code("""pdf = df.to_pandas()
pdf['date'] = pd.to_datetime(pdf['date'])
# Remove anomalous rows (90% single-day drops/recoveries)
pdf = pdf.sort_values(['symbol','date'])
pdf['prev_close'] = pdf.groupby('symbol')['close'].shift(1)
mask = pdf['prev_close'].isna() | ((pdf['close'] / pdf['prev_close']).between(0.2, 5.0))
pdf = pdf[mask].copy()
# Use recent data for tractable training
pdf = pdf[pdf['date'] >= pd.Timestamp('2015-01-01')].copy()
pdf = pdf.sort_values(['symbol','date'])
pdf['ret1'] = pdf.groupby('symbol')['close'].pct_change()
plt.figure(figsize=(10,4))
sns.histplot(pdf['ret1'].dropna(), bins=100, kde=True)
plt.title('1-day Return Distribution (all symbols)')
plt.show()
print('Mean 1d return:', pdf['ret1'].mean(), 'Std:', pdf['ret1'].std())
""")

md("## 3. Feature Engineering")
code("""def add_features(pdf):
    pdf = pdf.sort_values(['symbol','date']).copy()
    g = pdf.groupby('symbol', group_keys=False)
    pdf['ret1'] = g['close'].pct_change()
    pdf['ret5'] = g['close'].pct_change(5)
    pdf['ret20'] = g['close'].pct_change(20)
    pdf['vol20'] = g['ret1'].transform(lambda s: s.rolling(20).std())

    def rsi(s, n=14):
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(n).mean()
        loss = (-delta.clip(upper=0)).rolling(n).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    pdf['rsi14'] = g['close'].transform(lambda s: rsi(s, 14))
    ema12 = g['close'].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = g['close'].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    pdf['macd'] = ema12 - ema26
    pdf['macd_signal'] = pdf.groupby('symbol')['macd'].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    ma20 = g['close'].transform(lambda s: s.rolling(20).mean())
    std20 = g['close'].transform(lambda s: s.rolling(20).std())
    pdf['bb_upper'] = ma20 + 2 * std20
    pdf['bb_lower'] = ma20 - 2 * std20
    pdf['bb_pos'] = (pdf['close'] - pdf['bb_lower']) / (pdf['bb_upper'] - pdf['bb_lower'] + 1e-9)
    pdf['vol_z'] = g['volume'].transform(lambda s: (s - s.rolling(20).mean()) / (s.rolling(20).std() + 1e-9))
    tr = np.maximum(
        pdf['high'] - pdf['low'],
        np.maximum(abs(pdf['high'] - g['close'].shift(1)), abs(pdf['low'] - g['close'].shift(1))),
    )
    pdf['atr14'] = tr.groupby(pdf['symbol']).transform(lambda s: s.rolling(14).mean())
    return pdf

pdf = add_features(pdf)
print('Features added.')
""")

md("## 4. Target Creation (7-day forward return)")
code("""HORIZON = 7
pdf['fwd_ret'] = pdf.groupby('symbol')['close'].shift(-HORIZON) / pdf['close'] - 1

def label_by_date(g):
    q80 = g['fwd_ret'].quantile(0.8)
    q20 = g['fwd_ret'].quantile(0.2)
    labels = np.where(g['fwd_ret'] >= q80, 2, np.where(g['fwd_ret'] <= q20, 0, 1))
    return pd.Series(labels, index=g.index)

pdf['label'] = pdf.groupby('date', group_keys=False).apply(label_by_date)
pdf = pdf.dropna(subset=['fwd_ret', 'label']).reset_index(drop=True)
print('Label distribution:')
print(pdf['label'].value_counts())
""")

md("## 5. Train/Test Split (time-based)")
code("""split_date = pd.Timestamp('2024-01-01')
train = pdf[pdf['date'] < split_date].copy()
test = pdf[pdf['date'] >= split_date].copy()
print('Train rows:', len(train), 'Test rows:', len(test))
""")

md("## 6. Baseline Models")
code("""FEATURES = ['ret1', 'ret5', 'ret20', 'vol20', 'rsi14', 'macd', 'macd_signal', 'bb_pos', 'vol_z', 'atr14']
X_train = train[FEATURES].fillna(0).values
y_train = train['label'].values.astype(int)
X_test = test[FEATURES].fillna(0).values
y_test = test['label'].values.astype(int)

lr = LogisticRegression(max_iter=500)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print('Logistic Regression Accuracy:', accuracy_score(y_test, lr_pred))
print('F1:', f1_score(y_test, lr_pred, average='macro'))

rf = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print('Random Forest Accuracy:', accuracy_score(y_test, rf_pred))
print('F1:', f1_score(y_test, rf_pred, average='macro'))

xgb_clf = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, eval_metric='mlogloss', tree_method='hist')
xgb_clf.fit(X_train, y_train)
xgb_pred = xgb_clf.predict(X_test)
print('XGBoost Accuracy:', accuracy_score(y_test, xgb_pred))
print('F1:', f1_score(y_test, xgb_pred, average='macro'))
print(classification_report(y_test, xgb_pred, target_names=['Sell', 'Hold', 'Buy']))

# Regression model for 7-day forward return
xgb_reg = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, tree_method='hist')
xgb_reg.fit(X_train, train['fwd_ret'].values)
pred_ret = xgb_reg.predict(X_test)
print('Return MAE:', np.mean(np.abs(pred_ret - test['fwd_ret'].values)))
""")

md("## 7. Neural Sequence Model (LSTM) with Live Training Chart")
code("""SEQ_LEN = 20

def build_sequences(pdf, features, seq_len, max_symbols=50):
    X, y = [], []
    top_syms = pdf['symbol'].value_counts().head(max_symbols).index.tolist()
    pdf = pdf[pdf['symbol'].isin(top_syms)]
    for sym, g in pdf.groupby('symbol'):
        g = g.sort_values('date').reset_index(drop=True)
        vals = g[features].fillna(0).values
        labels = g['label'].values
        for i in range(seq_len, len(g)):
            X.append(vals[i - seq_len:i])
            y.append(labels[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

Xtr, ytr = build_sequences(train, FEATURES, SEQ_LEN)
Xte, yte = build_sequences(test, FEATURES, SEQ_LEN)
print('Train seq shape:', Xtr.shape, 'Test:', Xte.shape)

mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(axis=0)
std = Xtr.reshape(-1, Xtr.shape[-1]).std(axis=0) + 1e-8
Xtr = (Xtr - mean) / std
Xte = (Xte - mean) / std

train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
test_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte))
train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1024)

class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=128, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMClassifier(len(FEATURES)).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
crit = nn.CrossEntropyLoss()
""")

code("""from IPython.display import clear_output, display
from tqdm.auto import tqdm

EPOCHS = 5
train_losses, val_accs = [], []
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}', leave=False)
    for xb, yb in pbar:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        logits = model(xb)
        loss = crit(logits, yb)
        loss.backward()
        opt.step()
        epoch_loss += loss.item() * xb.size(0)
        pbar.set_postfix(loss=f'{loss.item():.4f}')
    epoch_loss /= len(train_ds)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            preds.extend(logits.argmax(1).cpu().numpy())
            trues.extend(yb.numpy())
    acc = accuracy_score(trues, preds)
    train_losses.append(epoch_loss)
    val_accs.append(acc)

    clear_output(wait=True)
    ax1.clear()
    ax2.clear()
    ax1.plot(train_losses, marker='o')
    ax1.set_title('Train Loss')
    ax1.set_xlabel('Epoch')
    ax2.plot(val_accs, marker='o', color='green')
    ax2.set_title('Val Accuracy')
    ax2.set_xlabel('Epoch')
    plt.tight_layout()
    display(fig)
    print(f'Epoch {epoch + 1}/{EPOCHS} - Loss: {epoch_loss:.4f} - Val Acc: {acc:.4f}')

plt.close(fig)
""")

md("## 8. Evaluation & Signals")
code("""model.eval()
preds, trues = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        preds.extend(logits.argmax(1).cpu().numpy())
        trues.extend(yb.numpy())
print('Neural Model Accuracy:', accuracy_score(trues, preds))
print('F1:', f1_score(trues, preds, average='macro'))
print(confusion_matrix(trues, preds))

imp = pd.Series(xgb_clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
plt.figure(figsize=(8, 4))
imp.plot(kind='bar')
plt.title('XGBoost Feature Importance')
plt.tight_layout()
plt.show()
""")

code("""latest_date = pdf['date'].max()
latest = pdf[pdf['date'] == latest_date].copy()
Xl = latest[FEATURES].fillna(0).values
latest['pred'] = xgb_clf.predict(Xl)
latest['pred_proba_buy'] = xgb_clf.predict_proba(Xl)[:, 2]
latest['pred_ret'] = xgb_reg.predict(Xl)
latest['target_sell_price'] = latest['close'] * (1 + latest['pred_ret'])
latest['stop_loss'] = latest['close'] * (1 - 2 * latest['vol20'].fillna(0.05))
signals = latest[latest['pred'] == 2].sort_values('pred_proba_buy', ascending=False).head(20)
print('Top Buy Candidates on', latest_date)
display(signals[['symbol', 'close', 'target_sell_price', 'stop_loss', 'pred_proba_buy', 'pred_ret']])

# Annual report candidates: top symbols by liquidity and data coverage
report_candidates = (pdf[~pdf['symbol'].isin(['DS30','DSEX','DSES'])]
                     .groupby('symbol').agg(avg_volume=('volume','mean'), n_days=('date','nunique'))
                     .sort_values('avg_volume', ascending=False).head(30))
print('')
print('Top 30 symbols for annual report collection (by avg volume):')
display(report_candidates)
report_candidates.to_csv('../data/annual_report_candidates.csv')
""")

md("## DECISIONS / OPEN_ASSUMPTIONS\n"
   "- Data source: Parquet (faster columnar reads via Polars).\n"
   "- Target: 7-day forward return; labels by cross-sectional quintiles (buy top 20%, sell bottom 20%).\n"
   "- Annual report features not yet available; model is price-only baseline. Report features to be added later.\n"
   "- GTX 1070 Ti (8GB): batch size 512, hidden 128; fits in VRAM.\n"
   "- Multi-horizon 6-month predictions not yet implemented; single 7-day horizon for now.\n")

nb["cells"] = cells
out_path = Path("notebooks/dse_model.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    nbf.write(nb, f)
print("Notebook written to", out_path)
