"""forecast.py 與 backtest.py 共用的工具：讀資料、載入 Kronos、取樣、畫 K 線。"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from taiex_data import load_taiex

HERE = Path(__file__).resolve().parent
KRONOS_DIR = Path(os.environ.get("KRONOS_DIR", HERE.parent / "third_party" / "Kronos"))
OUTPUT_DIR = HERE / "outputs"
FEATURES = ["open", "high", "low", "close", "volume", "amount"]

UP_COLOR, DOWN_COLOR = "#d62728", "#2ca02c"  # 台股慣例：紅漲綠跌


class ModelSpec(NamedTuple):
    repo: str
    revision: str
    tokenizer: str
    tokenizer_revision: str
    max_context: int


# Hugging Face 上的模型與 tokenizer，固定 revision 讓結果可重現。
# 三個模型的權重都在 2025-06-30～07-01 上傳，之後只更新過說明文件。
MODELS = {
    "mini": ModelSpec("NeoQuasar/Kronos-mini", "f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
                      "NeoQuasar/Kronos-Tokenizer-2k", "26966d0035065a0cae0ebad7af8ece35bc1fb51c", 2048),
    "small": ModelSpec("NeoQuasar/Kronos-small", "901c26c1332695a2a8f243eb2f37243a37bea320",
                       "NeoQuasar/Kronos-Tokenizer-base", "0e0117387f39004a9016484a186a908917e22426", 512),
    "base": ModelSpec("NeoQuasar/Kronos-base", "2b554741eca47781b64468546e77fef3e85130e6",
                      "NeoQuasar/Kronos-Tokenizer-base", "0e0117387f39004a9016484a186a908917e22426", 512),
}


def add_common_args(ap) -> None:
    ap.add_argument("--model", choices=MODELS, default="small", help="Kronos 模型大小（預設 small）")
    ap.add_argument("--lookback", type=int, default=30,
                    help="每次預測輸入的歷史 K 線根數（預設 30；small/base 最多 512）。"
                         "趨勢強時太長的窗口會讓預測大幅回歸窗口平均，見 README")
    ap.add_argument("--samples", type=int, help="每次預測的取樣路徑數")
    ap.add_argument("--batch-size", type=int, default=16, help="一次送進模型的路徑數，記憶體不足時調小")
    ap.add_argument("--T", type=float, default=1.0, help="取樣溫度，越小越保守")
    ap.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling 的 top-p")
    ap.add_argument("--seed", type=int, default=42, help="亂數種子，固定後結果可重現")
    ap.add_argument("--device", default=None, help="cpu / cuda:0 / mps，預設自動偵測")
    ap.add_argument("--data-start", default="2023-01", help="從證交所下載資料的起始月份")
    ap.add_argument("--csv", type=Path, help="改用自己的 CSV（欄位 date, open, high, low, close[, volume, amount]）")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="輸出資料夾")


def load_input(args) -> pd.DataFrame:
    """讀取日 K：預設為證交所加權指數，或使用者提供的 CSV。"""
    if args.csv is None:
        return load_taiex(args.data_start)
    df = pd.read_csv(args.csv)
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next((c for c in ("date", "timestamps", "timestamp", "datetime") if c in df.columns), None)
    if date_col is None or not {"open", "high", "low", "close"} <= set(df.columns):
        sys.exit(f"{args.csv} 需要 date、open、high、low、close 欄位（volume、amount 可省略）")
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    if "amount" not in df.columns:  # 和 Kronos 的做法相同：成交量 × 平均價
        df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    df = df[["date", *FEATURES]].dropna().sort_values("date").reset_index(drop=True)
    return df


def load_predictor(name: str = "small", device: str | None = None):
    """從 Hugging Face 下載（第一次）並載入 Kronos 模型與 tokenizer。"""
    if not (KRONOS_DIR / "model" / "kronos.py").exists():
        sys.exit(
            f"找不到 Kronos 原始碼：{KRONOS_DIR}\n"
            "請在 repo 根目錄執行：git submodule update --init\n"
            "或把環境變數 KRONOS_DIR 設成 Kronos 原始碼的資料夾。"
        )
    sys.path.insert(0, str(KRONOS_DIR))
    from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402  (Kronos 原始碼)

    spec = MODELS[name]
    tokenizer = KronosTokenizer.from_pretrained(spec.tokenizer, revision=spec.tokenizer_revision).eval()
    model = Kronos.from_pretrained(spec.repo, revision=spec.revision).eval()
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=spec.max_context)
    print(f"已載入 {spec.repo}（裝置：{predictor.device}）")
    return predictor, spec


def set_seed(seed: int) -> None:
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_paths(predictor, windows, pred_len: int, samples: int, batch_size: int = 16,
                 T: float = 1.0, top_p: float = 0.9, desc: str = "Kronos 取樣") -> np.ndarray:
    """對每個視窗各取 `samples` 條獨立的未來路徑。

    windows：[(x_df, x_timestamp, y_timestamp), ...]，x_df 含 FEATURES 欄位且長度一致，
             兩個 timestamp 都是 pd.Series（Kronos 用 .dt 取時間特徵）。
    回傳 shape 為 (視窗數, samples, pred_len, 6) 的陣列，最後一維順序同 FEATURES。

    Kronos 內建的 sample_count 會直接把多條路徑平均，看不到預測分佈；
    這裡改成把同一個視窗重複 samples 次、每次 sample_count=1，保留每一條路徑。
    """
    from tqdm import tqdm

    jobs = [(w, s) for w in range(len(windows)) for s in range(samples)]
    out = np.empty((len(windows), samples, pred_len, len(FEATURES)))
    for start in tqdm(range(0, len(jobs), batch_size), desc=desc, unit="batch"):
        chunk = jobs[start:start + batch_size]
        preds = predictor.predict_batch(
            [windows[w][0] for w, _ in chunk],
            [windows[w][1] for w, _ in chunk],
            [windows[w][2] for w, _ in chunk],
            pred_len=pred_len, T=T, top_p=top_p, sample_count=1, verbose=False,
        )
        for (w, s), pred in zip(chunk, preds):
            out[w, s] = pred[FEATURES].to_numpy()

    # 模型不保證每根 K 線都滿足 low <= open, close <= high，這裡逐條修正，成交量也不能為負
    o, c = out[..., 0], out[..., 3]
    out[..., 1] = np.maximum.reduce([out[..., 1], o, c])
    out[..., 2] = np.minimum.reduce([out[..., 2], o, c])
    out[..., 4:] = np.clip(out[..., 4:], 0, None)
    return out


ZSCORE_WARN = 2.0


def edge_zscore(x_df: pd.DataFrame) -> float:
    """最後一根收盤離輸入窗口平均幾個標準差。

    Kronos 會用輸入窗口的平均與標準差把資料標準化。在加權指數上觀察到：這個值越極端，
    模型越傾向預測價格大幅回到窗口平均，誤差也越大（README 有回測數字）。
    """
    c = x_df["close"].to_numpy(dtype=float)
    return float((c[-1] - c.mean()) / (c.std() + 1e-9))


def make_window(df: pd.DataFrame, end: int, lookback: int, target_dates) -> tuple:
    """以第 end 列為最後一根，取 lookback 根 K 線當輸入，target_dates 為要預測的日期。"""
    x = df.iloc[end - lookback + 1:end + 1]
    return (
        x[FEATURES].reset_index(drop=True),
        x["date"].reset_index(drop=True),
        pd.Series(pd.DatetimeIndex(target_dates)),
    )


def draw_candles(ax, x, o, h, l, c, width: float = 0.6, hollow: bool = False, alpha: float = 1.0) -> None:
    """在整數 x 位置畫 K 線（避免週末與休市日在圖上留空）。"""
    x, o, h, l, c = (np.asarray(v, dtype=float) for v in (x, o, h, l, c))
    colors = np.where(c >= o, UP_COLOR, DOWN_COLOR)
    ax.vlines(x, l, h, colors=colors, linewidth=0.8, alpha=alpha, zorder=2)
    body = np.abs(c - o)
    body = np.maximum(body, (np.nanmax(h) - np.nanmin(l)) * 0.002)  # 十字線也看得到
    ax.bar(x, body, width, bottom=np.minimum(o, c), color="white" if hollow else colors,
           edgecolor=colors, linewidth=0.9, alpha=alpha, zorder=3)


def date_ticks(ax, dates, n: int = 8) -> None:
    dates = pd.DatetimeIndex(dates)
    pos = np.unique(np.linspace(0, len(dates) - 1, min(n, len(dates))).round().astype(int))
    ax.set_xticks(pos)
    ax.set_xticklabels([dates[i].strftime("%Y-%m-%d") for i in pos], rotation=0, fontsize=8)
