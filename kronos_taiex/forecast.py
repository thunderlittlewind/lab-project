"""用 Kronos 預測台灣加權指數未來 N 個交易日的日 K 線。

    python kronos_taiex/forecast.py                      # Kronos-small，回看 400 天，預測 20 天，30 條路徑
    python kronos_taiex/forecast.py --pred-len 10 --samples 50
    python kronos_taiex/forecast.py --csv my_stock.csv   # 改用自己的日 K 資料

輸出（kronos_taiex/outputs/）：
    forecast_<最後交易日>.csv   每個預測日的平均 K 線、收盤價 10%/50%/90% 分位數、收高於最後收盤的機率
    forecast_<最後交易日>.png   近期 K 線 + 預測 K 線與區間
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (FEATURES, MODELS, add_common_args, date_ticks, draw_candles, load_input,  # noqa: E402
                    load_predictor, make_window, sample_paths, set_seed)
from taiex_data import next_trading_days  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Kronos 預測加權指數未來的日 K 線")
    add_common_args(ap)
    ap.add_argument("--pred-len", type=int, default=20, help="預測幾個交易日（預設 20）")
    ap.add_argument("--calendar", choices=["twse", "weekdays"], default="twse",
                    help="未來交易日的排法：twse＝排除證交所公告休市日，weekdays＝只排除週末")
    ap.add_argument("--plot-days", type=int, default=120, help="圖上顯示多少根歷史 K 線")
    args = ap.parse_args()
    args.samples = args.samples or 30

    df = load_input(args)
    spec = MODELS[args.model]
    if args.lookback > spec.max_context:
        print(f"注意：{args.model} 最多看 {spec.max_context} 根，lookback 改為 {spec.max_context}")
        args.lookback = spec.max_context
    if len(df) < args.lookback:
        raise SystemExit(f"資料只有 {len(df)} 根，少於 lookback={args.lookback}，請把 --data-start 往前調")

    last = df.iloc[-1]
    if args.calendar == "twse":
        target_dates = next_trading_days(last["date"], args.pred_len)
    else:
        target_dates = pd.bdate_range(last["date"] + pd.Timedelta(days=1), periods=args.pred_len)

    print(f"輸入：{df['date'].iloc[-args.lookback].date()} ~ {last['date'].date()} 共 {args.lookback} 根日 K")
    print(f"預測：{target_dates[0].date()} ~ {target_dates[-1].date()} 共 {args.pred_len} 個交易日，"
          f"{args.samples} 條取樣路徑")
    predictor, _ = load_predictor(args.model, args.device)
    set_seed(args.seed)
    window = make_window(df, len(df) - 1, args.lookback, target_dates)
    paths = sample_paths(predictor, [window], args.pred_len, args.samples, args.batch_size,
                         T=args.T, top_p=args.top_p)[0]  # (samples, pred_len, 6)

    closes = paths[:, :, 3]
    q10, q50, q90 = np.quantile(closes, [0.1, 0.5, 0.9], axis=0)
    result = pd.DataFrame(paths.mean(axis=0), columns=FEATURES)
    result.insert(0, "date", target_dates)
    result["close_p10"], result["close_p50"], result["close_p90"] = q10, q50, q90
    result["prob_above_last_close"] = (closes > last["close"]).mean(axis=0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"forecast_{last['date']:%Y%m%d}"
    result.to_csv(args.out_dir / f"{stem}.csv", index=False, float_format="%.4f")
    plot(df, result, paths, args, args.out_dir / f"{stem}.png")

    print(f"\n最後交易日 {last['date'].date()} 收盤 {last['close']:,.2f}")
    print("收高機率＝取樣路徑中，當天收盤高於最後收盤的比例")
    print("日期" + " " * 12 + "平均收盤" + " " * 5 + "10% 分位" + " " * 5 + "90% 分位" + " " * 2 + "收高機率")
    for _, r in result.iterrows():
        print(f"{r['date']:%Y-%m-%d}  {r['close']:>12,.2f} {r['close_p10']:>12,.2f} {r['close_p90']:>12,.2f}"
              f"  {r['prob_above_last_close']:>8.0%}")
    print(f"\n已輸出：{args.out_dir / (stem + '.csv')}\n        {args.out_dir / (stem + '.png')}")
    print("提醒：這是模型取樣的結果，不是投資建議；請搭配 backtest.py 的回測結果判斷參考價值。")


def plot(df: pd.DataFrame, result: pd.DataFrame, paths: np.ndarray, args, path) -> None:
    hist = df.iloc[-args.plot_days:].reset_index(drop=True)
    n_hist, n_pred = len(hist), len(result)
    xh = np.arange(n_hist)
    xf = np.arange(n_hist, n_hist + n_pred)
    dates = list(hist["date"]) + list(result["date"])

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    draw_candles(ax, xh, hist["open"], hist["high"], hist["low"], hist["close"])
    for p in paths[: min(15, len(paths))]:  # 幾條個別取樣路徑，看得出預測的分散程度
        ax.plot(np.r_[xh[-1], xf], np.r_[hist["close"].iloc[-1], p[:, 3]], color="gray", lw=0.6, alpha=0.35)
    ax.fill_between(xf, result["close_p10"], result["close_p90"], color="tab:blue", alpha=0.15,
                    label="10%–90% of sampled closes")
    ax.plot(xf, result["close_p50"], color="tab:blue", lw=1.2, ls="--", label="Median sampled close")
    draw_candles(ax, xf, result["open"], result["high"], result["low"], result["close"], hollow=True)
    ax.axvline(n_hist - 0.5, color="black", ls=":", lw=1)
    ax.plot([], [], color="gray", lw=0.6, label="Individual sample paths")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylabel("TAIEX" if args.csv is None else "Price")
    ax.grid(alpha=0.25)
    last = hist.iloc[-1]
    ax.set_title(f"{'TAIEX' if args.csv is None else args.csv.stem} daily · Kronos-{args.model} · "
                 f"lookback {args.lookback} · {args.samples} samples · forecast from {last['date']:%Y-%m-%d}"
                 f" (hollow candles = mean of samples)", fontsize=10)

    if args.csv is None:
        vol_h, vol_f, label = hist["amount"] / 1e8, result["amount"] / 1e8, "Turnover (NT$100M)"
    else:
        vol_h, vol_f, label = hist["volume"], result["volume"], "Volume"
    up_h = np.where(hist["close"] >= hist["open"], "#d62728", "#2ca02c")
    up_f = np.where(result["close"] >= result["open"], "#d62728", "#2ca02c")
    axv.bar(xh, vol_h, 0.6, color=up_h, alpha=0.7)
    axv.bar(xf, vol_f, 0.6, color="white", edgecolor=up_f, linewidth=0.9)
    axv.axvline(n_hist - 0.5, color="black", ls=":", lw=1)
    axv.set_ylabel(label)
    axv.grid(alpha=0.25)
    date_ticks(axv, dates, n=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
