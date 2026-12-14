"""滾動回測：在過去每個時間點只用當時以前的資料預測，再和實際走勢比較。

    python kronos_taiex/backtest.py                       # 2025-07-01 起，每 5 個交易日預測一次未來 5 天
    python kronos_taiex/backtest.py --lookback 120        # 比較不同回看長度
    python kronos_taiex/backtest.py --horizon 10 --samples 20
    python kronos_taiex/backtest.py --start 2026-01-01 --allow-short

為什麼預設從 2025-07-01 開始：Kronos 的權重在 2025-06-30 上傳，
在那之前的行情可能出現在預訓練資料裡，拿來回測會高估準確度。

評估方式（每個視窗用前 lookback 根 K 線預測未來 horizon 天，視窗不重疊）：
- 方向命中率：預測的 horizon 天報酬（取樣路徑平均）正負號是否正確，對照「永遠猜漲」
- 價格誤差：第 1～horizon 天收盤的平均絕對百分比誤差，對照「維持最後收盤價」的天真預測
- 預測區間：實際收盤落在取樣路徑 10%～90% 區間內的比例，和模型校準良好時的期望值比較
- 偏離度：最後收盤離輸入窗口平均幾個標準差；太極端時 Kronos 容易預測大幅回到窗口平均
- 簡單策略：預測會漲就持有指數、否則空手（--allow-short 改為做空），扣交易成本後和買進持有比較
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (MODELS, ZSCORE_WARN, add_common_args, edge_zscore, load_input, load_predictor,  # noqa: E402
                    make_window, sample_paths, set_seed)

TRADING_DAYS_PER_YEAR = 245  # 台股一年約 245 個交易日


def main() -> None:
    ap = argparse.ArgumentParser(description="Kronos 加權指數滾動回測")
    add_common_args(ap)
    ap.add_argument("--start", default="2025-07-01", help="回測起始日（第一個被預測的交易日）")
    ap.add_argument("--end", default=None, help="回測結束日，預設到最新資料")
    ap.add_argument("--horizon", type=int, default=5, help="每次預測幾個交易日，也是換倉間隔（預設 5）")
    ap.add_argument("--cost-bps", type=float, default=10.0,
                    help="每次進場或出場的成本，單位 bp（10 = 0.1%%），買進持有也付一次進場成本")
    ap.add_argument("--allow-short", action="store_true", help="預測會跌時做空，而不是空手")
    args = ap.parse_args()
    args.samples = args.samples or 10

    df = load_input(args)
    spec = MODELS[args.model]
    if args.lookback > spec.max_context:
        print(f"注意：{args.model} 最多看 {spec.max_context} 根，lookback 改為 {spec.max_context}")
        args.lookback = spec.max_context

    dates = df["date"]
    first = int((dates < pd.Timestamp(args.start)).sum())  # 第一個 >= start 的交易日（dates 已排序）
    last = len(df) - 1 if args.end is None else int((dates <= pd.Timestamp(args.end)).sum()) - 1
    origin0 = first - 1  # 第一個視窗的最後一根輸入 K 線
    if origin0 - args.lookback + 1 < 0:
        raise SystemExit(f"{args.start} 之前只有 {max(origin0 + 1, 0)} 根 K 線，少於 lookback={args.lookback}；"
                         "請把 --data-start 往前調，或把 --start 往後調")
    origins = list(range(origin0, last - args.horizon + 1, args.horizon))
    if not origins:
        raise SystemExit("回測區間太短，放不下任何一個完整的預測視窗")

    h = args.horizon
    windows = [make_window(df, o, args.lookback, dates.iloc[o + 1:o + h + 1]) for o in origins]
    print(f"回測：{dates.iloc[origins[0] + 1].date()} ~ {dates.iloc[origins[-1] + h].date()}，"
          f"{len(origins)} 個視窗 × {args.samples} 條路徑，每次預測 {h} 天")
    predictor, _ = load_predictor(args.model, args.device)
    set_seed(args.seed)
    paths = sample_paths(predictor, windows, h, args.samples, args.batch_size, T=args.T, top_p=args.top_p)

    close = df["close"].to_numpy()
    c0 = close[origins]                                            # 每個視窗最後一根的收盤
    actual = np.stack([close[o + 1:o + h + 1] for o in origins])   # (視窗, h)
    pred = paths[:, :, :, 3].mean(axis=1)                          # 取樣路徑平均收盤 (視窗, h)
    pred_ret = pred[:, -1] / c0 - 1
    real_ret = actual[:, -1] / c0 - 1
    prob_up = (paths[:, :, -1, 3] > c0[:, None]).mean(axis=1)
    q10, q90 = np.quantile(paths[:, :, -1, 3], [0.1, 0.9], axis=1)  # horizon 天後收盤的 10%/90% 分位數
    zs = np.array([edge_zscore(w[0]) for w in windows])

    cost = args.cost_bps / 1e4
    pos = np.where(pred_ret > 0, 1.0, -1.0 if args.allow_short else 0.0)
    trades = np.abs(np.diff(np.r_[0.0, pos]))
    strat = pos * real_ret - cost * trades
    hold = real_ret.copy()
    hold[0] -= cost

    rows = pd.DataFrame({
        "origin_date": dates.iloc[origins].dt.date.to_numpy(),
        "target_date": dates.iloc[[o + h for o in origins]].dt.date.to_numpy(),
        "window_z": zs, "last_close": c0, "pred_close": pred[:, -1],
        "pred_close_p10": q10, "pred_close_p90": q90, "actual_close": actual[:, -1],
        "pred_return": pred_ret, "actual_return": real_ret, "prob_up": prob_up,
        "position": pos, "strategy_return": strat,
    })

    lines = summarize(args, h, c0, actual, pred, pred_ret, real_ret, q10, q90, zs, pos, trades, strat, hold)
    print("\n" + "\n".join(lines))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"backtest_{args.model}_L{args.lookback}_h{h}_{rows['origin_date'].iloc[0]:%Y%m%d}_{rows['target_date'].iloc[-1]:%Y%m%d}"
    rows.to_csv(args.out_dir / f"{stem}.csv", index=False, float_format="%.6f")
    (args.out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(df, origins, pred, strat, hold, args, args.out_dir / f"{stem}.png")
    print(f"\n已輸出：{args.out_dir / (stem + '.csv')}\n        {args.out_dir / (stem + '.txt')}"
          f"\n        {args.out_dir / (stem + '.png')}")


def perf(returns: np.ndarray, periods_per_year: float) -> dict:
    equity = np.cumprod(1 + returns)
    years = len(returns) / periods_per_year
    peak = np.maximum.accumulate(np.r_[1.0, equity])
    std = returns.std(ddof=1)
    return {
        "total": equity[-1] - 1,
        "cagr": equity[-1] ** (1 / years) - 1,
        "vol": std * math.sqrt(periods_per_year),
        "sharpe": returns.mean() / std * math.sqrt(periods_per_year) if std > 0 else float("nan"),
        "mdd": (np.r_[1.0, equity] / peak - 1).min(),
    }


def summarize(args, h, c0, actual, pred, pred_ret, real_ret, q10, q90, zs, pos, trades, strat, hold) -> list[str]:
    n = len(c0)
    hit = np.mean(np.sign(pred_ret) == np.sign(real_ret))
    up_rate = np.mean(real_ret > 0)
    ci = 1.96 * math.sqrt(hit * (1 - hit) / n)
    corr = np.corrcoef(pred_ret, real_ret)[0, 1]
    ppy = TRADING_DAYS_PER_YEAR / h

    out = [
        f"=== Kronos-{args.model} 加權指數回測（lookback {args.lookback}、每次預測 {h} 天、{args.samples} 條路徑）===",
        f"視窗數：{n}",
        "",
        f"[方向] {h} 天後收盤漲跌方向命中率：{hit:.1%}（95% 信賴區間約 ±{ci:.1%}）",
        f"       對照「永遠猜漲」：{up_rate:.1%}；「永遠猜跌」：{1 - up_rate:.1%}",
        f"       預測報酬與實際報酬的相關係數：{corr:+.3f}",
        "",
        "[價格] 收盤價的平均絕對百分比誤差（MAPE），越小越好：",
    ]
    for d in range(h):
        k = np.mean(np.abs(pred[:, d] / actual[:, d] - 1))
        naive = np.mean(np.abs(c0 / actual[:, d] - 1))
        out.append(f"       第 {d + 1} 天：Kronos {k:.2%}，維持最後收盤 {naive:.2%}")
    ape = np.abs(pred[:, -1] / actual[:, -1] - 1)
    diff = ape - np.abs(c0 / actual[:, -1] - 1)
    t = diff.mean() / (diff.std(ddof=1) / math.sqrt(n)) if n > 1 and diff.std(ddof=1) > 0 else float("nan")
    out.append(f"       第 {h} 天 Kronos 減天真預測的誤差：{diff.mean():+.2%}，配對 t 值 {t:+.2f}"
               "（|t| < 2 大致表示差異不顯著）")

    inside = (actual[:, -1] >= q10) & (actual[:, -1] <= q90)
    # 用 S 條路徑的樣本分位數（線性內插）當區間時，即使模型校準良好，期望涵蓋率也只有 0.8(S-1)/(S+1)
    expected = 0.8 * (args.samples - 1) / (args.samples + 1)
    out += [
        "",
        f"[區間] {h} 天後收盤落在取樣路徑 10%～90% 區間的比例：{inside.mean():.0%}，區間平均寬度 {np.mean((q90 - q10) / c0):.1%}",
        f"       模型校準良好時約為 {expected:.0%}（{args.samples} 條路徑；路徑無限多時為 80%），明顯偏低表示區間太窄",
    ]
    extreme = np.abs(zs) > ZSCORE_WARN
    line = (f"[偏離度] 最後收盤離窗口平均超過 ±{ZSCORE_WARN:g} 個標準差的視窗：{extreme.mean():.0%}（{extreme.sum()} 個）；"
            f"偏離度與預測報酬的相關係數 {np.corrcoef(zs, pred_ret)[0, 1]:+.2f}")
    out += ["", line]
    if 0 < extreme.sum() < n:
        out.append(f"       這些視窗的第 {h} 天誤差 {ape[extreme].mean():.2%}，其餘視窗 {ape[~extreme].mean():.2%}")

    s, b = perf(strat, ppy), perf(hold, ppy)
    rule = "預測漲就做多、跌就做空" if args.allow_short else "預測漲就持有、否則空手"
    out += [
        "",
        f"[策略] {rule}；每次進出成本 {args.cost_bps:g} bp；不含股利（加權指數是價格指數）",
        f"       總報酬：策略 {s['total']:+.1%}，買進持有 {b['total']:+.1%}",
        f"       年化報酬：策略 {s['cagr']:+.1%}，買進持有 {b['cagr']:+.1%}",
        f"       年化波動：策略 {s['vol']:.1%}，買進持有 {b['vol']:.1%}",
        f"       夏普值：策略 {s['sharpe']:.2f}，買進持有 {b['sharpe']:.2f}",
        f"       最大回撤：策略 {s['mdd']:.1%}，買進持有 {b['mdd']:.1%}",
        f"       持有{'或做空' if args.allow_short else ''}的時間 {np.mean(pos != 0):.0%}，進出 {int(trades.sum())} 次",
        "",
        "提醒：視窗數有限，命中率與報酬的誤差範圍很大；這只是單一指數、單一期間的結果，不代表未來表現。",
    ]
    return out


def plot(df, origins, pred, strat, hold, args, path) -> None:
    h = args.horizon
    dates = df["date"]
    span = df.iloc[origins[0]:origins[-1] + h + 1]
    fig, (ax, axe) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})
    ax.plot(span["date"], span["close"], color="black", lw=1.1, label="Actual close")
    for k, o in enumerate(origins):
        x = dates.iloc[o:o + h + 1]
        y = np.r_[df["close"].iloc[o], pred[k]]
        ax.plot(x, y, color="tab:orange", lw=1.2, alpha=0.9, label="Kronos mean forecast" if k == 0 else None)
        ax.plot(x.iloc[0], y[0], "o", color="tab:orange", ms=2.5)
    ax.set_ylabel("TAIEX" if args.csv is None else "Price")
    ax.set_title(f"Walk-forward backtest · Kronos-{args.model} · lookback {args.lookback} · "
                 f"{h}-day forecasts every {h} days · {args.samples} samples each", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    x = dates.iloc[[origins[0]] + [o + h for o in origins]]
    rule = "long/short" if args.allow_short else "long/flat"
    axe.plot(x, np.r_[1.0, np.cumprod(1 + strat)], color="tab:blue", lw=1.4,
             label=f"Kronos signal ({rule}, {args.cost_bps:g} bp cost)")
    axe.plot(x, np.r_[1.0, np.cumprod(1 + hold)], color="gray", lw=1.4, label="Buy & hold")
    axe.axhline(1.0, color="black", lw=0.6)
    axe.set_ylabel("Equity (start = 1)")
    axe.legend(loc="upper left", fontsize=8)
    axe.grid(alpha=0.25)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
