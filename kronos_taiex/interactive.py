"""互動 K 線圖：滑鼠滾輪縮放、拖曳左右移動，游標停在 K 線上看數字。

forecast.py 會呼叫 write_forecast_html()，輸出一個 HTML 檔，用瀏覽器直接打開即可（不需要伺服器）。
預設把 Plotly 函式庫整個放進檔案（約 5 MB），離線也能看。
"""
from __future__ import annotations

import html
import json
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from common import ZSCORE_WARN

# 深藍底配色。紅漲綠跌是台股慣例；這組紅、綠拉開了明暗，紅綠色盲模擬下也分得出來。
BG, GRID, AXIS = "#0b1433", "#1c2752", "#2c3868"
INK, INK2 = "#eef1fb", "#a3acd0"
UP, DOWN = "#d93b30", "#32b56c"
FORECAST_INK = "#c9d0ee"
MA_LINES = ((20, "20 日均線", "#d28e05"), (60, "60 日均線", "#9887ef"))
FONT = '"Red Hat Text", "PingFang TC", "Microsoft JhengHei", "Noto Sans TC", system-ui, sans-serif'
# 範圍按鈕：往回看幾根歷史 K 線（之後的預測一律顯示）
VIEWS = (("1 個月", 20), ("3 個月", 60), ("6 個月", 120), ("1 年", 240), ("全部", None))


def write_forecast_html(df: pd.DataFrame, result: pd.DataFrame, paths: np.ndarray, args, path,
                        zscore: float, plotlyjs: str = "inline") -> None:
    """把歷史日 K 與預測畫成互動圖，存成 path（.html）。

    df：歷史日 K（date + FEATURES）；result：forecast.py 算出的每日平均 K 線、收盤分位數與收高機率；
    paths：每條取樣路徑，shape (取樣數, 預測天數, 6)；plotlyjs："inline" 把 Plotly 放進檔案，"cdn" 改從網路載入。
    """
    hist = df.reset_index(drop=True)
    n_hist, n_pred = len(hist), len(result)
    dates = pd.DatetimeIndex(list(hist["date"]) + list(result["date"]))
    ds = list(dates.strftime("%Y-%m-%d"))
    dh, dp = ds[:n_hist], ds[n_hist:]
    taiex = args.csv is None
    name = "加權指數" if taiex else args.csv.stem
    vol_col, vol_name, vol_unit, scale = (("amount", "成交金額", " 億元", 1e8) if taiex
                                          else ("volume", "成交量", "", 1.0))
    vol_h = hist[vol_col].to_numpy(float) / scale
    vol_p = result[vol_col].to_numpy(float) / scale
    last = hist.iloc[-1]

    def edge(i: int) -> str:
        """第 i 根與下一根 K 線的分界（i = -1 為第一根的左邊），用來畫區塊和設定顯示範圍。"""
        t = dates[0] - pd.Timedelta(hours=12) if i < 0 else dates[i] + pd.Timedelta(hours=12)
        return t.strftime("%Y-%m-%d %H:%M")

    # 每個日期在價格圖與量圖上要容納的最低、最高值；縮放後 y 軸只依畫面內的 K 線重新調整
    mas = [hist["close"].rolling(n).mean() for n, _, _ in MA_LINES]
    lo = np.r_[np.nanmin(np.column_stack([hist["low"], *mas]), axis=1),
               np.minimum(result["low"], result["close_p10"])]
    hi = np.r_[np.nanmax(np.column_stack([hist["high"], *mas]), axis=1),
               np.maximum(result["high"], result["close_p90"])]
    vol = np.r_[vol_h, vol_p]
    d_arr = np.array(ds)
    pf = ",.0f" if np.nanmax(hi) >= 1000 else ",.2f"  # 價格的顯示格式：指數取整數，低價股留兩位小數

    def y_ranges(a: str, b: str) -> tuple[list, list]:
        m = (d_arr >= a) & (d_arr <= b)  # 和頁面上的 JavaScript 用同一個規則：日期字串比大小
        low, high, vmax = lo[m].min(), hi[m].max(), vol[m].max()
        pad = max((high - low) * 0.06, high * 0.002)
        return [low - pad, high + pad], [0, (vmax if vmax > 0 else 1) * 1.15]

    x_end = edge(len(dates) - 1)
    x0 = edge(max(n_hist - args.plot_days, 0) - 1)
    price_range, vol_range = y_ranges(x0, x_end)
    views = {label: [edge(max(n_hist - (n or n_hist), 0) - 1), x_end] for label, n in VIEWS}

    fig = go.Figure()
    chg = hist["close"].pct_change()
    fig.add_trace(go.Candlestick(
        x=dh, open=hist["open"], high=hist["high"], low=hist["low"], close=hist["close"],
        name=f"{name}日 K", legendgroup="hist", legendrank=1,
        customdata=["" if np.isnan(v) else f"（{v:+.2%}）" for v in chg],
        increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
        decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN),
        hovertemplate="收 <b>%{close:,.2f}</b>%{customdata}<br>"
                      "開 %{open:,.2f}　高 %{high:,.2f}　低 %{low:,.2f}<extra></extra>",
    ))
    for rank, ((_, label, color), ma) in enumerate(zip(MA_LINES, mas), start=2):
        fig.add_trace(go.Scatter(x=dh, y=ma, mode="lines", name=label, legendrank=rank, line=dict(color=color, width=1.5),
                                 hovertemplate=f"{label} <b>%{{y:{pf}}}</b><extra></extra>"))

    xs, ys = [], []
    for p in paths:  # 每條取樣路徑都從最後一根收盤接出去
        xs += [dh[-1], *dp, None]
        ys += [float(last["close"]), *p[:, 3], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"取樣路徑（{len(paths)} 條）", legendrank=9,
                             line=dict(color="rgba(238,241,251,0.15)", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dp, y=result["close_p90"], mode="lines", line=dict(width=0),
                             legendgroup="band", legendrank=7, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dp, y=result["close_p10"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(238,241,251,0.1)", name="收盤 10%–90% 區間",
                             legendgroup="band", legendrank=7, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dp, y=result["close_p50"], mode="lines", name="收盤中位數", legendrank=8,
                             line=dict(color=FORECAST_INK, width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Candlestick(
        x=dp, open=result["open"], high=result["high"], low=result["low"], close=result["close"],
        name="預測 K 線（取樣平均）", legendgroup="pred", legendrank=5,
        customdata=np.column_stack([result["close_p10"], result["close_p50"], result["close_p90"],
                                    result["prob_above_last_close"]]),
        increasing=dict(line=dict(color=UP, width=1.2), fillcolor=BG),
        decreasing=dict(line=dict(color=DOWN, width=1.2), fillcolor=BG),
        hovertemplate=(f"預測收 <b>%{{close:{pf}}}</b>（取樣平均）<br>"
                       f"開 %{{open:{pf}}}　高 %{{high:{pf}}}　低 %{{low:{pf}}}<br>"
                       f"收盤 10%–90%：%{{customdata[0]:{pf}}} – %{{customdata[2]:{pf}}}，中位數 %{{customdata[1]:{pf}}}<br>"
                       f"收盤高於 {last['date']:%m/%d} 的機率 %{{customdata[3]:.0%}}<extra></extra>"),
    ))
    fig.add_trace(go.Bar(
        x=dh, y=vol_h, yaxis="y2", name=vol_name, legendrank=4, showlegend=False,
        marker=dict(color=np.where(hist["close"] >= hist["open"], UP, DOWN), opacity=0.8),
        hovertemplate=f"{vol_name} <b>%{{y:,.0f}}</b>{vol_unit}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=dp, y=vol_p, yaxis="y2", name=f"預測{vol_name}", legendrank=6, showlegend=False,
        marker=dict(color="rgba(0,0,0,0)",
                    line=dict(color=np.where(result["close"] >= result["open"], UP, DOWN), width=1.2)),
        hovertemplate=f"預測{vol_name} <b>%{{y:,.0f}}</b>{vol_unit}<extra></extra>",
    ))

    start = max(n_hist - args.lookback, 0)
    note = dict(showarrow=False, xanchor="left", yanchor="top", font=dict(color=INK2, size=12))
    fig.add_shape(type="rect", x0=edge(start - 1), x1=edge(n_hist - 1), xref="x", y0=0, y1=1, yref="y domain",
                  fillcolor="rgba(238,241,251,0.06)", line_width=0, layer="below")
    fig.add_shape(type="line", x0=edge(n_hist - 1), x1=edge(n_hist - 1), xref="x", y0=0, y1=1, yref="paper",
                  line=dict(color=INK2, width=1.5, dash="dash"))
    fig.add_annotation(x=edge(start - 1), y=1, xref="x", yref="y domain", text=f" 模型輸入 {args.lookback} 根", **note)
    fig.add_annotation(x=edge(n_hist - 1), y=1, xref="x", yref="y domain", text=" 預測 →", **note)
    fig.add_annotation(x=0, y=1, xref="paper", yref="y2 domain", text="成交金額（億元）" if taiex else vol_name,
                       **{**note, "yanchor": "bottom"})

    axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True, tickfont=dict(color=INK2))
    spike = dict(showspikes=True, spikemode="across", spikesnap="cursor", spikecolor=INK2,
                 spikethickness=1, spikedash="solid")
    fig.update_layout(
        template="none", paper_bgcolor=BG, plot_bgcolor=BG, font=dict(family=FONT, color=INK2, size=12),
        margin=dict(l=8, r=8, t=8, b=8), dragmode="pan", hovermode="x unified", hoversubplots="axis",
        hoverlabel=dict(bgcolor="#141f4d", bordercolor=AXIS, font=dict(family=FONT, color=INK, size=13)),
        legend=dict(orientation="h", x=0, y=1, yanchor="bottom", font=dict(color=INK2, size=12)),
        bargap=0.3, barcornerradius=2,
        xaxis=dict(**axis, **spike, type="date", anchor="y2", range=[x0, x_end], rangebreaks=_rangebreaks(dates),
                   hoverformat="%Y-%m-%d",
                   tickformatstops=[dict(dtickrange=[None, "M1"], value="%Y-%m-%d"),
                                    dict(dtickrange=["M1", "M12"], value="%Y-%m"),
                                    dict(dtickrange=["M12", None], value="%Y")],
                   rangeslider=dict(visible=True, thickness=0.07, bgcolor="#101a42", bordercolor=AXIS,
                                    borderwidth=1)),
        yaxis=dict(**axis, **spike, domain=[0.27, 1], side="right", fixedrange=True, range=price_range,
                   tickformat=pf),
        yaxis2=dict(**axis, domain=[0, 0.2], side="right", fixedrange=True, range=vol_range, tickformat=",.0f"),
    )
    spec = fig.to_dict()
    # 下方滑桿裡顯示整段歷史的小 K 線，並把成交量壓扁不顯示（plotly.py 不認得 yaxis2 這個鍵，所以不驗證）
    spec["layout"]["xaxis"]["rangeslider"].update(yaxis=dict(rangemode="auto"),
                                                  yaxis2=dict(rangemode="fixed", range=[0, 1e18]))

    fit = dict(d=ds, lo=np.round(lo, 2).tolist(), hi=np.round(hi, 2).tolist(), v=np.round(vol, 2).tolist(),
               views=views, narrow="3 個月")  # 手機等窄螢幕一開始少顯示一些 K 線
    chart = pio.to_html(
        spec, validate=False, full_html=False, include_plotlyjs=True if plotlyjs == "inline" else "cdn",
        div_id="chart", default_width="100%", default_height="100%", post_script=SCRIPT.replace("__FIT__", json.dumps(fit)),
        config=dict(scrollZoom=True, displayModeBar=False, responsive=True, doubleClick="reset"),
    )

    end = result.iloc[-1]
    prev_close = hist["close"].iloc[-2] if n_hist > 1 else np.nan
    e = html.escape
    tiles = [
        (f"最後收盤（{last['date']:%Y-%m-%d}）", f"{last['close']:,.2f}",
         _delta(last["close"] / prev_close - 1, "（當日）")),
        (f"第 {n_pred} 個交易日平均預測（{end['date']:%Y-%m-%d}）", format(end["close"], pf),
         _delta(end["close"] / last["close"] - 1, "（相對最後收盤）")),
        ("同日收盤 10%–90% 分位", f"{format(end['close_p10'], pf)} – {format(end['close_p90'], pf)}",
         '<span class="note">取樣路徑的範圍，回測顯示偏窄</span>'),
        ("同日收盤高於最後收盤的機率", f"{end['prob_above_last_close']:.0%}",
         f'<span class="note">{len(paths)} 條取樣路徑中的比例</span>'),
    ]
    rows = "".join(
        f"<tr><td>{r['date']:%Y-%m-%d}</td><td>{r['close']:,.2f}</td><td>{r['close_p10']:,.2f}</td>"
        f"<td>{r['close_p50']:,.2f}</td><td>{r['close_p90']:,.2f}</td><td>{r['prob_above_last_close']:.0%}</td></tr>"
        for _, r in result.iterrows()
    )
    warn = ""
    if abs(zscore) > ZSCORE_WARN:
        warn = (f'<p class="warn">注意：最後收盤離模型輸入窗口的平均 {zscore:+.2f} 個標準差。這種時候 Kronos '
                "容易預測價格大幅回到窗口平均，回測中這類預測的誤差明顯較大。</p>")
    title = f"{name}日 K 線與 Kronos-{args.model} {n_pred} 日預測"
    source = "臺灣證券交易所" if taiex else args.csv.name
    page = PAGE.substitute(
        title=e(title),
        heading=e(title).replace(e(f"Kronos-{args.model}"), f'<span class="nw">{e(f"Kronos-{args.model}")}</span>'),
        meta=e(f"資料至 {last['date']:%Y-%m-%d}（{source}）・模型輸入最近 {args.lookback} 根日 K・"
               f"{len(paths)} 條取樣路徑・空心 K 線是取樣平均"),
        tiles="".join(f'<div class="tile"><span class="label">{e(a)}</span><span class="value">{e(b)}</span>{c}</div>'
                      for a, b, c in tiles),
        warn=warn,
        buttons="".join(f'<button type="button" data-view="{e(label)}" aria-pressed="{str(n == args.plot_days).lower()}">'
                        f"{e(label)}</button>" for label, n in VIEWS),
        chart=chart, rows=rows, n_pred=n_pred,
        model=e(f"NeoQuasar/Kronos-{args.model}"),
    )
    path.write_text(page, encoding="utf-8")


def _delta(v: float, suffix: str) -> str:
    if not np.isfinite(v):
        return ""
    cls, arrow = ("up", "▲") if v > 0 else ("down", "▼") if v < 0 else ("", "")
    return f'<span class="delta {cls}">{arrow} {abs(v):.2%}{html.escape(suffix)}</span>'


def _rangebreaks(dates: pd.DatetimeIndex) -> list[dict]:
    """把沒有交易的日子（週末、休市日）從 x 軸拿掉，K 線才會一根接一根。"""
    days = dates.normalize()
    missing = pd.date_range(days.min(), days.max(), freq="D").difference(days)
    breaks = []
    if not (days.dayofweek >= 5).any():  # 資料完全沒有週末（例如台股）：週末整段跳過
        breaks.append(dict(bounds=["sat", "mon"]))
        missing = missing[missing.dayofweek < 5]
    if len(missing):
        breaks.append(dict(values=list(missing.strftime("%Y-%m-%d"))))
    return breaks


# 縮放、拖曳之後，依畫面內的 K 線重新調整兩個 y 軸；範圍按鈕也在這裡接上
SCRIPT = """
var gd = document.getElementById('{plot_id}');
var F = __FIT__;
var btns = Array.prototype.slice.call(document.querySelectorAll('button[data-view]'));
function syncButtons() {  // 目前範圍剛好是某個按鈕的範圍時，標示那個按鈕
  var r = gd.layout.xaxis.range || [];
  btns.forEach(function (b) {
    var v = F.views[b.getAttribute('data-view')];
    b.setAttribute('aria-pressed', String(!!v && v[0] === String(r[0]) && v[1] === String(r[1])));
  });
}
function fitY() {
  var r = (gd.layout.xaxis && gd.layout.xaxis.range) || gd._fullLayout.xaxis.range;
  var a = String(r[0]), b = String(r[1]);
  var lo = Infinity, hi = -Infinity, vm = 0;
  for (var i = 0; i < F.d.length; i++) {
    if (F.d[i] < a || F.d[i] > b) continue;
    if (F.lo[i] < lo) lo = F.lo[i];
    if (F.hi[i] > hi) hi = F.hi[i];
    if (F.v[i] > vm) vm = F.v[i];
  }
  if (!(hi >= lo)) return;
  var pad = Math.max((hi - lo) * 0.06, hi * 0.002);
  Plotly.relayout(gd, {'yaxis.range': [lo - pad, hi + pad], 'yaxis2.range': [0, (vm > 0 ? vm : 1) * 1.15]});
}
gd.on('plotly_relayout', function (ev) {
  if (!Object.keys(ev || {}).some(function (k) { return k.slice(0, 5) === 'xaxis'; })) return;
  syncButtons();
  fitY();
});
btns.forEach(function (b) {
  b.addEventListener('click', function () {
    var v = F.views[b.getAttribute('data-view')];
    if (v) Plotly.relayout(gd, {'xaxis.range': v.slice()});
  });
});
if (gd.clientWidth < 640 && F.views[F.narrow]) Plotly.relayout(gd, {'xaxis.range': F.views[F.narrow].slice()});
"""

PAGE = Template("""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@800&family=Red+Hat+Text:wght@400;600&display=swap">
<style>
:root{color-scheme:dark;--bg:#0b1433;--ink:#eef1fb;--ink2:#a3acd0;--line:#1c2752;--up:#ff8a80;--down:#5fd68f}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Red Hat Text","PingFang TC","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif;overflow-x:clip}
.wrap{max-width:1240px;margin:0 auto;padding:24px 16px 32px}
h1{font:800 clamp(28px,4.2vw,44px)/1.1 "Red Hat Display","PingFang TC","Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif;margin:0 0 8px}
.nw{white-space:nowrap}
.meta{color:var(--ink2);margin:0 0 16px;font-size:15px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:4px 24px}
.tile{border-top:1px solid var(--line);padding:10px 0}
.label,.note,.delta{display:block;font-size:14px;color:var(--ink2)}
.value{display:block;font-size:clamp(24px,3vw,30px);font-weight:600;line-height:1.25}
.delta.up{color:var(--up)}.delta.down{color:var(--down)}
.warn{margin:12px 0 0;padding:10px 14px;border-left:3px solid #d28e05;background:#141f4d;max-width:70ch}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px;margin:20px 0 8px}
.views{display:flex;flex-wrap:wrap;gap:6px}
button{font:inherit;font-size:15px;color:var(--ink);background:#141f4d;border:1px solid #2c3868;border-radius:8px;min-height:44px;padding:0 14px;cursor:pointer}
button:hover{border-color:var(--ink2)}
button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
button:focus-visible,summary:focus-visible{outline:2px solid #9887ef;outline-offset:2px}
.hint{margin:0;color:var(--ink2);font-size:14px}
.chart{height:clamp(480px,74vh,900px)}
details{margin-top:16px;border-top:1px solid var(--line)}
summary{cursor:pointer;min-height:44px;display:flex;align-items:center}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}
th,td{padding:6px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--ink2);font-weight:400}
th:first-child,td:first-child{text-align:left;padding-left:0}
footer{color:var(--ink2);font-size:14px;margin-top:20px;max-width:70ch}
footer p{margin:0 0 6px}
</style>
</head>
<body>
<div class="wrap">
<header>
<h1>$heading</h1>
<p class="meta">$meta</p>
<div class="tiles">$tiles</div>
$warn
</header>
<div class="controls">
<div class="views" role="group" aria-label="顯示範圍">$buttons</div>
<p class="hint">滾輪：縮放　拖曳：左右移動　雙擊：回到預設範圍　下方滑桿：拉出範圍　點圖例：顯示／隱藏</p>
</div>
<div class="chart">$chart</div>
<details>
<summary>預測數字（$n_pred 個交易日）</summary>
<div class="scroll"><table>
<thead><tr><th>日期</th><th>平均收盤</th><th>10% 分位</th><th>中位數</th><th>90% 分位</th><th>收高機率</th></tr></thead>
<tbody>$rows</tbody>
</table></div>
</details>
<footer>
<p>這是模型取樣的結果，不是投資建議。加權指數回測中，取樣區間明顯偏窄（過度自信），收高機率與分位數請打折看；參考價值請用 backtest.py 判斷。</p>
<p>模型：$model・由 kronos_taiex/forecast.py 產生</p>
</footer>
</div>
</body>
</html>
""")
