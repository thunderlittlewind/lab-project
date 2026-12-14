"""從臺灣證券交易所（TWSE）下載加權指數日 K 線，並快取成 CSV。

資料來源（皆為證交所公開資料，按月查詢）：
- 開高低收：TAIEX/MI_5MINS_HIST「發行量加權股價指數歷史資料」
- 成交量值：afterTrading/FMTQIK「市場成交資訊」的成交股數（volume）與成交金額（amount，元）
- 休市日：holidaySchedule「市場開休市日期」，用來排出未來的交易日

可以單獨執行，只更新資料：
    python kronos_taiex/taiex_data.py --start 2023-01
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

TWSE = "https://www.twse.com.tw/rwd/zh"
OHLC_URL = TWSE + "/TAIEX/MI_5MINS_HIST?date={ym}01&response=json"
VOLUME_URL = TWSE + "/afterTrading/FMTQIK?date={ym}01&response=json"
HOLIDAY_URL = TWSE + "/holidaySchedule/holidaySchedule?date={year}0101&response=json"

# 證交所會暫時封鎖短時間內大量請求的 IP，所以兩次請求至少間隔 2 秒。
REQUEST_INTERVAL = 2.0
COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]
DEFAULT_CACHE = Path(__file__).resolve().parent / "data" / "taiex_daily.csv"

_last_request = 0.0


def _get_json(url: str, retries: int = 3) -> dict:
    global _last_request
    for attempt in range(1, retries + 1):
        wait = REQUEST_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except (OSError, ValueError) as e:  # 網路錯誤或回傳的不是 JSON（例如被暫時封鎖）
            if attempt == retries:
                raise RuntimeError(f"無法從證交所取得資料：{url}\n原因：{e}") from e
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def _roc_date(s: str) -> pd.Timestamp:
    """民國日期 '115/12/01' -> 2026-12-01。"""
    y, m, d = (int(x) for x in s.strip().split("/"))
    return pd.Timestamp(y + 1911, m, d)


def _number(s: str) -> float:
    return float(str(s).replace(",", ""))


def _table(payload: dict, wanted: dict[str, str]) -> pd.DataFrame:
    """把證交所 JSON 的 fields/data 依欄位名稱轉成 DataFrame。"""
    if str(payload.get("stat", "")).upper() != "OK" or not payload.get("data"):
        return pd.DataFrame(columns=["date", *wanted.values()])
    fields = payload["fields"]
    idx = {name: fields.index(src) for src, name in wanted.items()}
    i_date = fields.index("日期")
    rows = [
        {"date": _roc_date(r[i_date]), **{name: _number(r[i]) for name, i in idx.items()}}
        for r in payload["data"]
    ]
    return pd.DataFrame(rows)


def fetch_month(year: int, month: int) -> pd.DataFrame:
    """下載某年某月的加權指數日 K（開高低收 + 成交股數 + 成交金額）。"""
    ym = f"{year}{month:02d}"
    ohlc = _table(
        _get_json(OHLC_URL.format(ym=ym)),
        {"開盤指數": "open", "最高指數": "high", "最低指數": "low", "收盤指數": "close"},
    )
    vol = _table(
        _get_json(VOLUME_URL.format(ym=ym)),
        {"成交股數": "volume", "成交金額": "amount"},
    )
    df = ohlc.merge(vol, on="date", how="inner")
    if len(df) != len(ohlc) or len(df) != len(vol):
        print(f"  注意：{year}-{month:02d} 指數有 {len(ohlc)} 天、成交資訊有 {len(vol)} 天，只保留兩邊都有的 {len(df)} 天")
    return df[COLUMNS]


def _month_range(start: pd.Period, end: pd.Period) -> list[pd.Period]:
    return list(pd.period_range(start, end, freq="M"))


def load_taiex(start: str = "2023-01", cache: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    """讀取加權指數日 K，缺的月份才向證交所下載。

    - 第一次執行會逐月下載（每月 2 個請求、間隔 2 秒，3 年約需 2～3 分鐘）。
    - 之後只會重新下載快取中最後一個月份到本月，以補上新的交易日。
    """
    cache = Path(cache)
    today = pd.Timestamp.today().normalize()
    wanted = _month_range(pd.Period(start, freq="M"), today.to_period("M"))

    cached = pd.DataFrame(columns=COLUMNS)
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache, parse_dates=["date"])
    have = set(cached["date"].dt.to_period("M")) if len(cached) else set()
    last_month = cached["date"].max().to_period("M") if len(cached) else None

    to_fetch = [p for p in wanted if p not in have or (last_month is not None and p >= last_month)]
    if to_fetch:
        print(f"從證交所下載 {len(to_fetch)} 個月份的加權指數資料（每月間隔約 4 秒）...")
    frames = []
    for k, p in enumerate(to_fetch, 1):
        df = fetch_month(p.year, p.month)
        print(f"  [{k}/{len(to_fetch)}] {p}：{len(df)} 個交易日")
        frames.append(df)

    if frames:
        keep = cached[~cached["date"].dt.to_period("M").isin(set(to_fetch))] if len(cached) else cached
        parts = [f for f in [keep, *frames] if len(f)]
        data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
        data = data.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(cache, index=False)
    else:
        data = cached

    data = data[data["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    bad = (data[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if bad.any():
        print(f"  注意：移除 {int(bad.sum())} 筆價格不合理（<=0）的資料")
        data = data[~bad].reset_index(drop=True)
    if data.empty:
        raise RuntimeError("沒有取得任何加權指數資料，請確認網路連線或 --data-start 參數。")
    return data


def market_holidays(year: int) -> set[pd.Timestamp] | None:
    """證交所公告的某年休市日（不含週末）。抓不到該年公告時回傳 None。"""
    try:
        payload = _get_json(HOLIDAY_URL.format(year=year), retries=2)
    except RuntimeError:
        return None
    if str(payload.get("stat", "")).upper() != "OK":
        return None
    # 證交所查不到指定年份時會回傳最近一年的公告，所以只取年份相符的項目
    rows = [(pd.Timestamp(r[0]), r[1]) for r in payload.get("data", []) if pd.Timestamp(r[0]).year == year]
    if not rows:
        return None
    # 「國曆新年開始交易日」「農曆春節前最後交易日」這類項目仍是交易日，其餘才是休市
    return {day for day, name in rows if "交易日" not in name}


def next_trading_days(last_date: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    """從 last_date 的下一天起，排出 n 個交易日（排除週末與證交所公告的休市日）。

    颱風假等臨時休市無法事先知道。
    """
    last_date = pd.Timestamp(last_date).normalize()
    holidays: set[pd.Timestamp] = set()
    missing_years = []
    # 每年約 245 個交易日，多抓一年的休市表就足夠涵蓋 n 天
    for year in range(last_date.year, last_date.year + 2 + n // 245):
        h = market_holidays(year)
        if h is None:
            missing_years.append(year)
        else:
            holidays |= h

    days = []
    d = last_date
    while len(days) < n:
        d += pd.Timedelta(days=1)
        if d.weekday() < 5 and d not in holidays:
            days.append(d)
    used_missing = sorted({d.year for d in days} & set(missing_years))
    if used_missing:
        print(f"  注意：取不到 {used_missing} 年的休市公告，這些年份只排除週末")
    return pd.DatetimeIndex(days)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="下載／更新加權指數日 K 快取")
    ap.add_argument("--start", default="2023-01", help="起始月份，例如 2023-01")
    ap.add_argument("--refresh", action="store_true", help="忽略快取，全部重新下載")
    args = ap.parse_args()
    df = load_taiex(args.start, refresh=args.refresh)
    print(df.tail())
    print(f"共 {len(df)} 個交易日：{df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}，快取：{DEFAULT_CACHE}")
