# 用 Kronos-small 預測台灣加權指數

[Kronos](https://github.com/shiyu-coder/Kronos)（AAAI 2026）是專門用 K 線預訓練的開源基礎模型。這個範例用其中的 **Kronos-small**（2,470 萬參數）預測台灣加權指數（TAIEX）的日 K，並用滾動回測檢查準確度。

| 檔案 | 用途 |
|---|---|
| `taiex_data.py` | 從證交所下載加權指數日 K 與休市日，快取在 `data/` |
| `forecast.py` | 預測未來 N 個交易日，輸出 CSV 與圖 |
| `backtest.py` | 滾動回測：方向命中率、價格誤差、簡單進出策略 |
| `common.py` | 共用工具：載入模型、取樣、畫 K 線 |

## 安裝

```bash
git clone --recurse-submodules https://github.com/thunderlittlewind/lab-project.git
cd lab-project
python -m venv .venv
source .venv/bin/activate          # Windows：.venv\Scripts\activate

# 沒有 NVIDIA 顯卡時，先裝 CPU 版 PyTorch（檔案小很多）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r kronos_taiex/requirements.txt
```

- Kronos 原始碼在 `third_party/Kronos`（git submodule，固定在測試過的版本）。如果資料夾是空的，執行 `git submodule update --init`。
- 第一次執行會從 Hugging Face 下載模型權重，Kronos-small 加上 tokenizer 約 115 MB。
- 測試環境：Python 3.13、PyTorch 2.15（CPU）、pandas 3.1、numpy 2.5、matplotlib 3.11、huggingface_hub 2.7。

## 資料來源

全部來自臺灣證券交易所的公開資料，按月下載：

| Kronos 欄位 | 證交所資料 |
|---|---|
| open / high / low / close | 發行量加權股價指數歷史資料（MI_5MINS_HIST） |
| volume | 市場成交資訊的成交股數（FMTQIK） |
| amount | 市場成交資訊的成交金額，單位元（FMTQIK） |
| 未來交易日 | 市場開休市日期（holidaySchedule） |

第一次執行會下載 2023-01 起的資料。證交所會封鎖過於頻繁的請求，所以每個請求間隔 2 秒，3 年多的資料約需 3 分鐘。之後只會更新最新一個月，只要幾秒。也可以單獨更新資料：`python kronos_taiex/taiex_data.py`。

## 預測未來走勢

```bash
python kronos_taiex/forecast.py
```

預設用最近 400 根日 K，預測未來 20 個交易日，取 30 條路徑。在 4 核 CPU 上約 45 秒。輸出在 `kronos_taiex/outputs/`：

- `forecast_<最後交易日>.png`：近期 K 線、預測 K 線（空心，為 30 條路徑的平均）、收盤價 10%～90% 區間、部分取樣路徑
- `forecast_<最後交易日>.csv`：每個預測日的平均開高低收量額、收盤價 10%/50%/90% 分位數、收盤高於最後收盤的比例

常用參數：

| 參數 | 預設 | 說明 |
|---|---|---|
| `--pred-len` | 20 | 預測幾個交易日 |
| `--samples` | 30 | 取樣路徑數，越多分佈越穩，時間也越久 |
| `--lookback` | 400 | 輸入幾根 K 線，Kronos-small 最多 512 |
| `--T`、`--top-p` | 1.0、0.9 | 取樣溫度與 top-p，調小會更保守、路徑更集中 |
| `--seed` | 42 | 亂數種子，固定後結果可重現 |
| `--model` | small | 也可選 `base`（1 億參數，較慢）或 `mini` |
| `--device` | 自動 | `cuda:0`、`mps` 或 `cpu` |
| `--csv` | 無 | 改用自己的日 K CSV，見下方 |

### 為什麼要取多條路徑

Kronos 是生成式模型，每一步都從機率分佈抽下一根 K 線，所以同樣的輸入每次跑出來都不一樣。Kronos 內建的 `sample_count` 會把多條路徑直接平均，看不到分散程度。這個範例改成保留每一條路徑：平均值當作點預測，分位數當作區間，「收在最後收盤之上的比例」可以粗略當成上漲機率。

## 回測

```bash
python kronos_taiex/backtest.py
```

做法：從 2025-07-01 起，每 5 個交易日用「當時以前」的 400 根 K 線預測未來 5 天，視窗不重疊。每個視窗取 10 條路徑，4 核 CPU 約 4 分鐘。

回測從 2025-07-01 開始，是因為 Kronos 的權重在 2025-06-30 上傳，之前的行情可能在預訓練資料裡，拿來回測會高估準確度。

會輸出三種評估：

1. **方向命中率**：5 天後收盤的漲跌方向猜對的比例，對照「永遠猜漲」。
2. **價格誤差**：第 1～5 天收盤的平均絕對百分比誤差（MAPE），對照「維持最後收盤價」的天真預測。指數價格接近隨機漫步，這個天真預測很難打敗。
3. **簡單進出策略**：預測會漲就持有指數、否則空手，每次進出扣 10 bp 成本，和買進持有比較。加 `--allow-short` 改為預測會跌時做空。

常用參數：`--start`、`--end`（回測區間）、`--horizon`（每次預測幾天）、`--samples`、`--cost-bps`、`--allow-short`。

## 用其他資料

任何日 K CSV 都可以，欄位為 `date, open, high, low, close`，`volume`、`amount` 可省略：

```bash
python kronos_taiex/forecast.py --csv my_stock.csv
python kronos_taiex/forecast.py --csv us_stock.csv --calendar weekdays   # 非台股：未來日期只排除週末
python kronos_taiex/backtest.py --csv my_stock.csv --start 2025-07-01
```

## 注意事項

- 加權指數是價格指數，不含股利，所以「買進持有」的報酬會略低於實際持有 0050 等 ETF。
- volume 和 amount 是全市場成交股數與金額（含零股、盤後定價、鉅額交易），不是只有指數成分股。
- 未來交易日依證交所公告的休市日排定，颱風假等臨時休市無法事先知道。
- 回測的視窗數有限，命中率與報酬的誤差範圍很大，只代表單一指數、單一期間。
- 這是研究用的範例，不是投資建議。
