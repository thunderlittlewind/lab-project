# lab-project

| 資料夾 | 內容 |
|---|---|
| [`kronos_taiex/`](kronos_taiex/) | 用 Kronos-small 預測台灣加權指數日 K 線，附滾動回測 |
| `third_party/Kronos` | Kronos 官方原始碼（git submodule） |

第一次 clone 時請一併抓 submodule：

```bash
git clone --recurse-submodules https://github.com/thunderlittlewind/lab-project.git
# 已經 clone 過的話：
git submodule update --init
```
