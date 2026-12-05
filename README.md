# multi-llm-agent

輕量多模型 AI agent：用 OpenAI 相容介面串聯不同的 LLM。只用 Python 標準函式庫，不用裝任何額外套件，clone 下來就能跑。

四種模式：

- **route**：依任務難易自動選模型（簡單用快又便宜的，複雜用強的），規則透明可解釋
- **chain**：串聯，一個模型起草、另一個審稿、再修改定稿
- **compare**：同一個問題同時跑多個模型，並排比較結果、耗時與 token 用量
- **chat**：單模型對話

內建 DeepSeek `deepseek-flash`（DeepSeek-V4.1-Flash-1017，快又便宜）與 `deepseek-pro`（DeepSeek-V4-Pro-0813，較強）；OpenAI、Gemini（OpenAI 相容端點）、Ollama（本機、免金鑰）提供設定範例。

## 快速開始

```bash
git clone https://github.com/ntuc1167/multi-llm-agent.git
cd multi-llm-agent
cp config.example.json config.json   # 依需求修改，不含任何金鑰
export DEEPSEEK_API_KEY=你的金鑰    # 金鑰只放環境變數，絕對不要寫進檔案
python -m multi_llm_agent.cli compare "用一句話解釋什麼是遞迴"
```

Python 3.10+，只用標準函式庫（urllib 做 HTTP）。沒有 `config.json` 時，只要設定了 `DEEPSEEK_API_KEY` 也能直接跑（自動用內建 DeepSeek preset）。

## 設定方式

設定檔 `config.json`（範例見 `config.example.json`）裡每個 provider 只有四個欄位：

```json
{
  "name": "deepseek-flash",
  "base_url": "https://api.deepseek.com/v1",
  "model": "deepseek-flash",
  "api_key_env": "DEEPSEEK_API_KEY"
}
```

`api_key_env` 是環境變數名稱，程式執行時才去讀，檔案裡不放金鑰。Ollama 是本機服務，`api_key_env` 設為 `null` 即可。

| 環境變數 | 用途 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek（flash 與 pro 共用） |
| `OPENAI_API_KEY` | OpenAI |
| `GEMINI_API_KEY` | Gemini（OpenAI 相容端點） |
| — | Ollama（本機，免金鑰，需先跑 `ollama serve`） |

## 用法

> 以下範例皆為 2026-12-05 實際對 DeepSeek API 跑出來的結果（token 數與耗時為當次實測）。指令是使用者設定好金鑰後可直接跑的等效指令。

### compare：多模型並排比較

```bash
python -m multi_llm_agent.cli compare "用一句話解釋什麼是遞迴"
```

```
--- deepseek-flash / deepseek-flash (54 tokens, 1.9s) ---
遞迴是一種函式在執行過程中直接或間接呼叫自身的程式設計技巧，透過將問題分解為更小的同類子問題來求解，並以終止條件避免無限迴圈。

--- deepseek-pro / deepseek-v4-pro (49 tokens, 2.4s) ---
遞迴就是函式在解決問題時直接或間接呼叫自己，把大問題拆成結構相同的小問題，直到抵達基本情況再逐層返回結果。
```

只想比其中幾個模型：`--providers deepseek-flash,deepseek-pro`。

### route：自動選模型

```bash
python -m multi_llm_agent.cli route "用一句話解釋為什麼天空是藍的"
```

```
路由：deepseek-flash（難度分數 0 < 門檻 2，用快又便宜的模型）
陽光穿過大氣時，波長較短的藍光比紅光更容易被空氣分子散射（瑞利散射），因此天空佈滿了從四面八方散射而來的藍光。
[deepseek-flash / deepseek-flash] 52 tokens，1.5s
```

複雜任務會自動換強的模型：

```bash
python -m multi_llm_agent.cli route "寫一個 Python 程式實作快速排序，並解釋時間複雜度"
```

```
路由：deepseek-pro（難度分數 2 >= 門檻 2，用較強的模型）
  - 複雜關鍵字：程式 (+2)
以下是快速排序的 Python 程式實作與時間複雜度分析：

## 快速排序程式碼

```python
def quick_sort(arr):
    """
    快速排序實作（原地排序版本）
    """
    def _quick_sort(arr, low, high):
        if low < high:
            pivot_index = partition(arr, low, high)
            _quick_sort(arr, low, pivot_index - 1)
            _quick_sort(arr, pivot_index + 1, high)

    def partition(arr, low, high):
        pivot = arr[high]
        i = low - 1
        for j in range(low, high):
            if arr[j] <= pivot:
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        return i + 1

    _quick_sort(arr, 0, len(arr) - 1)
    return arr
```

……（後面還有簡潔版、測試程式、時間複雜度分析與優化建議，完整輸出 1218 tokens，12.5s）
```

想自己指定模型，不走路由：`--model deepseek-pro`（可用 provider 名稱或 model id）。

#### 路由規則（透明、可解釋）

難度分數由三條規則加總，門檻預設 2 分（可在設定檔 `router.threshold` 調整）：

| 規則 | 分數 |
|---|---|
| 長度 > 600 字 | +3 |
| 長度 > 200 字 | +2 |
| 長度 > 60 字 | +1 |
| 含複雜關鍵字（程式、演算法、架構、證明、分析、法律……） | +2 |
| 含程式碼區塊 | +2 |
| 3 個以上問句 | +1 |

分數 >= 門檻用強模型，否則用快又便宜的模型。每次執行都會印出分數與觸發的規則，不假裝是 AI 判斷。

### chain：起草 → 審稿 → 修改

```bash
python -m multi_llm_agent.cli chain "寫一個 Python 函式判斷質數，要有註解" \
  --draft deepseek-flash --review deepseek-pro --revise deepseek-flash
```

以下為實測輸出節錄（完整一次跑完：合計 4139 tokens，15.9s）：

審稿（deepseek-pro，1267 tokens）指出的部分問題：

> 1. **浮點數處理不當**：函式未檢查輸入是否為整數。若傳入浮點數（如 `is_prime(5.0)`），程式不會報錯，但會將浮點數視為整數進行判斷，這可能不是預期行為。
>
> 3. **缺少型別提示**：參數 `n` 和回傳值雖然在 docstring 中有說明，但未使用 Python 的型別提示（type hints），如 `def is_prime(n: int) -> bool:`。
>
> 5. **缺少邊界條件測試**：測試範例中缺少負數、0、1、很大的質數、很大的合數等邊界測試案例。
>
> 9. **可考慮使用型別驗證**：可在函式開頭加入 `if not isinstance(n, int): raise TypeError(...)` 來明確處理非整數輸入。

修改後定稿（deepseek-flash，2181 tokens）：

```python
def is_prime(n: int) -> bool:
    """
    判斷一個整數是否為質數。

    參數:
        n (int): 要判斷的整數

    回傳:
        bool: 若 n 為質數回傳 True，否則回傳 False

    例外:
        TypeError: 當 n 不是整數時拋出
    """

    # 明確拒絕非整數輸入（bool 為 int 的子類別，需一併排除）
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"參數必須為整數，收到的是 {type(n).__name__}")

    # 小於 2 的整數（包含負數、0、1）都不是質數
    if n < 2:
        return False

    # 2 是最小的質數，也是唯一的偶數質數
    if n == 2:
        return True

    # 排除其他偶數
    if n % 2 == 0:
        return False

    # 只需檢查到 √n：若 n = a × b，則 a、b 中必有一個 ≤ √n
    # 從 3 開始以步長 2 遞增，只檢查奇數
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2

    return True
```

`--rounds 2` 可重複審稿＋修改兩輪；`--revise` 可指定另一個模型負責修改。

### chat：單模型對話

```bash
python -m multi_llm_agent.cli chat --provider deepseek-flash
```

實測對話節錄（deepseek-flash）：

```
你：什麼是光合作用？
deepseek-flash：光合作用是指綠色植物、藻類和某些細菌利用光能，將二氧化碳和水轉化為葡萄糖等有機物，並釋放氧氣的過程。簡單來說，就是植物「用陽光做飯」的過程。

**核心公式：**
6CO₂ + 6H₂O →（光能、葉綠素） C₆H₁₂O₆ + 6O₂
（二氧化碳 + 水 → 葡萄糖 + 氧氣）
（340 tokens，2.6s）

你：那植物晚上還會進行光合作用嗎？
deepseek-flash：簡單來說：**不會**。植物晚上通常不進行光合作用，因為光合作用的核心前提是需要**光能**，沒有光就無法啟動光反應。但植物晚上仍然會進行**呼吸作用**。
……
**總結：** 光合作用需要光，晚上沒有光就不進行（CAM植物只是晚上先「備料」）；但呼吸作用不分晝夜，所以植物晚上仍在「呼吸」。
（791 tokens，3.4s）
```

輸入 `/exit` 離開，`/reset` 清除對話紀錄。

## 成本說明

DeepSeek 價格（人民幣／每百萬 tokens，尖峰價，依 DeepSeek 官方文件 2026-11-29；價格會變，以官方為準）：

| 模型 | 輸入 | 輸出 |
|---|---|---|
| deepseek-flash（DeepSeek-V4.1-Flash-1017） | 2 | 8 |
| deepseek-v4-pro（DeepSeek-V4-Pro-0813） | 9 | 27 |

pro 的輸出單價約為 flash 的 3.4 倍，所以路由把簡單任務交給 flash 是真的在省錢。上面 `route` 指令執行後會印出本次呼叫的估算費用。本 README 的實測範例：compare 兩次呼叫合計約 100 tokens，chain 一次跑完 4139 tokens，以上皆為零錢等級的花費。

## 測試

```bash
python -m unittest discover -s tests -v
```

16 個測試，全部用 mock provider／mock HTTP，不需要金鑰、不連網路，涵蓋路由規則、chain 步驟順序與內容傳遞、compare 並行與單一失敗容錯、provider 的 HTTP 請求與錯誤處理、設定檔的環境變數解析。

## 專案結構

```
multi-llm-agent/
├── multi_llm_agent/
│   ├── __init__.py      # 套件入口
│   ├── providers.py     # OpenAI 相容 provider、preset、設定載入
│   ├── router.py        # 規則式路由（可解釋）與成本表
│   ├── chain.py         # 起草 → 審稿 → 修改
│   ├── compare.py       # 多模型並行比較
│   └── cli.py           # route / chain / compare / chat 四個指令
├── tests/
│   └── test_agent.py    # unittest，mock 測試
├── config.example.json  # 設定範例（只有佔位符，沒有金鑰）
├── README.md
└── LICENSE              # MIT
```

## 注意事項

- 金鑰一律走環境變數，不要寫進任何檔案，也不要貼到對話或 issue 裡。
- 本專案不綁定任何一家模型：只要是 OpenAI 相容端點（base_url + api_key + model），加進設定檔就能用。
- DeepSeek 思考模式預設開啟；本專案不另外設定 thinking 參數，沿用各家 API 的預設行為。

## 授權

MIT License，Copyright (c) 2026 A CHA。
