# NVIDIA NIM CAG 入門專案

用 NVIDIA NIM 微服務實作 **CAG（快取增強生成，Cache-Augmented Generation）**。和 [RAG 專案](../README.md) 用同一套 NIM 與設定方式，可以直接對照。

## CAG 是什麼

RAG 每次提問都要先檢索、挑出幾段資料再生成。CAG 反過來：**知識庫不大時就不檢索**，把全部文件一次放進 LLM 的長上下文，做成每次都一模一樣的「知識前綴」。推論伺服器會把這段前綴算好的 KV cache 存起來，之後每個問題只需要計算問題本身。

| | RAG | CAG |
|---|---|---|
| 提問時做什麼 | 檢索 → 挑資料 → 生成 | 直接生成（知識已在上下文） |
| 會不會漏抓資料 | 會，檢索沒抓到就答不出來 | 不會，整個知識庫都在 |
| 知識庫大小 | 幾乎不限 | 要塞得進上下文（本專案預設 10 萬 tokens） |
| 知識更新 | 增量加入索引 | 要重新組前綴，KV cache 也要重算 |
| 適合 | 大型、常變動的文件庫 | 小而穩定的手冊、FAQ、規章 |

參考論文：[Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks](https://arxiv.org/abs/2412.15605)

## 本專案的三層快取

| 層級 | 做法 | 指令 |
|---|---|---|
| 答案快取 | 用嵌入 NIM 比對問題語意，夠像就直接回答，不呼叫 LLM | `--cache` |
| KV cache（前綴快取） | 知識前綴固定不變，本機 NIM 開啟 KV cache reuse 就會命中 | 自動 |
| 知識前綴檔 | `load` 時把文件組好存成 `cache/knowledge.txt` | `load` |

## 快速開始（雲端 API，不需 GPU）

1. 到 https://build.nvidia.com 登入，按 **Get API Key** 取得 `nvapi-` 開頭的金鑰。
2. 安裝並設定：

```bash
cd cag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # 把 NVIDIA_API_KEY 填進去
```

3. 把你的 `.txt` 文件放進 `data/`，然後：

```bash
python cag.py load data/                          # 組裝知識前綴，檢查塞不塞得進上下文
python cag.py ask "特休要提前幾天申請？"
python cag.py ask "VPN 連不上怎麼辦？" --cache     # 第二次問類似問題會直接命中答案快取
python cag.py chat                                # 多輪對話
python cag.py bench "試用期可以遠端嗎？" -n 3      # 量測首字延遲
```

註：雲端 API 不保證會重複使用你的 KV cache，所以 `bench` 在雲端上不一定看得到加速，換成本機 NIM 才看得出差別。每次提問都會送出整個知識庫，比 RAG 花更多 tokens。

## 換成本機 Docker NIM（真正用到 KV cache）

程式碼不用改，只要在 `.env` 填上 `LLM_BASE_URL`（例如 `http://localhost:8000/v1`）。啟動 NIM 容器時加上 `-e NIM_ENABLE_KV_CACHE_REUSE=1`，NIM 就會重複使用相同前綴的 KV cache，`bench` 第二次起的首字延遲應該會明顯下降。說明見 [NVIDIA NIM：KV Cache Reuse](https://docs.nvidia.com/nim/large-language-models/1.13.0/kv-cache-reuse.html)。

## 系統架構

```mermaid
flowchart LR
    User["使用者 CLI"] --> App["cag.py"]
    App <--> Store[("本機 cache/<br/>知識前綴 + 答案快取")]
    App --> NIM["NVIDIA NIM<br/>LLM（長上下文）/ 嵌入"]
    NIM -.- KV{{"KV cache<br/>重複使用知識前綴"}}
```

更完整的架構圖、載入流程、提問流程與 RAG 對照請看 [docs/architecture.md](docs/architecture.md)。

## 提問流程

```mermaid
flowchart LR
    Q["問題"] --> C{"答案快取命中？"}
    C -- "是" --> A["直接回答"]
    C -- "否" --> P["固定知識前綴 + 問題"]
    P --> L["LLM NIM 生成<br/>前綴 KV cache 命中"]
    L --> B["答案 + 出處文件"]
```

降低幻覺的設計：系統提示要求只依據知識前綴回答、標註出處文件，資料中沒有就明說。知識內容一變，`load` 會自動清空舊的答案快取。
