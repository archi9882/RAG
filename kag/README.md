# NVIDIA NIM KAG 入門專案

用 NVIDIA NIM 微服務實作 **KAG（知識增強生成，Knowledge Augmented Generation）**。和 [RAG 專案](../README.md) 用同一套 NIM 與設定方式，可以直接對照。

## KAG 是什麼

RAG 靠「找相似的段落」回答，遇到這幾種問題容易出錯：要串好幾個事實的**多跳推理**、要**算數字**、要**精確事實**的專業問答。KAG 是螞蟻集團 [OpenSPG](https://github.com/OpenSPG/KAG) 提出的框架，做法是：

1. **建構時**把文件變成「知識圖譜 + 原文」互相索引的知識庫
2. **提問時**先把問題拆成一串邏輯步驟（邏輯形式），每一步到圖譜查精確事實、到原文找證據，數字計算交給程式
3. 最後才讓 LLM 根據推理結果組織答案

參考論文：[KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731)

| | RAG | GraphRAG | KAG |
|---|---|---|---|
| 知識形式 | 文字段落 | 段落 + 自由抽取的關係 | 依綱要抽取的實體、屬性、關係，與原文互索引 |
| 實體重複 | 不處理 | 不處理 | 知識對齊，合併同義實體 |
| 提問方式 | 一次檢索 | 找圖上鄰居 | 拆成邏輯步驟，逐步查詢 |
| 數字計算 | LLM 自己算 | LLM 自己算 | 交給 Python 計算 |
| 適合 | 一般問答 | 關係型問題 | 多跳推理、計算、專業領域 |

## 本專案對應 KAG 的模組

| KAG 論文 | 本專案 | 做法 |
|---|---|---|
| 依綱要抽取 | `kag_builder.py` `SCHEMA` | LLM 只能抽公司、人物、產品等指定類型與屬性 |
| 知識對齊 | `kag_builder.py` `align()` | 嵌入 NIM 比對同類型實體名稱，相似度 ≥ 0.9 就合併 |
| 互索引 | `kag_builder.py` `build_graph()` | 實體記得出現在哪些段落，段落也記得提到哪些實體 |
| 邏輯形式規劃 | `kag_solver.py` `plan()` | 把問題拆成 retrieve、math、deduce 步驟 |
| 混合推理 | `kag_solver.py` `retrieve()` | 先走圖譜，再帶出原文，圖上找不到就改用向量檢索 |

## 快速開始（雲端 API，不需 GPU）

1. 到 https://build.nvidia.com 登入，按 **Get API Key** 取得 `nvapi-` 開頭的金鑰。
2. 安裝並設定：

```bash
cd kag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # 把 NVIDIA_API_KEY 填進去
```

3. 把你的 `.txt` 文件放進 `data/`，然後：

```bash
python kag.py build data/                                   # 抽取、對齊、互索引
python kag.py inspect 星河科技                               # 看某個實體在圖譜上的事實
python kag.py ask "星河科技成立時，執行長幾歲？" --plan-only   # 只看拆出來的邏輯步驟
python kag.py ask "星河科技成立時，執行長幾歲？"
python kag.py ask "銀河推論平台比繁星 AI 閘道器晚幾年發布？" --rerank
```

`data/` 附的範例資料是虛構的公司資料，專門設計成要串兩三個事實、再做一次計算才答得出來，方便看出 KAG 和 RAG 的差別。換成你自己的領域時，記得改 `kag_builder.py` 裡的 `SCHEMA`。

註：建構時每段文字呼叫一次 LLM，提問時每個邏輯步驟也會呼叫一次，比 RAG 花更多雲端額度。

## 換成本機 Docker NIM

程式碼不用改，只要在 `.env` 填上 `LLM_BASE_URL` 等網址（例如 `http://localhost:8000/v1`），就會改連本機的 NIM 容器。

## 系統架構

```mermaid
flowchart LR
    User["使用者 CLI"] --> App["kag.py<br/>kag_builder.py<br/>kag_solver.py"]
    App <--> Store[("本機 index/<br/>圖譜 + 段落互索引 + FAISS")]
    App --> NIM["NVIDIA NIM<br/>LLM / 嵌入 / 重排序"]
    NIM -.- Cloud{{"雲端 API 或本機 Docker"}}
```

更完整的架構圖、建構流程、求解流程與範例推理請看 [docs/architecture.md](docs/architecture.md)。

## 提問流程

```mermaid
flowchart LR
    Q["問題"] --> P["邏輯形式規劃<br/>拆成 retrieve / math / deduce"]
    P --> E["逐步執行<br/>圖譜事實 + 原文證據 + 程式計算"]
    E --> L["LLM NIM 生成"]
    L --> A["答案 + 推理過程 + 參考資料"]
```

降低幻覺的設計：事實來自圖譜與原文而不是 LLM 的記憶，數字由程式計算，每一步找不到資料就標示「資料中沒有」，最終答案要求標註引用。
