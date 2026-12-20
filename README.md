# NVIDIA NIM RAG 入門專案

用 NVIDIA NIM 微服務（LLM、NeMo Retriever 嵌入與重排序）做檢索增強生成，對照《在 NVIDIA 微服務實現零幻覺的 LLM 與生成》書中的技術分章實作。

| 書中技術 | 本專案 | 狀態 |
|---|---|---|
| 向量檢索增強生成 | `--mode vector` | ✅ |
| 混合檢索增強生成 | `--mode hybrid`（BM25 + 向量，RRF 融合） | ✅ |
| 假想性文件嵌入（HyDE） | `--mode hyde` | ✅ |
| 重排序（NeMo Retriever） | 任何模式加 `--rerank` | ✅ |
| 圖譜檢索增強生成（GraphRAG） | `--mode graph`（LLM 抽取實體關係建圖，見 `graph_rag.py`） | ✅ |
| 代理檢索增強生成（Agentic RAG） | `--mode agent`（自動選檢索方式、評估、改寫重試，見 `agent_rag.py`） | ✅ |

## 同系列：CAG 與 KAG

| 專案 | 說明 | 適合 |
|---|---|---|
| [RAG](#nvidia-nim-rag-入門專案)（本頁） | 先檢索相關段落再生成，五種檢索模式 | 大型、常變動的文件庫 |
| [CAG](cag/README.md) | 不檢索，整個知識庫放進長上下文，重複使用 KV cache | 小而穩定的手冊、FAQ、規章 |
| [KAG](kag/README.md) | 知識圖譜與原文互索引，把問題拆成邏輯步驟推理 | 多跳推理、數字計算、專業領域 |

三個專案用同一套 NVIDIA NIM 與 `.env` 設定，各自在自己的資料夾執行。

互動教學網頁在 [`site/`](site/index.html)：用瀏覽器直接開 `site/index.html`，或在 repo 設定開啟 GitHub Pages。

## 快速開始（雲端 API，不需 GPU）

1. 到 https://build.nvidia.com 登入，按 **Get API Key** 取得 `nvapi-` 開頭的金鑰。
2. 安裝並設定：

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # 把 NVIDIA_API_KEY 填進去
```

3. 把你的 `.txt` 文件放進 `data/`，然後：

```bash
python rag.py ingest data/
python rag.py ask "NIM 是什麼？"
python rag.py ask "什麼是混合檢索？" --mode hybrid --rerank
python rag.py ask "HyDE 有什麼好處？" --mode hyde --rerank

# GraphRAG：先建圖（每段文字呼叫一次 LLM，文件多時會花一些時間和額度）
python rag.py build-graph
python rag.py ask "NIM 和 NeMo Retriever 有什麼關係？" --mode graph

# 代理式 RAG：LLM 自己決定用哪種檢索，資料不夠會改寫問題再查（最多 3 輪）
python rag.py ask "RAG 怎麼降低幻覺？" --mode agent --rerank
```

註：雲端 API 有免費額度與速率限制，GraphRAG 建圖和代理模式會用掉較多次呼叫。

## 換成本機 Docker NIM

程式碼不用改，只要在 `.env` 填上 `LLM_BASE_URL` 等網址（例如 `http://localhost:8000/v1`），就會改連本機的 NIM 容器。

## 系統架構

```mermaid
flowchart LR
    User["使用者 CLI"] --> App["rag.py<br/>graph_rag.py<br/>agent_rag.py"]
    App <--> Store[("本機索引 index/<br/>FAISS + BM25 + 圖譜")]
    App --> NIM["NVIDIA NIM<br/>LLM / 嵌入 / 重排序"]
    NIM -.- Cloud{{"雲端 API 或本機 Docker"}}
```

更完整的架構圖、建立索引流程、提問流程與代理迴圈請看 [docs/architecture.md](docs/architecture.md)。

## 提問流程

```mermaid
flowchart LR
    Q["問題"] --> M{"檢索模式<br/>vector hybrid hyde graph agent"}
    M --> RK{"重排序？"}
    RK --> P["組合提示詞<br/>只依據資料並標註引用"]
    P --> L["LLM NIM 生成"]
    L --> A["答案 + 參考資料"]
```

降低幻覺的設計：系統提示要求只依據檢索到的資料回答、標註引用編號，資料不足就明說。
