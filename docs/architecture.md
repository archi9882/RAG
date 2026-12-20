# 系統架構與流程圖

以下圖表使用 Mermaid，GitHub 會直接渲染。

## 1. 系統架構圖

```mermaid
flowchart LR
    User["使用者 CLI<br/>python rag.py"]

    subgraph App["本專案 Python 程式"]
        RAG["rag.py<br/>主流程與檢索模式"]
        GR["graph_rag.py<br/>GraphRAG"]
        AG["agent_rag.py<br/>Agentic RAG"]
    end

    subgraph Store["本機儲存 index/"]
        FAISS[("FAISS 向量庫")]
        CH[("chunks.pkl<br/>文字段落，供 BM25 用")]
        KG[("graph.pkl<br/>知識圖譜")]
    end

    subgraph NIM["NVIDIA NIM 微服務"]
        LLM["LLM NIM<br/>llama-3.3-70b-instruct"]
        EMB["嵌入 NIM<br/>llama-3.2-nv-embedqa-1b-v2"]
        RR["重排序 NIM<br/>llama-3.2-nv-rerankqa-1b-v2"]
    end

    Data["data/*.txt<br/>原始文件"]

    User --> RAG
    RAG --> GR
    RAG --> AG
    Data --> RAG
    RAG <--> FAISS
    RAG <--> CH
    GR <--> KG
    RAG -- "向量化" --> EMB
    RAG -- "重排序" --> RR
    RAG -- "生成答案" --> LLM
    GR -- "抽取三元組" --> LLM
    AG -- "路由與評估" --> LLM

    Cloud{{"預設：build.nvidia.com 雲端 API<br/>可改成本機 Docker NIM"}}
    NIM -.- Cloud
```

## 2. 建立索引流程

```mermaid
flowchart TD
    A["data/*.txt"] --> B["切段<br/>500 字，重疊 50"]
    B --> C["嵌入 NIM 轉成向量"]
    C --> D[("存入 FAISS")]
    B --> E[("存成 chunks.pkl")]
    E --> F{"要用 graph 或 agent 模式？"}
    F -- "是" --> G["build-graph<br/>LLM 抽取 主體 關係 客體"]
    G --> H[("存成 graph.pkl")]
    F -- "否" --> I["完成"]
    D --> I
    H --> I
```

## 3. 提問流程

```mermaid
flowchart TD
    Q["使用者問題"] --> M{"--mode"}

    M -- "vector" --> V["向量相似度檢索"]
    M -- "hybrid" --> HY["BM25 檢索 + 向量檢索<br/>RRF 融合排序"]
    M -- "hyde" --> HD["LLM 寫假想答案<br/>用答案向量檢索"]
    M -- "graph" --> GP["LLM 抽取問題實體<br/>找圖上鄰居關係<br/>與向量結果融合"]
    M -- "agent" --> AGT["代理迴圈，見下一張圖"]

    V --> RK
    HY --> RK
    HD --> RK
    GP --> RK
    AGT --> RK

    RK{"--rerank？"}
    RK -- "是" --> RN["重排序 NIM<br/>取前 4 段"]
    RK -- "否" --> TOP["取前 4 段"]
    RN --> P
    TOP --> P

    P["組合提示詞<br/>只依據資料回答並標註 [1] [2]"] --> L["LLM NIM 串流生成"]
    L --> OUT["答案 + 參考資料"]
```

## 4. 代理式 RAG 迴圈

```mermaid
flowchart TD
    S["問題"] --> R{"路由<br/>需要查資料嗎？"}
    R -- "不需要" --> D["LLM 直接回答"]
    R -- "需要" --> PK["選檢索方式與查詢<br/>vector hybrid hyde graph"]
    PK --> RT["執行檢索，累積資料"]
    RT --> GD{"評估<br/>資料足夠嗎？"}
    GD -- "足夠" --> ANS["根據資料生成答案"]
    GD -- "不足，且未達 3 輪" --> RW["改寫查詢<br/>換檢索方式"]
    RW --> RT
    GD -- "不足，已達 3 輪" --> ANS
```
