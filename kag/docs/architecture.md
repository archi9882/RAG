# KAG 系統架構與流程圖

以下圖表使用 Mermaid，GitHub 會直接渲染。

## 1. 系統架構圖

```mermaid
flowchart LR
    User["使用者 CLI<br/>python kag.py"]

    subgraph App["本專案 Python 程式"]
        KAG["kag.py<br/>主流程與知識庫"]
        KB["kag_builder.py<br/>KAG-Builder"]
        KS["kag_solver.py<br/>KAG-Solver"]
    end

    subgraph Store["本機儲存 index/"]
        G[("kb.pkl<br/>知識圖譜、段落<br/>實體向量")]
        FAISS[("FAISS<br/>段落向量庫")]
    end

    subgraph NIM["NVIDIA NIM 微服務"]
        LLM["LLM NIM<br/>llama-3.3-70b-instruct"]
        EMB["嵌入 NIM<br/>llama-3.2-nv-embedqa-1b-v2"]
        RR["重排序 NIM<br/>llama-3.2-nv-rerankqa-1b-v2"]
    end

    Data["data/*.txt<br/>原始文件"]

    User --> KAG
    Data --> KAG
    KAG --> KB
    KAG --> KS
    KB --> G
    KAG <--> FAISS
    KS <--> G
    KB -- "依綱要抽取" --> LLM
    KB -- "知識對齊" --> EMB
    KS -- "規劃、子問題、生成" --> LLM
    KS -- "實體連結、向量檢索" --> EMB
    KAG -- "證據重排序" --> RR

    Cloud{{"預設：build.nvidia.com 雲端 API<br/>可改成本機 Docker NIM"}}
    NIM -.- Cloud
```

## 2. 建構流程（KAG-Builder）

```mermaid
flowchart TD
    A["data/*.txt"] --> B["切段<br/>400 字，重疊 40"]
    B --> C["依綱要抽取<br/>LLM 抽出實體（類型、屬性）與關係"]
    C --> D["知識對齊<br/>嵌入同類型實體名稱<br/>相似度 ≥ 0.9 合併"]
    D --> E["建立圖譜<br/>屬性存在節點上，關係存成邊"]
    E --> F["互索引<br/>實體 → 段落、段落 → 實體"]
    B --> V[("段落存入 FAISS")]
    F --> S[("存成 kb.pkl")]
    E --> EV["實體名稱向量化<br/>供提問時連結實體"]
    EV --> S
```

## 3. 互索引：圖譜與原文怎麼互相指

```mermaid
flowchart LR
    subgraph Graph["知識圖譜"]
        E1["星河科技<br/>成立年份 2012"]
        E2["林志明<br/>出生年份 1978"]
        E2 -- "擔任執行長" --> E1
    end
    subgraph Chunks["原文段落"]
        C0["段落 0<br/>星河科技成立於 2012 年…"]
        C1["段落 1<br/>林志明出生於 1978 年…"]
    end
    E1 -. "出現在" .-> C0
    E2 -. "出現在" .-> C0
    E2 -. "出現在" .-> C1
```

查詢時從實體出發可以拿到精確屬性，再沿著虛線帶出原文當證據；抽取時漏掉的細節，原文裡還找得到。

## 4. 求解流程（KAG-Solver）

```mermaid
flowchart TD
    Q["使用者問題"] --> PL["邏輯形式規劃<br/>LLM 拆成步驟 1…n"]
    PL --> LOOP{"下一個步驟的運算子"}

    LOOP -- "retrieve" --> FILL["把 {1} {2} 換成前面的答案"]
    FILL --> LINK{"實體連結<br/>名稱比對或向量相似"}
    LINK -- "連到實體" --> GF["取圖譜事實<br/>屬性 + 關係"]
    GF --> MI["互索引帶出原文段落"]
    LINK -- "連不到" --> VS["向量檢索段落"]
    MI --> SA["LLM 回答子問題"]
    VS --> SA

    LOOP -- "math" --> NUM["從前面的答案取出數字"]
    NUM --> CALC["Python 安全計算<br/>只允許四則運算"]

    LOOP -- "deduce" --> DED["LLM 依已知結果判斷"]

    SA --> MEM["記下這一步的答案"]
    CALC --> MEM
    DED --> MEM
    MEM --> MORE{"還有步驟？"}
    MORE -- "有" --> LOOP
    MORE -- "沒有" --> RK{"--rerank？"}
    RK -- "是" --> RN["重排序 NIM 排序證據"]
    RK -- "否" --> GEN
    RN --> GEN["LLM NIM 生成最終答案<br/>推理步驟 + 證據 + 引用"]
```

## 5. 範例：一個問題被拆成哪些步驟

問題：「星河科技成立時，執行長幾歲？」

```mermaid
flowchart LR
    S1["步驟 1 retrieve<br/>星河科技的執行長是誰？<br/>→ 林志明"]
    S2["步驟 2 retrieve<br/>{1} 哪一年出生？<br/>→ 1978"]
    S3["步驟 3 retrieve<br/>星河科技哪一年成立？<br/>→ 2012"]
    S4["步驟 4 math<br/>{3} − {2}<br/>→ 34"]
    S1 --> S2
    S2 --> S4
    S3 --> S4
    S4 --> A["答案：34 歲"]
```

一般 RAG 要剛好同時檢索到這三個事實，還要 LLM 自己心算；KAG 把每一步拆開查，計算交給程式，每一步答案都看得到，錯在哪一步也查得出來。
