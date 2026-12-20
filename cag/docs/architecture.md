# CAG 系統架構與流程圖

以下圖表使用 Mermaid，GitHub 會直接渲染。

## 1. 系統架構圖

```mermaid
flowchart LR
    User["使用者 CLI<br/>python cag.py"]

    subgraph App["本專案 Python 程式"]
        CAG["cag.py<br/>載入、提問、對話、量測"]
        AC["AnswerCache<br/>語意答案快取"]
    end

    subgraph Store["本機儲存 cache/"]
        KN[("knowledge.txt<br/>組好的知識前綴")]
        META[("meta.json<br/>版本雜湊、token 數")]
        ANS[("answers.pkl<br/>問題向量 + 答案")]
    end

    subgraph NIM["NVIDIA NIM 微服務"]
        LLM["LLM NIM<br/>llama-3.3-70b-instruct<br/>128K 上下文"]
        KV[("KV cache<br/>知識前綴")]
        EMB["嵌入 NIM<br/>llama-3.2-nv-embedqa-1b-v2"]
    end

    Data["data/*.txt<br/>原始文件"]

    User --> CAG
    Data --> CAG
    CAG <--> KN
    CAG <--> META
    CAG --> AC
    AC <--> ANS
    AC -- "問題向量化" --> EMB
    CAG -- "知識前綴 + 問題" --> LLM
    LLM <--> KV

    Cloud{{"預設：build.nvidia.com 雲端 API<br/>本機 Docker NIM 加 NIM_ENABLE_KV_CACHE_REUSE=1"}}
    NIM -.- Cloud
```

## 2. 載入知識流程

```mermaid
flowchart TD
    A["data/*.txt"] --> B["每份文件包上<br/>document 標籤與編號"]
    B --> C["估算 token 數"]
    C --> D{"超過上限？"}
    D -- "是" --> E["停止<br/>建議改用 RAG"]
    D -- "否" --> F[("存成 knowledge.txt")]
    F --> G{"內容雜湊和上次不同？"}
    G -- "是" --> H["清空答案快取"]
    G -- "否" --> I["完成"]
    H --> I
```

## 3. 提問流程

```mermaid
flowchart TD
    Q["使用者問題"] --> CF{"--cache？"}
    CF -- "否" --> P
    CF -- "是" --> E["嵌入 NIM 把問題轉成向量"]
    E --> S{"和快取中問題的<br/>餘弦相似度 ≥ 0.92？"}
    S -- "是" --> HIT["直接回傳快取答案<br/>不呼叫 LLM"]
    S -- "否" --> P

    P["組合訊息<br/>system：固定知識前綴<br/>user：問題"] --> KV{"LLM NIM 檢查前綴<br/>KV cache 有沒有算過？"}
    KV -- "有（命中）" --> FAST["只計算問題部分"]
    KV -- "沒有" --> FULL["計算整段前綴<br/>並存入 KV cache"]
    FAST --> GEN["串流生成答案"]
    FULL --> GEN
    GEN --> OUT["答案 + 出處文件<br/>首字延遲、總耗時"]
    GEN -. "有開答案快取時" .-> SAVE[("寫入答案快取")]
```

## 4. 多輪對話：為什麼前綴要固定

```mermaid
flowchart LR
    subgraph T1["第 1 輪"]
        S1["知識前綴"] --> U1["問題 1"]
    end
    subgraph T2["第 2 輪"]
        S2["知識前綴"] --> H2["問題 1 + 回答 1"] --> U2["問題 2"]
    end
    subgraph T3["第 3 輪"]
        S3["知識前綴"] --> H3["前幾輪對話"] --> U3["問題 3"]
    end
    S1 -. "同一份 KV cache" .- S2
    S2 -. "同一份 KV cache" .- S3
```

知識前綴每一輪都一字不差地放在最前面，變動的部分（對話、問題）都接在後面。只要前綴有任何一個字不同，KV cache 就無法命中，所以時間戳記、使用者名稱這類會變的內容不能放進前綴。

## 5. RAG 與 CAG 對照

```mermaid
flowchart LR
    subgraph RAG["RAG：每次提問都檢索"]
        RQ["問題"] --> RR["檢索前 4 段"] --> RL["LLM 生成"]
    end
    subgraph CAG["CAG：知識預先載入"]
        CQ["問題"] --> CL["LLM 生成<br/>全部知識已在 KV cache"]
    end
```
