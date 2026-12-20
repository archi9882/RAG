# 互動教學網頁

RAG、CAG、KAG 三頁同款的互動教學，純 HTML/CSS/JS，不需建置。

- 本機：直接用瀏覽器開 `index.html`
- GitHub Pages：Settings → Pages → Source 選 `main` 分支、`/` 根目錄，網址是 `https://<帳號>.github.io/RAG/site/`

| 檔案 | 內容 |
|---|---|
| `index.html` | 總覽與選擇指南 |
| `rag.html` + `rag.js` | 檢索模擬：向量、混合（BM25 + RRF）、HyDE、重排序 |
| `cag.html` + `cag.js` | 上下文視窗、KV cache 命中與答案快取的延遲模擬 |
| `kag.html` + `kag.js` | 知識圖譜上的邏輯形式步驟推理、抽取／對齊／互索引示範 |
| `common.js` | 相似度、BM25、複製按鈕、測驗 |
| `style.css` | 共用樣式（支援深色模式） |

模擬器的分數與延遲是教學近似值，真正的結果請跑各資料夾裡的 Python 程式。
