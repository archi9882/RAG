"""用 NVIDIA NIM 微服務實作 CAG（快取增強生成，Cache-Augmented Generation）的入門專案。

CAG 的想法：知識庫不大時，乾脆不檢索。把全部文件一次放進 LLM 的長上下文，
做成「每次都一模一樣的前綴」，讓推論伺服器把這段前綴的 KV cache 存起來重複使用。
之後每個問題只需要計算問題本身，既省掉檢索步驟，也不會漏抓資料。

本專案示範三層快取（由近到遠）：
  1. 答案快取（--cache）：問過的類似問題直接回答，不呼叫 LLM（用嵌入 NIM 比對語意）
  2. KV cache / 前綴快取：知識前綴固定不變，本機 NIM 開啟 KV cache reuse 後會自動命中
  3. 知識前綴檔：load 時把文件組好存成 cache/knowledge.txt，之後不用重讀原始文件

用法：
  python cag.py load data/                 # 組裝知識前綴，檢查是否塞得進上下文
  python cag.py ask "請假要提前幾天申請？"   # 單次提問
  python cag.py ask "..." --cache          # 加上答案快取
  python cag.py chat                       # 多輪對話（前綴不變，只累加對話）
  python cag.py bench "..." -n 3           # 量測首字延遲，觀察前綴快取效果
  python cag.py clear-cache                # 清空答案快取
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings

load_dotenv()

CACHE_DIR = Path("cache")
KNOWLEDGE_FILE = CACHE_DIR / "knowledge.txt"
META_FILE = CACHE_DIR / "meta.json"
ANSWER_CACHE_FILE = CACHE_DIR / "answers.pkl"

# 上下文預算：llama-3.3-70b-instruct 支援 128K tokens，留空間給問題、對話與回答
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "100000"))
SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY", "0.92"))
CHAT_HISTORY_TURNS = 6


def _nim_kwargs(model_env: str, url_env: str) -> dict:
    """雲端 API 只需 model；本機 NIM 再加 base_url。"""
    kwargs = {"model": os.environ[model_env]}
    if os.getenv(url_env):
        kwargs["base_url"] = os.environ[url_env]
    return kwargs


def llm() -> ChatNVIDIA:
    return ChatNVIDIA(**_nim_kwargs("LLM_MODEL", "LLM_BASE_URL"), temperature=0.2, max_tokens=1024)


def embedder() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(**_nim_kwargs("EMBED_MODEL", "EMBED_BASE_URL"), truncate="END")


def estimate_tokens(text: str) -> int:
    """粗估 token 數：中文約 1 字 1 token，英文約 4 字元 1 token。保守起見取兩者較大值。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(len(text) // 4, cjk + (len(text) - cjk) // 4)


# ---------- 1. 組裝知識前綴 ----------

def load(path: str) -> None:
    files = sorted(Path(path).glob("**/*.txt"))
    if not files:
        raise SystemExit(f"{path} 底下找不到 .txt 文件")
    parts = [f"<document id=\"{i}\" source=\"{f.name}\">\n{f.read_text(encoding='utf-8').strip()}\n</document>"
             for i, f in enumerate(files, 1)]
    knowledge = "\n\n".join(parts)
    tokens = estimate_tokens(knowledge)
    print(f"載入 {len(files)} 份文件，約 {tokens:,} tokens（上限 {MAX_CONTEXT_TOKENS:,}）")
    if tokens > MAX_CONTEXT_TOKENS:
        raise SystemExit("知識庫太大，塞不進上下文。CAG 適合小而穩定的知識庫；這種規模請改用 RAG。")

    CACHE_DIR.mkdir(exist_ok=True)
    KNOWLEDGE_FILE.write_text(knowledge, encoding="utf-8")
    digest = hashlib.sha256(knowledge.encode()).hexdigest()[:16]
    old = json.loads(META_FILE.read_text()) if META_FILE.exists() else {}
    if old.get("hash") != digest and ANSWER_CACHE_FILE.exists():
        ANSWER_CACHE_FILE.unlink()  # 知識變了，舊答案不能再用
        print("知識內容有變動，已清空答案快取")
    META_FILE.write_text(json.dumps({"hash": digest, "files": [f.name for f in files], "tokens": tokens},
                                    ensure_ascii=False, indent=2))
    print(f"知識前綴已存到 {KNOWLEDGE_FILE}（版本 {digest}）")


def load_knowledge() -> str:
    if not KNOWLEDGE_FILE.exists():
        raise SystemExit("找不到知識前綴，請先執行：python cag.py load data/")
    return KNOWLEDGE_FILE.read_text(encoding="utf-8")


# ---------- 2. 固定前綴的提示詞 ----------
# 關鍵：system 訊息（含全部知識）每次都一字不差，問題放在最後。
# 這樣推論伺服器看到的前綴完全相同，KV cache 才能重複使用。

SYSTEM_TEMPLATE = (
    "你是嚴謹的助理。下面<knowledge>是你唯一的資料來源，已經完整提供，不需要另外檢索。"
    "回答時在句尾標註出處文件編號，例如 [文件 1]。"
    "資料中沒有的內容就直接說「資料中沒有相關資訊」，不要編造。請用繁體中文回答。\n\n"
    "<knowledge>\n{knowledge}\n</knowledge>"
)


def build_messages(knowledge: str, question: str, history: list[tuple[str, str]] | None = None) -> list:
    messages = [("system", SYSTEM_TEMPLATE.format(knowledge=knowledge))]
    for q, a in (history or [])[-CHAT_HISTORY_TURNS:]:
        messages += [("user", q), ("assistant", a)]
    messages.append(("user", question))
    return messages


def generate(messages: list, echo: bool = True) -> tuple[str, float, float]:
    """串流生成，回傳 (答案, 首字延遲秒數, 總秒數)。"""
    start = time.perf_counter()
    first = None
    out = []
    for token in (llm() | StrOutputParser()).stream(messages):
        if first is None:
            first = time.perf_counter() - start
        out.append(token)
        if echo:
            print(token, end="", flush=True)
    if echo:
        print()
    return "".join(out), first or 0.0, time.perf_counter() - start


# ---------- 3. 答案快取（語意快取） ----------

class AnswerCache:
    """把 (問題向量, 答案) 存起來；新問題與舊問題的餘弦相似度夠高就直接回答。"""

    def __init__(self, path: Path = ANSWER_CACHE_FILE, threshold: float = SIMILARITY_THRESHOLD):
        self.path, self.threshold = path, threshold
        self.entries: list[dict] = pickle.loads(path.read_bytes()) if path.exists() else []
        self._emb = None

    @property
    def emb(self):
        if self._emb is None:
            self._emb = embedder()
        return self._emb

    def lookup(self, question: str) -> tuple[dict | None, np.ndarray]:
        vec = np.asarray(self.emb.embed_query(question), dtype=np.float32)
        vec /= np.linalg.norm(vec) or 1.0
        best, best_score = None, -1.0
        for e in self.entries:
            score = float(np.dot(vec, e["vector"]))
            if score > best_score:
                best, best_score = e, score
        if best is not None and best_score >= self.threshold:
            return {**best, "score": best_score}, vec
        return None, vec

    def add(self, question: str, vector: np.ndarray, answer: str) -> None:
        self.entries.append({"question": question, "vector": vector, "answer": answer})
        CACHE_DIR.mkdir(exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.entries))


# ---------- 指令 ----------

def ask(question: str, use_cache: bool) -> None:
    knowledge = load_knowledge()
    cache = AnswerCache() if use_cache else None
    if cache:
        hit, vec = cache.lookup(question)
        if hit:
            print(f"[答案快取命中] 相似度 {hit['score']:.3f}，原問題：{hit['question']}\n")
            print(hit["answer"])
            return
    answer, ttft, total = generate(build_messages(knowledge, question))
    print(f"\n--- 首字延遲 {ttft:.2f}s，總耗時 {total:.2f}s ---")
    if cache:
        cache.add(question, vec, answer)


def chat(use_cache: bool) -> None:
    knowledge = load_knowledge()
    cache = AnswerCache() if use_cache else None
    history: list[tuple[str, str]] = []
    print("多輪對話模式，輸入空白行或 exit 離開。知識前綴固定不變，只會累加對話。")
    while True:
        try:
            q = input("\n你：").strip()
        except EOFError:
            break
        if q in ("", "exit", "quit"):
            break
        if cache and not history:  # 只有第一句沒有上下文依賴，才適合用答案快取
            hit, vec = cache.lookup(q)
            if hit:
                print(f"助理（快取）：{hit['answer']}")
                history.append((q, hit["answer"]))
                continue
        print("助理：", end="")
        answer, _, _ = generate(build_messages(knowledge, q, history))
        if cache and not history:
            cache.add(q, vec, answer)
        history.append((q, answer))


def bench(question: str, n: int) -> None:
    """同一個前綴連問 n 次。本機 NIM 開了 KV cache reuse 時，第 2 次起首字延遲應明顯下降。"""
    knowledge = load_knowledge()
    print(f"知識前綴約 {estimate_tokens(knowledge):,} tokens，連問 {n} 次：")
    for i in range(1, n + 1):
        _, ttft, total = generate(build_messages(knowledge, question), echo=False)
        print(f"  第 {i} 次：首字延遲 {ttft:.2f}s，總耗時 {total:.2f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="NVIDIA NIM CAG")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_load = sub.add_parser("load", help="組裝知識前綴")
    p_load.add_argument("path")
    p_ask = sub.add_parser("ask", help="提問")
    p_ask.add_argument("question")
    p_ask.add_argument("--cache", action="store_true", help="使用答案快取")
    p_chat = sub.add_parser("chat", help="多輪對話")
    p_chat.add_argument("--cache", action="store_true", help="使用答案快取")
    p_bench = sub.add_parser("bench", help="量測首字延遲")
    p_bench.add_argument("question")
    p_bench.add_argument("-n", type=int, default=3)
    sub.add_parser("clear-cache", help="清空答案快取")
    args = p.parse_args()

    if args.cmd == "load":
        load(args.path)
    elif args.cmd == "ask":
        ask(args.question, args.cache)
    elif args.cmd == "chat":
        chat(args.cache)
    elif args.cmd == "bench":
        bench(args.question, args.n)
    else:
        ANSWER_CACHE_FILE.unlink(missing_ok=True)
        print("答案快取已清空")


if __name__ == "__main__":
    main()
