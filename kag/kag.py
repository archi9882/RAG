"""用 NVIDIA NIM 微服務實作 KAG（知識增強生成，Knowledge Augmented Generation）的入門專案。

KAG 針對 RAG 的弱點：多跳推理、數字計算、需要精確事實的專業問答。
做法是把文件建成「知識圖譜 + 原文」互相索引的知識庫，提問時先把問題拆成邏輯步驟，
每一步到圖譜查精確事實、到原文找證據，計算交給程式，最後才讓 LLM 組織答案。

  kag_builder.py  建構器：依綱要抽取 → 知識對齊 → 互索引
  kag_solver.py   求解器：邏輯形式規劃 → 混合推理執行 → 生成

用法：
  python kag.py build data/                         # 建立知識庫（每段文字呼叫一次 LLM）
  python kag.py ask "星河科技成立時，執行長幾歲？"
  python kag.py ask "..." --plan-only               # 只看拆解出來的邏輯步驟
  python kag.py inspect 星河科技                    # 看某個實體在圖譜上的事實
"""

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings, NVIDIARerank
from langchain_text_splitters import RecursiveCharacterTextSplitter

from kag_builder import build_graph, node_facts
from kag_solver import Solver, answer_chain, cosine_top, format_steps

load_dotenv()

INDEX_DIR = Path("index")
TOP_K = 6
ALIGN_THRESHOLD = float(os.getenv("ALIGN_THRESHOLD", "0.9"))
LINK_THRESHOLD = float(os.getenv("LINK_THRESHOLD", "0.75"))


def _nim_kwargs(model_env: str, url_env: str) -> dict:
    """雲端 API 只需 model；本機 NIM 再加 base_url。"""
    kwargs = {"model": os.environ[model_env]}
    if os.getenv(url_env):
        kwargs["base_url"] = os.environ[url_env]
    return kwargs


def llm() -> ChatNVIDIA:
    return ChatNVIDIA(**_nim_kwargs("LLM_MODEL", "LLM_BASE_URL"), temperature=0.1, max_tokens=1024)


def embedder() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(**_nim_kwargs("EMBED_MODEL", "EMBED_BASE_URL"), truncate="END")


def reranker(top_n: int) -> NVIDIARerank:
    return NVIDIARerank(**_nim_kwargs("RERANK_MODEL", "RERANK_BASE_URL"), top_n=top_n)


# ---------- 建立知識庫 ----------

def build(path: str) -> None:
    docs = DirectoryLoader(
        path, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    ).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=40, separators=["\n\n", "\n", "。", "，", " ", ""]
    ).split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    print(f"載入 {len(docs)} 份文件，切成 {len(chunks)} 段")

    emb = embedder()
    graph = build_graph(chunks, llm(), emb, ALIGN_THRESHOLD)

    INDEX_DIR.mkdir(exist_ok=True)
    FAISS.from_documents(chunks, emb).save_local(str(INDEX_DIR / "faiss"))
    names = list(graph.nodes)
    vecs = np.asarray(emb.embed_documents(names), dtype=np.float32) if names else np.zeros((0, 1), np.float32)
    if names:
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    with open(INDEX_DIR / "kb.pkl", "wb") as f:
        pickle.dump({"graph": graph, "chunks": chunks, "entity_names": names, "entity_vecs": vecs}, f)
    print(f"知識庫已存到 {INDEX_DIR}/")


# ---------- 知識庫（給求解器用） ----------

class KnowledgeBase:
    def __init__(self, index_dir: Path = INDEX_DIR):
        path = index_dir / "kb.pkl"
        if not path.exists():
            raise SystemExit("找不到知識庫，請先執行：python kag.py build data/")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.graph, self.chunks = data["graph"], data["chunks"]
        self.entity_names, self.entity_vecs = data["entity_names"], data["entity_vecs"]
        self.emb = embedder()
        self.store = FAISS.load_local(str(index_dir / "faiss"), self.emb, allow_dangerous_deserialization=True)

    def link_entities(self, text: str) -> list[str]:
        """實體連結：先比對名稱與別名，沒有再用向量相似度找最像的實體。"""
        text = (text or "").strip()
        if not text:
            return []
        hits = [n for n, d in self.graph.nodes(data=True)
                if any(a and (a in text or text in a) for a in d.get("aliases", {n}) | {n})]
        if hits:
            return sorted(hits, key=len, reverse=True)[:3]
        return cosine_top(self.emb.embed_query(text), self.entity_vecs, self.entity_names, LINK_THRESHOLD)

    def vector_search(self, query: str, k: int = 2):
        return self.store.similarity_search(query, k=k) if query else []


# ---------- 提問 ----------

def ask(question: str, rerank: bool, plan_only: bool) -> None:
    kb = KnowledgeBase()
    model = llm()
    solver = Solver(model, kb)
    if plan_only:
        for s in solver.plan(question):
            print(s)
        return

    steps, evidence = solver.solve(question)
    if rerank and evidence:
        evidence = reranker(TOP_K).compress_documents(evidence, question)
    evidence = evidence[:TOP_K]

    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(evidence, 1))
    print("\n--- 答案 ---")
    for token in answer_chain(model).stream(
        {"steps": format_steps(steps), "context": context or "（無）", "question": question}
    ):
        print(token, end="", flush=True)
    print("\n\n--- 參考資料 ---")
    for i, d in enumerate(evidence, 1):
        print(f"[{i}] {d.metadata.get('source', '?')}: {d.page_content[:60]}...")


def inspect(name: str) -> None:
    kb = KnowledgeBase()
    nodes = kb.link_entities(name)
    if not nodes:
        print("圖譜中找不到這個實體")
    for n in nodes:
        print("\n".join(node_facts(kb.graph, n)))
        ids = sorted(kb.graph.nodes[n]["chunks"])
        print(f"  出現在段落：{ids}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="NVIDIA NIM KAG")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="建立知識庫（抽取、對齊、互索引）")
    p_build.add_argument("path")
    p_ask = sub.add_parser("ask", help="提問")
    p_ask.add_argument("question")
    p_ask.add_argument("--rerank", action="store_true", help="用 NeMo Retriever 重排序證據段落")
    p_ask.add_argument("--plan-only", action="store_true", help="只輸出邏輯形式步驟")
    p_ins = sub.add_parser("inspect", help="查看實體的圖譜事實")
    p_ins.add_argument("name")
    args = p.parse_args()

    if args.cmd == "build":
        build(args.path)
    elif args.cmd == "ask":
        ask(args.question, args.rerank, args.plan_only)
    else:
        inspect(args.name)


if __name__ == "__main__":
    main()
