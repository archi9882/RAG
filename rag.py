"""用 NVIDIA NIM 微服務實作 RAG 的入門專案。

支援五種檢索模式（對應書中章節）：
  vector  向量檢索增強生成
  hybrid  混合檢索（BM25 + 向量，以 RRF 融合）
  hyde    假想性文件嵌入（HyDE）
  graph   圖譜檢索增強生成（GraphRAG，見 graph_rag.py）
  agent   代理檢索增強生成（Agentic RAG，見 agent_rag.py）
  每種模式都可加上 --rerank 使用 NeMo Retriever 重排序

用法：
  python rag.py ingest data/            # 建立向量索引
  python rag.py build-graph             # 建立知識圖譜（graph / agent 模式用）
  python rag.py ask "NIM 是什麼？" --mode hybrid --rerank
"""

import argparse
import os
import pickle
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings, NVIDIARerank
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

INDEX_DIR = Path("index")
TOP_K = 4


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


def reranker(top_n: int) -> NVIDIARerank:
    return NVIDIARerank(**_nim_kwargs("RERANK_MODEL", "RERANK_BASE_URL"), top_n=top_n)


# ---------- 建立索引 ----------

def ingest(path: str) -> None:
    docs = DirectoryLoader(
        path, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    ).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", "。", "，", " ", ""]
    ).split_documents(docs)
    print(f"載入 {len(docs)} 份文件，切成 {len(chunks)} 段")

    INDEX_DIR.mkdir(exist_ok=True)
    FAISS.from_documents(chunks, embedder()).save_local(str(INDEX_DIR / "faiss"))
    with open(INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"索引已存到 {INDEX_DIR}/")


# ---------- 檢索 ----------

def load_index():
    store = FAISS.load_local(
        str(INDEX_DIR / "faiss"), embedder(), allow_dangerous_deserialization=True
    )
    with open(INDEX_DIR / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return store, chunks


def rrf_fuse(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion：把多個排序結果合成一個。"""
    scores: dict[str, float] = {}
    by_text: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            scores[doc.page_content] = scores.get(doc.page_content, 0) + 1 / (k + rank + 1)
            by_text[doc.page_content] = doc
    return [by_text[t] for t in sorted(scores, key=scores.get, reverse=True)]


def hyde_query(question: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        "請針對下列問題寫一段約 100 字、像百科全書的回答。不確定也沒關係，盡量寫出可能的內容。\n問題：{q}"
    )
    return (prompt | llm() | StrOutputParser()).invoke({"q": question})


def retrieve(question: str, mode: str, rerank: bool) -> list[Document]:
    store, chunks = load_index()
    if mode == "agent":
        from agent_rag import agent_retrieve

        modes = ["vector", "hybrid", "hyde"] + (["graph"] if (INDEX_DIR / "graph.pkl").exists() else [])
        return agent_retrieve(
            question, llm(), lambda q, m: _retrieve_once(q, m, rerank, store, chunks), modes
        )
    return _retrieve_once(question, mode, rerank, store, chunks)


def _retrieve_once(question: str, mode: str, rerank: bool, store, chunks) -> list[Document]:
    fetch_k = TOP_K * 3 if rerank else TOP_K  # 要重排序就先多抓一些

    if mode == "vector":
        docs = store.similarity_search(question, k=fetch_k)
    elif mode == "hybrid":
        bm25 = BM25Retriever.from_documents(chunks, preprocess_func=list)  # 中文以字為單位
        bm25.k = fetch_k
        docs = rrf_fuse([store.similarity_search(question, k=fetch_k), bm25.invoke(question)])[:fetch_k]
    elif mode == "hyde":
        fake_answer = hyde_query(question)
        print(f"[HyDE 假想答案] {fake_answer[:120]}...\n")
        docs = store.similarity_search(fake_answer, k=fetch_k)
    elif mode == "graph":
        from graph_rag import graph_retrieve, load_graph

        graph_docs = graph_retrieve(question, llm(), load_graph(INDEX_DIR), chunks)
        # 圖譜關係摘要放第一個，其餘與向量結果融合
        facts = [d for d in graph_docs if d.metadata.get("source") == "knowledge-graph"]
        rest = rrf_fuse([graph_docs[len(facts):], store.similarity_search(question, k=fetch_k)])[:fetch_k]
        if rerank and rest:
            rest = reranker(TOP_K).compress_documents(rest, question)
        return facts + rest[:TOP_K]
    else:
        raise ValueError(f"未知模式：{mode}")

    if rerank and docs:
        docs = reranker(TOP_K).compress_documents(docs, question)  # 用原始問題重排
    return docs[:TOP_K]


# ---------- 生成 ----------

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是嚴謹的助理。只能根據<context>中的資料回答，並在句尾標註引用編號，例如 [1]。"
     "資料不足時直接說「資料中沒有相關資訊」，不要編造。請用繁體中文回答。"),
    ("user", "<context>\n{context}\n</context>\n\n問題：{question}"),
])


DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是友善的助理，請用繁體中文簡短回答。"),
    ("user", "{question}"),
])


def ask(question: str, mode: str, rerank: bool) -> None:
    docs = retrieve(question, mode, rerank)
    if mode == "agent" and not docs:
        for token in (DIRECT_PROMPT | llm() | StrOutputParser()).stream({"question": question}):
            print(token, end="", flush=True)
        print()
        return
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    chain = ANSWER_PROMPT | llm() | StrOutputParser()
    for token in chain.stream({"context": context, "question": question}):
        print(token, end="", flush=True)
    print("\n\n--- 參考資料 ---")
    for i, d in enumerate(docs, 1):
        print(f"[{i}] {d.metadata.get('source', '?')}: {d.page_content[:60]}...")


def main() -> None:
    p = argparse.ArgumentParser(description="NVIDIA NIM RAG")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="建立索引")
    p_ing.add_argument("path")
    sub.add_parser("build-graph", help="用 LLM 抽取實體關係，建立知識圖譜")
    p_ask = sub.add_parser("ask", help="提問")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=["vector", "hybrid", "hyde", "graph", "agent"], default="vector")
    p_ask.add_argument("--rerank", action="store_true", help="使用 NeMo Retriever 重排序")
    args = p.parse_args()

    if args.cmd == "ingest":
        ingest(args.path)
    elif args.cmd == "build-graph":
        from graph_rag import build_graph

        _, chunks = load_index()
        build_graph(chunks, llm(), INDEX_DIR)
    else:
        ask(args.question, args.mode, args.rerank)


if __name__ == "__main__":
    main()
