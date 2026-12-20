"""代理檢索增強生成（Agentic RAG）。

LLM 當代理人，自己決定每一步：
  1. 路由：判斷問題需不需要查資料、該用哪種檢索（vector / hybrid / hyde / graph）
  2. 檢索後評估：資料是否足以回答
  3. 不足就改寫問題、換檢索方式重試（最多 MAX_ROUNDS 輪）
  4. 最後根據累積的資料回答

用法：
  python rag.py ask "..." --mode agent
"""

import json
import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

MAX_ROUNDS = 3

ROUTE_PROMPT = ChatPromptTemplate.from_template(
    "你是 RAG 系統的路由器。判斷要怎麼處理使用者問題，只輸出 JSON：\n"
    '{{"action": "retrieve" 或 "direct", "mode": "vector"|"hybrid"|"hyde"|"graph", "query": "用來檢索的查詢"}}\n'
    "選擇原則：\n"
    "- direct：打招呼、閒聊、與知識庫無關的常識\n"
    "- hybrid：問題含專有名詞、型號、縮寫等需要精確字詞比對\n"
    "- graph：問題關於多個實體之間的關係、比較、因果\n"
    "- hyde：問題很短或很抽象\n"
    "- vector：其他一般語意問題\n"
    "可用的模式：{modes}\n\n問題：{q}"
)

GRADE_PROMPT = ChatPromptTemplate.from_template(
    "判斷下列資料是否足以回答問題。只輸出 JSON：\n"
    '{{"sufficient": true 或 false, "reason": "簡短理由", '
    '"next_mode": "vector"|"hybrid"|"hyde"|"graph", "next_query": "資料不足時，改寫後更好的檢索查詢"}}\n'
    "已用過的方式：{tried}\n\n問題：{q}\n\n資料：\n{context}"
)


def parse_json_obj(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def agent_retrieve(question: str, llm, retrieve_fn, available_modes: list[str], verbose: bool = True) -> list[Document]:
    """retrieve_fn(query, mode) -> list[Document]，由 rag.py 傳入。回傳空陣列代表不需查資料。"""
    to_str = StrOutputParser()
    log = print if verbose else (lambda *a, **k: None)

    route = parse_json_obj((ROUTE_PROMPT | llm | to_str).invoke({"q": question, "modes": available_modes}))
    if route.get("action") == "direct":
        log("[代理] 判斷不需查資料，直接回答")
        return []

    mode = route.get("mode") if route.get("mode") in available_modes else "hybrid"
    query = route.get("query") or question
    collected: dict[str, Document] = {}
    tried: list[str] = []

    for round_no in range(1, MAX_ROUNDS + 1):
        log(f"[代理] 第 {round_no} 輪：mode={mode}，query={query}")
        tried.append(f"{mode}:{query}")
        for d in retrieve_fn(query, mode):
            collected.setdefault(d.page_content, d)

        context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(collected.values(), 1))
        grade = parse_json_obj(
            (GRADE_PROMPT | llm | to_str).invoke({"q": question, "context": context or "（無）", "tried": tried})
        )
        if grade.get("sufficient") is True:
            log(f"[代理] 資料足夠：{grade.get('reason', '')}")
            break
        log(f"[代理] 資料不足：{grade.get('reason', '')}")
        next_mode = grade.get("next_mode")
        mode = next_mode if next_mode in available_modes else mode
        query = grade.get("next_query") or query

    return list(collected.values())
