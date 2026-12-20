"""KAG 建構器：把文件變成「圖譜 + 原文」互相索引的知識庫。

三個步驟（對應 KAG 論文的 KAG-Builder）：
  1. 依綱要抽取（schema-constrained extraction）：LLM 從每段文字抽出
     帶類型與屬性的實體，以及實體之間的關係
  2. 知識對齊（knowledge alignment）：用嵌入 NIM 比對實體名稱，
     同類型且語意幾乎相同的實體合併成一個（例如「星河科技」與「星河科技公司」）
  3. 互索引（mutual indexing）：每個實體記得它出現在哪些段落，
     每個段落也記得它提到哪些實體，檢索時可以在圖與原文之間來回跳
"""

import json
import re

import networkx as nx
import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# 知識綱要：限制 LLM 只能抽這些類型，圖譜才不會長得亂七八糟
SCHEMA = {
    "公司": ["成立年份", "總部", "員工數"],
    "人物": ["職稱", "出生年份"],
    "產品": ["發布年份", "價格", "類別"],
    "部門": ["人數"],
    "地點": [],
    "事件": ["年份", "金額"],
}

EXTRACT_PROMPT = ChatPromptTemplate.from_template(
    "你是知識抽取器。依照綱要從文字抽取實體與關係，只輸出 JSON：\n"
    '{{"entities": [{{"name": "實體名", "type": "類型", "desc": "一句話描述", "attrs": {{"屬性": "值"}}}}], '
    '"relations": [["主體", "關係", "客體"]]}}\n'
    "規則：type 只能是 {types}；各類型可用的屬性：{schema}。"
    "數字屬性只填數字與單位。關係的主體與客體必須是 entities 裡的名稱。不要輸出其他文字。\n\n"
    "文字：\n{text}"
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


def extract(chunks: list[Document], llm) -> list[dict]:
    chain = EXTRACT_PROMPT | llm | StrOutputParser()
    results = []
    for i, chunk in enumerate(chunks):
        data = parse_json_obj(chain.invoke({
            "text": chunk.page_content,
            "types": "、".join(SCHEMA),
            "schema": json.dumps(SCHEMA, ensure_ascii=False),
        }))
        ents = [e for e in data.get("entities", [])
                if isinstance(e, dict) and isinstance(e.get("name"), str) and e.get("type") in SCHEMA]
        rels = [r for r in data.get("relations", [])
                if isinstance(r, list) and len(r) == 3 and all(isinstance(x, str) for x in r)]
        results.append({"entities": ents, "relations": rels})
        print(f"  段落 {i + 1}/{len(chunks)}：{len(ents)} 個實體、{len(rels)} 條關係")
    return results


def align(names_types: list[tuple[str, str]], embedder, threshold: float) -> dict[str, str]:
    """回傳 {原名稱: 標準名稱}。同類型、向量相似度 ≥ threshold 的實體合併，保留最短的名稱。"""
    unique = sorted(set(names_types))
    if not unique:
        return {}
    vecs = np.asarray(embedder.embed_documents([n for n, _ in unique]), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9

    parent = list(range(len(unique)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sims = vecs @ vecs.T
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if unique[i][1] == unique[j][1] and sims[i, j] >= threshold:
                parent[find(j)] = find(i)

    groups: dict[int, list[str]] = {}
    for i, (name, _) in enumerate(unique):
        groups.setdefault(find(i), []).append(name)
    mapping = {}
    for members in groups.values():
        canonical = min(members, key=len)
        for m in members:
            mapping[m] = canonical
    return mapping


def build_graph(chunks: list[Document], llm, embedder, threshold: float = 0.9) -> nx.MultiDiGraph:
    extracted = extract(chunks, llm)

    names_types = [(e["name"].strip(), e["type"]) for r in extracted for e in r["entities"]]
    mapping = align(names_types, embedder, threshold)
    merged = sum(1 for k, v in mapping.items() if k != v)
    print(f"知識對齊：合併了 {merged} 個重複實體")

    graph = nx.MultiDiGraph()
    for i, result in enumerate(extracted):
        chunk_entities = set()
        for e in result["entities"]:
            name = mapping.get(e["name"].strip(), e["name"].strip())
            if name not in graph:
                graph.add_node(name, type=e["type"], desc=e.get("desc", ""), attrs={}, chunks=set(), aliases=set())
            node = graph.nodes[name]
            node["aliases"].add(e["name"].strip())
            node["chunks"].add(i)  # 互索引：實體 → 段落
            for k, v in (e.get("attrs") or {}).items():
                if v not in (None, ""):
                    node["attrs"][str(k)] = str(v)
            chunk_entities.add(name)
        for head, rel, tail in result["relations"]:
            head, tail = mapping.get(head.strip(), head.strip()), mapping.get(tail.strip(), tail.strip())
            if head in graph and tail in graph:
                graph.add_edge(head, tail, relation=rel.strip(), chunk=i)
        chunks[i].metadata["entities"] = sorted(chunk_entities)  # 互索引：段落 → 實體

    print(f"圖譜：{graph.number_of_nodes()} 個實體、{graph.number_of_edges()} 條關係")
    return graph


def node_facts(graph: nx.MultiDiGraph, name: str) -> list[str]:
    """把一個實體的類型、屬性與所有關係轉成文字事實。"""
    node = graph.nodes[name]
    facts = [f"{name}（{node['type']}）：{node['desc']}"] if node.get("desc") else [f"{name}（{node['type']}）"]
    facts += [f"{name} 的{k}：{v}" for k, v in node["attrs"].items()]
    facts += [f"{name} —{d['relation']}→ {v}" for _, v, d in graph.out_edges(name, data=True)]
    facts += [f"{u} —{d['relation']}→ {name}" for u, _, d in graph.in_edges(name, data=True)]
    return facts
