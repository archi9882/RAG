"""圖譜檢索增強生成（GraphRAG）。

建圖：讓 LLM NIM 從每段文字抽取 (實體, 關係, 實體) 三元組，存成 networkx 圖。
檢索：從問題抽出實體 → 對應到圖上的節點 → 取 N 跳內的關係與來源段落，
      再和向量檢索結果合併。

用法：
  python rag.py build-graph             # 需先 ingest
  python rag.py ask "..." --mode graph
"""

import json
import pickle
import re

import networkx as nx
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

GRAPH_FILE = "graph.pkl"

EXTRACT_PROMPT = ChatPromptTemplate.from_template(
    "從下列文字抽取知識三元組。只輸出 JSON 陣列，每個元素是 [主體, 關係, 客體]，"
    "實體用簡短名詞，最多 15 個。不要輸出其他文字。\n\n文字：\n{text}"
)

ENTITY_PROMPT = ChatPromptTemplate.from_template(
    "列出下列問題中提到的關鍵實體（名詞、專有名詞）。只輸出 JSON 字串陣列。\n問題：{q}"
)


def parse_json_list(text: str) -> list:
    """從 LLM 回覆中找出第一個 JSON 陣列；解析失敗就回傳空陣列。"""
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def build_graph(chunks: list[Document], llm, index_dir) -> nx.MultiDiGraph:
    chain = EXTRACT_PROMPT | llm | StrOutputParser()
    graph = nx.MultiDiGraph()
    for i, chunk in enumerate(chunks):
        triples = parse_json_list(chain.invoke({"text": chunk.page_content}))
        for t in triples:
            if not (isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) for x in t)):
                continue
            head, rel, tail = (x.strip() for x in t)
            for node in (head, tail):
                graph.add_node(node)
                graph.nodes[node].setdefault("chunks", set()).add(i)
            graph.add_edge(head, tail, relation=rel, chunk=i)
        print(f"  段落 {i + 1}/{len(chunks)}：{len(triples)} 個三元組")
    with open(index_dir / GRAPH_FILE, "wb") as f:
        pickle.dump(graph, f)
    print(f"圖譜：{graph.number_of_nodes()} 個實體、{graph.number_of_edges()} 條關係")
    return graph


def load_graph(index_dir) -> nx.MultiDiGraph:
    path = index_dir / GRAPH_FILE
    if not path.exists():
        raise SystemExit("找不到圖譜，請先執行：python rag.py build-graph")
    with open(path, "rb") as f:
        return pickle.load(f)


def match_nodes(graph: nx.MultiDiGraph, entities: list[str]) -> set[str]:
    """實體名稱與圖節點互相包含就算對到（簡單的模糊比對）。"""
    hits = set()
    for ent in entities:
        ent_l = ent.lower()
        for node in graph.nodes:
            node_l = node.lower()
            if ent_l and (ent_l in node_l or node_l in ent_l):
                hits.add(node)
    return hits


def graph_retrieve(question: str, llm, graph, chunks, hops: int = 1, max_facts: int = 30) -> list[Document]:
    entities = parse_json_list((ENTITY_PROMPT | llm | StrOutputParser()).invoke({"q": question}))
    seeds = match_nodes(graph, [e for e in entities if isinstance(e, str)])
    if not seeds:
        return []

    undirected = graph.to_undirected(as_view=True)
    nearby = set(seeds)
    for seed in seeds:
        nearby |= set(nx.single_source_shortest_path_length(undirected, seed, cutoff=hops))

    facts, chunk_ids = [], set()
    for u, v, data in graph.edges(data=True):
        if u in nearby and v in nearby:
            facts.append(f"{u} —{data['relation']}→ {v}")
            chunk_ids.add(data["chunk"])
    facts = facts[:max_facts]

    docs = [Document(page_content="知識圖譜關係：\n" + "\n".join(facts), metadata={"source": "knowledge-graph"})]
    docs += [chunks[i] for i in sorted(chunk_ids)]
    return docs
