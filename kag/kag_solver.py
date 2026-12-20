"""KAG 求解器：邏輯形式引導的混合推理（logical-form-guided hybrid reasoning）。

流程（對應 KAG 論文的 KAG-Solver）：
  1. 規劃：LLM 把問題拆成一串「邏輯形式」步驟，每步是一個運算子
       retrieve  查某個實體的某個屬性或關係
       math      用前面步驟的結果做計算（交給 Python 算，不讓 LLM 心算）
       deduce    依前面步驟的結果做判斷、比較
  2. 執行：retrieve 先走圖譜（實體連結 → 屬性與關係），再透過互索引帶出原文段落，
     圖上找不到時退回向量檢索；後面的步驟可以用 {1}、{2} 引用前面的答案
  3. 生成：把每一步的答案與證據交給 LLM，寫出有引用的最終答案
"""

import ast
import json
import operator
import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from kag_builder import node_facts

PLAN_PROMPT = ChatPromptTemplate.from_template(
    "你是 KAG 推理規劃器。把問題拆成邏輯形式步驟，只輸出 JSON 陣列，每個元素：\n"
    '{{"step": 編號, "op": "retrieve"|"math"|"deduce", "subject": "實體（retrieve 用）", '
    '"predicate": "要查的屬性或關係（retrieve 用）", "expr": "算式（math 用）", "question": "這一步的子問題"}}\n'
    "可以用 {{1}}、{{2}} 引用前面步驟的答案。數字計算一律用 math，不要自己心算。步驟越少越好，最多 6 步。\n"
    "知識庫中的實體類型：{types}\n\n"
    "範例：\n問題：星河科技的執行長幾歲時公司成立？\n"
    '[{{"step":1,"op":"retrieve","subject":"星河科技","predicate":"執行長","question":"星河科技的執行長是誰？"}},'
    '{{"step":2,"op":"retrieve","subject":"{{1}}","predicate":"出生年份","question":"{{1}}哪一年出生？"}},'
    '{{"step":3,"op":"retrieve","subject":"星河科技","predicate":"成立年份","question":"星河科技哪一年成立？"}},'
    '{{"step":4,"op":"math","expr":"{{3}} - {{2}}","question":"成立時執行長幾歲？"}}]\n\n'
    "問題：{q}"
)

STEP_PROMPT = ChatPromptTemplate.from_template(
    "根據下列知識圖譜事實與原文段落，回答子問題。只輸出 JSON："
    '{{"answer": "簡短答案（實體名或數值）", "found": true 或 false}}\n'
    "資料中沒有就 found 填 false，不要猜。\n\n子問題：{q}\n\n圖譜事實：\n{facts}\n\n原文段落：\n{chunks}"
)

MATH_PROMPT = ChatPromptTemplate.from_template(
    "把下列算式中的文字代換成數字，輸出只含數字與 + - * / ( ) 的算式。只輸出 JSON："
    '{{"expression": "算式"}}\n\n子問題：{q}\n算式：{expr}\n已知：{known}'
)

DEDUCE_PROMPT = ChatPromptTemplate.from_template(
    "根據已知結果回答判斷題，簡短說明理由。只輸出 JSON："
    '{{"answer": "結論", "reason": "理由"}}\n\n子問題：{q}\n已知：{known}'
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是嚴謹的助理。根據<steps>的推理步驟與<context>的資料回答，並在句尾標註引用編號，例如 [1]。"
     "推理步驟中找不到答案時直接說「資料中沒有相關資訊」，不要編造。請用繁體中文回答，先給結論再簡述推理過程。"),
    ("user", "<steps>\n{steps}\n</steps>\n\n<context>\n{context}\n</context>\n\n問題：{question}"),
])

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """只允許四則運算的安全計算，避免 eval 執行任意程式碼。"""
    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"不允許的算式：{expr}")
    return _ev(ast.parse(expr.replace(",", ""), mode="eval"))


def parse_json(text: str, kind: str):
    match = re.search(r"\[.*\]" if kind == "list" else r"\{.*\}", text, re.S)
    if not match:
        return [] if kind == "list" else {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return [] if kind == "list" else {}


def fill(text: str, answers: dict[int, str]) -> str:
    """把 {1}、{2} 換成前面步驟的答案。"""
    return re.sub(r"\{(\d+)\}", lambda m: answers.get(int(m.group(1)), m.group(0)), text or "")


class Solver:
    def __init__(self, llm, kb, verbose: bool = True):
        """kb 需提供 graph、chunks、link_entities(text)、vector_search(query, k)。"""
        self.llm, self.kb = llm, kb
        self.to_str = StrOutputParser()
        self.log = print if verbose else (lambda *a, **k: None)

    def _run(self, prompt, kind: str, **kwargs):
        return parse_json((prompt | self.llm | self.to_str).invoke(kwargs), kind)

    def plan(self, question: str) -> list[dict]:
        types = sorted({d.get("type", "") for _, d in self.kb.graph.nodes(data=True)})
        steps = self._run(PLAN_PROMPT, "list", q=question, types="、".join(types) or "（未知）")
        steps = [s for s in steps if isinstance(s, dict) and s.get("op") in ("retrieve", "math", "deduce")]
        if not steps:  # 規劃失敗就退回一步檢索
            steps = [{"step": 1, "op": "retrieve", "subject": question, "predicate": "", "question": question}]
        for i, s in enumerate(steps, 1):
            s["step"] = int(s.get("step") or i) if str(s.get("step", "")).isdigit() else i
        return steps

    def retrieve(self, step: dict, answers: dict[int, str]) -> tuple[str, list[Document]]:
        subject, question = fill(step.get("subject", ""), answers), fill(step.get("question", ""), answers)
        nodes = self.kb.link_entities(subject) or self.kb.link_entities(question)
        facts, chunk_ids = [], set()
        for n in nodes:
            facts += node_facts(self.kb.graph, n)
            chunk_ids |= set(sorted(self.kb.graph.nodes[n]["chunks"])[:3])  # 互索引：實體 → 段落
        evidence = [self.kb.chunks[i] for i in sorted(chunk_ids)]
        if not nodes:
            self.log("    圖上找不到實體，改用向量檢索")
        for d in self.kb.vector_search(question, k=2):  # 原文補充，避免抽取時漏掉的資訊
            if d.page_content not in {e.page_content for e in evidence}:
                evidence.append(d)
        result = self._run(
            STEP_PROMPT, "obj", q=question,
            facts="\n".join(facts) or "（無）",
            chunks="\n\n".join(d.page_content for d in evidence) or "（無）",
        )
        answer = str(result.get("answer", "")) if result.get("found") is not False else "（資料中沒有）"
        self.log(f"    連結實體 {nodes or '無'} → {answer}")
        return answer, evidence

    def math(self, step: dict, answers: dict[int, str]) -> str:
        expr = fill(step.get("expr", ""), answers)
        # 先試著只取每個答案裡的第一個數字（例如「2012 年」→ 2012），不行再請 LLM 代換
        numbers = {k: (re.search(r"-?\d+(?:\.\d+)?", v.replace(",", "")) or [v])[0] for k, v in answers.items()}
        try:
            value = safe_eval(fill(step.get("expr", ""), numbers))
        except (ValueError, SyntaxError, ZeroDivisionError):
            got = self._run(MATH_PROMPT, "obj", q=step.get("question", ""), expr=expr, known=answers)
            try:
                value = safe_eval(str(got.get("expression", "")))
            except (ValueError, SyntaxError, ZeroDivisionError):
                self.log(f"    無法計算：{expr}")
                return "（無法計算）"
        value = int(value) if float(value).is_integer() else round(value, 4)
        self.log(f"    {expr} = {value}")
        return str(value)

    def deduce(self, step: dict, answers: dict[int, str]) -> str:
        got = self._run(DEDUCE_PROMPT, "obj", q=fill(step.get("question", ""), answers), known=answers)
        answer = f"{got.get('answer', '')}（{got.get('reason', '')}）"
        self.log(f"    {answer}")
        return answer

    def solve(self, question: str) -> tuple[list[dict], list[Document]]:
        steps = self.plan(question)
        self.log(f"[邏輯形式] 共 {len(steps)} 步")
        answers: dict[int, str] = {}
        evidence: dict[str, Document] = {}
        for s in steps:
            self.log(f"  步驟 {s['step']} {s['op']}：{fill(s.get('question', ''), answers)}")
            if s["op"] == "retrieve":
                answer, docs = self.retrieve(s, answers)
                for d in docs:
                    evidence.setdefault(d.page_content, d)
            elif s["op"] == "math":
                answer = self.math(s, answers)
            else:
                answer = self.deduce(s, answers)
            answers[s["step"]] = answer
            s["answer"] = answer
        return steps, list(evidence.values())


def answer_chain(llm):
    return ANSWER_PROMPT | llm | StrOutputParser()


def format_steps(steps: list[dict], answers: dict[int, str] | None = None) -> str:
    answers = answers or {s["step"]: s.get("answer", "") for s in steps}
    return "\n".join(f"步驟 {s['step']}（{s['op']}）{fill(s.get('question', ''), answers)} → {s.get('answer', '')}"
                     for s in steps)


def cosine_top(query_vec, matrix: np.ndarray, names: list[str], threshold: float, k: int = 2) -> list[str]:
    if matrix.size == 0:
        return []
    q = np.asarray(query_vec, dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-9
    sims = matrix @ q
    order = np.argsort(-sims)[:k]
    return [names[i] for i in order if sims[i] >= threshold]
