"""LLM-as-judge generation metrics, modelled on the RAGAS definitions but provider-agnostic
(works with Claude, OpenAI or a local Ollama model as the judge).

- faithfulness: share of claims in the answer that are supported by the retrieved context
- answer_correctness: agreement of the answer with the reference answer
- context_relevance: share of retrieved passages that are useful for the question
"""
import json
import re

from ..llm import LLM

JUDGE_SYSTEM = "You are a strict evaluator of retrieval-augmented answers. Reply with JSON only."

PROMPTS = {
    "faithfulness": (
        "List the factual claims in ANSWER, then mark each as supported or not by CONTEXT.\n"
        'Return {{"supported": <int>, "total": <int>}}.\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}'
    ),
    "answer_correctness": (
        "Score from 0 to 1 how well ANSWER matches REFERENCE in facts (ignore wording). "
        'Return {{"score": <float>}}.\n\nQUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}'
    ),
    "context_relevance": (
        "For each numbered passage, say if it contains information needed to answer QUESTION. "
        'Return {{"relevant": <int>, "total": <int>}}.\n\nQUESTION: {question}\n\nPASSAGES:\n{context}'
    ),
}


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def _ratio(d: dict, num: str) -> float | None:
    total = d.get("total") or 0
    return min(1.0, d.get(num, 0) / total) if total else None


def judge(llm: LLM, question: str, answer: str, contexts: list[dict], reference: str) -> dict:
    ctx = "\n\n".join(f"[{i}] {c.get('text', '')}" for i, c in enumerate(contexts, 1))
    out = {}
    try:
        out["faithfulness"] = _ratio(_json(llm.complete(JUDGE_SYSTEM, PROMPTS["faithfulness"].format(
            context=ctx, answer=answer))), "supported")
        out["answer_correctness"] = float(_json(llm.complete(JUDGE_SYSTEM, PROMPTS["answer_correctness"].format(
            question=question, reference=reference, answer=answer))).get("score", 0.0))
        out["context_relevance"] = _ratio(_json(llm.complete(JUDGE_SYSTEM, PROMPTS["context_relevance"].format(
            question=question, context=ctx))), "relevant")
    except (ValueError, TypeError) as e:
        out["judge_error"] = str(e)
    return out
