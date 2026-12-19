import json
import random
import re
import time

from app.rag.generation.chain import _text, answer_generator
from app.rag.vectorstores.chroma import vector_store

TARGET = 45
random.seed(7)


def norm(s: str) -> str:
    return " ".join(s.lower().split())


data = vector_store.vector_store.get(include=["documents", "metadatas"])
corpus = [norm(t) for t in data["documents"]]
items = [(t, m) for t, m in zip(data["documents"], data["metadatas"]) if len(t) > 500]
random.shuffle(items)

BAD_WORDS = ("passage", "this document", "this curriculum", "this academic",
             "the given", "this text", "the text", "this guide")
STYLE = [
    "Paraphrase: do NOT reuse words from the passage in the question.",
    "Exact-term: include a specific name, number or term from the passage in the question.",
]

out = []
for text, meta in items:
    if len(out) >= TARGET:
        break
    s = len(out) % 2
    prompt = f"""Passage:
{text}

Write ONE question that this passage answers. {STYLE[s]}
The question must make sense on its own, without seeing the passage (never say "the passage", "this document" or "the given text").
Also give "keyword": a short exact phrase (1-4 words) copied from the passage that is part of the ANSWER. The keyword must not appear in the question.
Return only JSON: {{"question": "...", "keyword": "..."}}"""
    try:
        raw = _text(answer_generator.llm.invoke(prompt).content)
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        q, kw = d["question"], norm(d["keyword"])
        assert kw in norm(text), "keyword not in chunk"
        assert kw not in norm(q), "keyword copied from question"
        assert not any(w in q.lower() for w in BAD_WORDS), "refers to the passage"
        assert sum(kw in c for c in corpus) <= 2, "keyword too common"
    except Exception as e:
        print("skip:", e)
        continue
    d["source"] = meta.get("source")
    d["page"] = meta.get("page")
    d["type"] = "paraphrase" if s == 0 else "exact"
    out.append(d)
    print(len(out), q)
    time.sleep(4)

with open("evaluation/questions.jsonl", "w", encoding="utf-8") as f:
    for d in out:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print("saved", len(out), "questions")