import json
from collections import defaultdict

from app.rag.reranker.cross_encoder import Reranker, reranker

mini = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
from app.rag.retrieval.hybrid import hybrid_retriever
from app.rag.vectorstores.chroma import vector_store

K = 5
with open("evaluation/questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]


def dense(q):
    return vector_store.similarity_search(q, k=K)


def hybrid(q):
    return hybrid_retriever.retrieve(q, k=K)


def hybrid_wide(q):
    return hybrid_retriever.retrieve(q, k=20)[:K]


def hybrid_rerank(q):
    return reranker.rerank(q, hybrid_retriever.retrieve(q, k=20), top_k=K)

def hybrid_rerank_mini(q):
    return mini.rerank(q, hybrid_retriever.retrieve(q, k=20), top_k=K)

SYSTEMS = {
    "dense": dense,
    "hybrid": hybrid,
    "hybrid (20 candidates)": hybrid_wide,
    "hybrid+rerank": hybrid_rerank,
    "hybrid+rerank (MiniLM)": hybrid_rerank_mini,
}


def norm(s):
    return " ".join(s.lower().split())


def is_hit(doc, item):
    return (
        doc.metadata.get("source") == item["source"]
        and norm(item["keyword"]) in norm(doc.page_content)
    )


lines = [
    f"Questions: {len(questions)} | metric: hit@{K} and MRR",
    "",
    "| Method | Hit@5 | MRR | Paraphrase Hit@5 | Exact-term Hit@5 |",
    "|---|---|---|---|---|",
]
for name, fn in SYSTEMS.items():
    hits, rr = defaultdict(list), defaultdict(list)
    for item in questions:
        docs = fn(item["question"])
        rank = next((i for i, d in enumerate(docs, 1) if is_hit(d, item)), None)
        for key in ("all", item["type"]):
            hits[key].append(rank is not None)
            rr[key].append(1 / rank if rank else 0)

    def pct(key):
        return f"{100 * sum(hits[key]) / max(len(hits[key]), 1):.0f}%"

    mrr = sum(rr["all"]) / len(rr["all"])
    lines.append(
        f"| {name} | {pct('all')} | {mrr:.2f} | {pct('paraphrase')} | {pct('exact')} |"
    )

report = "\n".join(lines)
print(report)
with open("evaluation/results.md", "w", encoding="utf-8") as f:
    f.write(report + "\n")