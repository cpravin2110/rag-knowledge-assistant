from app.core.config import settings
from app.rag.generation.chain import _text, answer_generator
from app.rag.reranker.cross_encoder import reranker
from app.rag.retrieval.hybrid import hybrid_retriever

REWRITE_PROMPT = """Given the chat history and a follow-up question, rewrite the
follow-up as a complete standalone question. Return only the question.

Chat history:
{history}

Follow-up question: {question}

Standalone question:"""


def rewrite_node(state):
    question = state["question"]
    history = state.get("history") or []
    if not history:
        return {"standalone_question": question}

    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    resp = answer_generator.llm.invoke(
        REWRITE_PROMPT.format(history=convo, question=question)
    )
    rewritten = _text(resp.content).strip()
    return {"standalone_question": rewritten or question}


def retrieve_node(state):
    docs = hybrid_retriever.retrieve(
        state["standalone_question"], k=settings.TOP_K
    )
    return {"docs": docs}


def rerank_node(state):
    docs = reranker.rerank(state["standalone_question"], state["docs"])
    return {"docs": docs}


def generate_node(state):
    result = answer_generator.generate(state["standalone_question"], state["docs"])
    return {"answer": result["answer"], "sources": result["sources"]}