from langgraph.graph import END, START, StateGraph

from app.graph.nodes import generate_node, rerank_node, retrieve_node, rewrite_node
from app.graph.state import GraphState

builder = StateGraph(GraphState)

builder.add_node("rewrite", rewrite_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("rerank", rerank_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "rerank")
builder.add_edge("rerank", "generate")
builder.add_edge("generate", END)

rag_graph = builder.compile()