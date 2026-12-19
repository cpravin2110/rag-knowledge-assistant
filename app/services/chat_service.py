import re

from app.graph.workflow import rag_graph
from app.services.history_service import history_service

NOT_FOUND = "not found in the documents"


class ChatService:
    def ask(self, question: str, session_id: str) -> dict:
        history = history_service.get(session_id)
        result = rag_graph.invoke({"question": question, "history": history})

        answer = result["answer"]
        sources = result.get("sources", [])

        if NOT_FOUND in answer.lower():
            sources = []
        else:
            # keep only the chunks the answer actually cites, like [1], [3]
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
            sources = [s for s in sources if s["id"] in cited]

        history_service.add(session_id, question, answer)
        return {
            "answer": answer,
            "sources": sources,
            "standalone_question": result["standalone_question"],
            "session_id": session_id,
        }


chat_service = ChatService()