class HistoryService:
    """Keeps chat history per session, in memory."""

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def get(self, session_id: str) -> list[dict]:
        return list(self._store.get(session_id, []))

    def add(self, session_id: str, question: str, answer: str) -> None:
        msgs = self._store.setdefault(session_id, [])
        msgs.append({"role": "user", "content": question})
        msgs.append({"role": "assistant", "content": answer})

    def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)


history_service = HistoryService()