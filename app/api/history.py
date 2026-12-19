from fastapi import APIRouter

from app.services.history_service import history_service

router = APIRouter(prefix="/history", tags=["History"])


@router.get("/{session_id}")
def get_history(session_id: str):
    return {"session_id": session_id, "messages": history_service.get(session_id)}


@router.delete("/{session_id}")
def clear_history(session_id: str):
    history_service.clear(session_id)
    return {"session_id": session_id, "status": "cleared"}