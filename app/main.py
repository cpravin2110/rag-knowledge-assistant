from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.history import router as history_router
from app.api.upload import router as upload_router
from app.core.config import settings

app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION)

for router in (upload_router, chat_router, history_router):
    app.include_router(router)


@app.get("/")
def root():
    return {"message": f"{settings.APP_NAME} is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy"}