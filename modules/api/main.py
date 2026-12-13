from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .online import router

app = FastAPI(title="KG+RAG 在线问答")
app.include_router(router)
dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"

@app.get("/webui/", include_in_schema=False)
@app.get("/workspace/", include_in_schema=False)
@app.get("/webui", include_in_schema=False)
@app.get("/workspace", include_in_schema=False)
def frontend_entry():
    return FileResponse(dist / "index.html")


app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
