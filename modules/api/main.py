from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import catalog
from .online import review_router, router

dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(review=False):
    @asynccontextmanager
    async def lifespan(app):
        catalog.initialize(recover=not review)
        yield

    app = FastAPI(title="HydroSafe 审批后台" if review else "HydroSafe 知识问答", lifespan=lifespan)
    app.include_router(review_router if review else router)

    @app.get("/api/role", include_in_schema=False)
    def role():
        return {"review": review}

    def frontend():
        return FileResponse(dist / "index.html")

    for path in ("/webui", "/webui/", "/workspace", "/workspace/"):
        app.add_api_route(path, frontend, include_in_schema=False)
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
review_app = create_app(True)
