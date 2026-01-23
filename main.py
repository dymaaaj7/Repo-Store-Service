import os
from typing import Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from indexer import CodeIndexer
from agent_service import AgentService

load_dotenv()

app = FastAPI(title="Repo Store Service", version="0.1.0")

DB_PATH = os.getenv("DB_PATH", "repo_store.db")


class IndexRequest(BaseModel):
    repo_path: str | None = None


class AgentRunRequest(BaseModel):
    task: str
    dry_run: bool = True


@app.get("/")
def root():
    return {"status": "ok", "service": "repo-store-service", "db": DB_PATH}


@app.post("/index")
def index_repo(request: IndexRequest) -> Dict[str, Any]:
    """Index the repository at REPO_PATH"""
    repo_path = request.repo_path or os.getenv("REPO_PATH")
    if not repo_path:
        raise HTTPException(status_code=400, detail="REPO_PATH not set")

    try:
        indexer = CodeIndexer(DB_PATH)
        count = indexer.index_repo(repo_path)
        indexer.close()
        return {"indexed_entities": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent/run")
def agent_run(request: AgentRunRequest) -> Dict[str, Any]:
    """Run an agent task"""
    repo_path = os.getenv("REPO_PATH")
    if not repo_path:
        raise HTTPException(status_code=400, detail="REPO_PATH not set")

    try:
        agent = AgentService(repo_path, DB_PATH)
        result = agent.run(request.task, request.dry_run)
        agent.close()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
