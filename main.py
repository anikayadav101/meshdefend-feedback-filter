import logging
import os
import uuid
from typing import Optional

from dotenv import load_dotenv
load_dotenv()  # must run before any src.* imports so module-level env reads are correct

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pathlib import Path
from typing import List
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from models import AnalysisResult
from src.pipeline import run_pipeline

logger = logging.getLogger("api")

app = FastAPI(
    title="MeshDefend Feedback Filter API",
    description="Asynchronous pipeline API to process, extract, and semantically cluster customer feedback.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory job store  (swap for Redis / DB in production)
# ---------------------------------------------------------------------------
# Shape: { job_id: {"status": str, "result": AnalysisResult | None, "error": str | None} }
_jobs: dict[str, dict] = {}


async def _run_pipeline_job(job_id: str, input_dir: str) -> None:
    """Background task: run the pipeline and write the outcome into _jobs."""
    _jobs[job_id]["status"] = "processing"
    try:
        result = await run_pipeline(input_directory=input_dir)
        _jobs[job_id]["status"] = "complete"
        _jobs[job_id]["result"] = result
        logger.info("Job %s complete.", job_id)
    except Exception as exc:  # noqa: BLE001
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)
        logger.error("Job %s failed: %s", job_id, exc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """Verify the server is running."""
    return {"status": "ok", "message": "Feedback Filter API is running"}


@app.get("/api/files")
async def list_input_files(input_dir: str = "./input"):
    """List pending feedback files staged in the input directory."""
    if not os.path.exists(input_dir):
        return {"files": [], "count": 0}
    files = [f for f in os.listdir(input_dir) if f.endswith((".txt", ".json", ".docx"))]
    return {"files": files, "count": len(files)}


_ALLOWED_EXTENSIONS = {".txt", ".json", ".docx"}
_INPUT_DIR = Path(os.environ.get("INPUT_DIR", "./input"))


@app.post("/api/upload", status_code=200)
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Save uploaded feedback files to the input directory.
    Accepts .txt, .json, and .docx files only.
    """
    _INPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved, rejected = [], []
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in _ALLOWED_EXTENSIONS:
            rejected.append(upload.filename)
            continue
        dest = _INPUT_DIR / (upload.filename or f"upload_{uuid.uuid4()}{suffix}")
        contents = await upload.read()
        dest.write_bytes(contents)
        saved.append(upload.filename)
        logger.info("Saved uploaded file: %s", dest)

    if rejected:
        logger.warning("Rejected %d file(s) with unsupported extensions: %s", len(rejected), rejected)

    return {"saved": saved, "rejected": rejected, "count": len(saved)}


@app.post("/api/analyze", status_code=202)
async def analyze_feedback(
    background_tasks: BackgroundTasks,
    input_dir: str = "./input",
):
    """
    Enqueue a pipeline run and return immediately with a job_id.
    Poll GET /api/jobs/{job_id} to check progress and retrieve the result.
    """
    if not os.path.exists(input_dir) or not os.listdir(input_dir):
        raise HTTPException(
            status_code=400,
            detail=f"No files found in directory '{input_dir}' to process.",
        )

    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "queued", "result": None, "error": None}

    background_tasks.add_task(_run_pipeline_job, job_id, input_dir)
    logger.info("Job %s queued for input_dir='%s'.", job_id, input_dir)

    return {"status": "queued", "job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    """
    Poll the status of a pipeline job.

    Returns:
      - status: "queued" | "processing" | "complete" | "failed"
      - result: AnalysisResult payload (only when status == "complete")
      - error:  error message (only when status == "failed")
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    response: dict = {"job_id": job_id, "status": job["status"]}
    if job["status"] == "complete":
        response["result"] = job["result"]
    elif job["status"] == "failed":
        response["error"] = job["error"]
    return response


@app.get("/api/jobs")
async def list_jobs():
    """Return a summary of all jobs (id + status). Useful for dashboards."""
    return {
        "jobs": [
            {"job_id": jid, "status": meta["status"]}
            for jid, meta in _jobs.items()
        ],
        "count": len(_jobs),
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
