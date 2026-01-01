#!/usr/bin/env python3
"""
NPRSS Web Interface

A simple FastAPI web server for the NPRSS pipeline.
Run: python web/app.py
Then open: http://localhost:8000
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = FastAPI(title="NPRSS - Surgical Chapter Generator")

# Store for tracking generation jobs
jobs: dict = {}


class GenerateRequest(BaseModel):
    """Request to generate a surgical chapter."""
    topic: str
    complexity: str = "standard"
    target_level: str = "attending"


class JobStatus(BaseModel):
    """Status of a generation job."""
    job_id: str
    status: str  # "pending", "running", "completed", "failed"
    progress: list[str] = []
    output_path: Optional[str] = None
    error: Optional[str] = None
    stats: Optional[dict] = None


async def run_generation(job_id: str, request: GenerateRequest):
    """Run the generation pipeline in the background."""
    from src.pipeline import UnifiedPipeline, PipelineConfig

    jobs[job_id]["status"] = "running"
    jobs[job_id]["progress"].append("Starting generation...")

    try:
        # Determine library path
        library_path = None
        if os.environ.get("LIBRARY_PATH"):
            library_path = Path(os.environ["LIBRARY_PATH"])
        else:
            default_lib = Path.home() / "neurosurg_library"
            if default_lib.exists():
                library_path = default_lib

        # Create output directory
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        config = PipelineConfig(
            library_path=library_path,
            output_dir=output_dir,
            complexity=request.complexity,
            target_level=request.target_level,
            verbose=False,
        )

        pipeline = UnifiedPipeline(config=config)

        def on_progress(msg: str):
            jobs[job_id]["progress"].append(msg)

        result = await pipeline.generate_chapter(
            topic=request.topic,
            on_progress=on_progress
        )

        if result.success:
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["output_path"] = str(result.output_path)
            jobs[job_id]["stats"] = {
                "procedure_name": result.procedure_name,
                "phases": result.phases_count,
                "steps": result.steps_count,
                "substeps": result.substeps_count,
                "images": result.images_matched,
                "danger_zones": result.danger_zones_count,
                "completeness": f"{result.element_completeness:.0%}",
                "time": f"{result.total_time:.1f}s",
            }
            jobs[job_id]["progress"].append("✓ Generation complete!")
        else:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = result.error
            jobs[job_id]["progress"].append(f"✗ Failed: {result.error}")

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["progress"].append(f"✗ Error: {e}")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main page."""
    html_path = Path(__file__).parent / "templates" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse(content="<h1>Template not found</h1>", status_code=500)


@app.post("/api/generate")
async def generate(request: GenerateRequest, background_tasks: BackgroundTasks):
    """Start a new generation job."""
    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key."
        )

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "status": "pending",
        "progress": [],
        "output_path": None,
        "error": None,
        "stats": None,
    }

    # Start generation in background
    background_tasks.add_task(run_generation, job_id, request)

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Get the status of a generation job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        output_path=job["output_path"],
        error=job["error"],
        stats=job["stats"],
    )


@app.get("/api/stream/{job_id}")
async def stream_progress(job_id: str):
    """Stream progress updates using Server-Sent Events."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        last_index = 0
        while True:
            job = jobs.get(job_id)
            if not job:
                break

            # Send new progress messages
            while last_index < len(job["progress"]):
                msg = job["progress"][last_index]
                yield f"data: {json.dumps({'type': 'progress', 'message': msg})}\n\n"
                last_index += 1

            # Check if done
            if job["status"] in ("completed", "failed"):
                yield f"data: {json.dumps({'type': 'done', 'status': job['status'], 'stats': job.get('stats'), 'error': job.get('error'), 'output_path': job.get('output_path')})}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


@app.get("/api/download/{job_id}")
async def download(job_id: str):
    """Download the generated document."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")

    if not job["output_path"]:
        raise HTTPException(status_code=400, detail="No output file")

    file_path = Path(job["output_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=file_path,
        filename=file_path.name,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return {
        "status": "ok",
        "api_key_configured": has_key,
    }


if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print("  NPRSS Web Interface")
    print("=" * 60)
    print("\n  Starting server...")
    print("  Open: http://localhost:8000")
    print("\n  Press Ctrl+C to stop\n")

    uvicorn.run(app, host="0.0.0.0", port=8000)
