# main.py
import os
import uuid
import shutil
import logging
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware # Import CORS middleware

# Import the main function from your orchestrator script
from Orchestrate import generate_full_proposal

class EndpointFilter(logging.Filter):
    def __init__(self, paths_to_exclude: list[str]):
        super().__init__()
        self._paths_to_exclude = paths_to_exclude

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return all(path not in message for path in self._paths_to_exclude)

# Define the list of API paths you want to hide from the logs
paths_to_hide = ["/get-status"]

# Add the filter to the Uvicorn access logger
logging.getLogger("uvicorn.access").addFilter(EndpointFilter(paths_to_hide))

# --- NEW: Silence the noisy httpx logger from LangChain/Ollama ---
logging.getLogger("httpx").setLevel(logging.WARNING)

# --- FastAPI App Initialization ---
app = FastAPI()

# --- IMPORTANT: Add CORS Middleware ---
# This allows your Next.js frontend (running on a different port)
# to communicate with this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Create directories to store temporary files
TEMP_DIR = Path("temp_files")
TEMP_DIR.mkdir(exist_ok=True)

@app.post("/start-generation")
async def start_proposal_generation(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Accepts an RFP file, starts the generation process in the background,
    and immediately returns a job ID.
    """
    job_id = str(uuid.uuid4())
    
    # Define paths for this specific job
    rfp_path = TEMP_DIR / f"{job_id}_{file.filename}"
    output_path = TEMP_DIR / f"{job_id}_proposal.pdf"
    status_file = TEMP_DIR / f"{job_id}_status.json"

    # Save the uploaded RFP file
    with open(rfp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Add the long-running task to the background
    background_tasks.add_task(
        generate_full_proposal,
        rfp_path=str(rfp_path),
        output_path=str(output_path),
        status_file_path=str(status_file)
    )

    return JSONResponse(content={"job_id": job_id})


@app.get("/get-status/{job_id}")
async def get_generation_status(job_id: str):
    """
    Polls the status file for a given job ID and returns the progress.
    """
    status_file = TEMP_DIR / f"{job_id}_status.json"
    if not status_file.exists():
        return JSONResponse(content={"progress": 0, "message": "Job not found or not started yet."}, status_code=404)
    
    with open(status_file, 'r') as f:
        import json
        status_data = json.load(f)
    
    # If the process is complete, add a download URL
    if status_data.get("progress") == 100:
        status_data["download_url"] = f"/download-proposal/{job_id}"

    return JSONResponse(content=status_data)


@app.get("/download-proposal/{job_id}")
async def download_proposal(job_id: str):
    """
    Serves the final generated PDF for download.
    """
    output_file = TEMP_DIR / f"{job_id}_proposal.pdf"
    if not output_file.exists():
        return JSONResponse(content={"error": "File not found."}, status_code=404)
    
    return FileResponse(path=output_file, media_type='application/pdf', filename="Generated_Proposal.pdf")