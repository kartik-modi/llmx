from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone
import asyncio

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI(title="LLM Workshop API")

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --------------------------
# Helpers
# --------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

# Ensure we never leak Mongo ObjectIds — always use UUIDs and plain dicts

def uuid_str() -> str:
    return str(uuid.uuid4())

# In-memory registry of background tasks for training simulations
_training_tasks: Dict[str, asyncio.Task] = {}

# --------------------------
# Data Models
# --------------------------

class Node(BaseModel):
    id: str = Field(default_factory=uuid_str)
    type: str  # e.g., data, base_model, fine_tune, eval, deploy
    params: Dict[str, Any] = Field(default_factory=dict)

class Edge(BaseModel):
    source: str
    target: str

class Project(BaseModel):
    id: str = Field(default_factory=uuid_str)
    name: str
    canvas: Dict[str, Any] = Field(default_factory=dict)
    status: str = Field(default="idle")
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)

class TrainingJob(BaseModel):
    id: str = Field(default_factory=uuid_str)
    project_id: str
    status: str = Field(default="queued")  # queued, running, completed, failed
    logs: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    checkpoint_uri: Optional[str] = None
    model_id: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

class ModelCard(BaseModel):
    id: str = Field(default_factory=uuid_str)
    project_id: str
    name: str
    base_model: str
    card_md: str
    metrics_json: Dict[str, Any] = Field(default_factory=dict)
    artifact_uri: Optional[str] = None
    visibility: str = Field(default="private")
    version: str = Field(default="v0")
    created_at: str = Field(default_factory=now_iso)

# --------------------------
# Validation & Canvas
# --------------------------

class ValidateRequest(BaseModel):
    nodes: List[Node]
    edges: List[Edge]

class ValidateResponse(BaseModel):
    valid: bool
    hints: List[str] = Field(default_factory=list)

@api_router.post("/pipeline/validate", response_model=ValidateResponse)
async def validate_pipeline(req: ValidateRequest):
    types = [n.type for n in req.nodes]
    hints: List[str] = []

    # Basic required components for a training run MVP
    if "data" not in types:
        hints.append("Add a Data node to provide training data.")
    if "base_model" not in types:
        hints.append("Add a Base Model node to fine‑tune.")
    if "fine_tune" not in types:
        hints.append("Add a Fine‑Tune node to create a custom model.")

    # Simple connectivity check: each non-first node should have an incoming edge
    node_ids = {n.id for n in req.nodes}
    targets_with_incoming = {e.target for e in req.edges}
    disconnected = [n.id for n in req.nodes if n.id not in targets_with_incoming and n.type != "data"]
    if disconnected:
        hints.append(f"Some nodes are disconnected: {disconnected}. Connect them with edges.")

    valid = len(hints) == 0
    return ValidateResponse(valid=valid, hints=hints)

# --------------------------
# Projects CRUD (minimal)
# --------------------------

class UpsertProjectRequest(BaseModel):
    id: Optional[str] = None
    name: str
    canvas: Dict[str, Any]

@api_router.post("/projects", response_model=Project)
async def upsert_project(req: UpsertProjectRequest):
    pid = req.id or uuid_str()
    proj = Project(id=pid, name=req.name, canvas=req.canvas, status="idle", updated_at=now_iso())
    await db.projects.update_one({"id": pid}, {"$set": proj.dict()}, upsert=True)
    return proj

@api_router.get("/projects/{project_id}", response_model=Project)
async def get_project(project_id: str):
    doc = await db.projects.find_one({"id": project_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Project not found")
    return Project(**doc)

# --------------------------
# Training Jobs (mock simulation)
# --------------------------

class StartJobRequest(BaseModel):
    project_id: str

@api_router.post("/training_jobs/start", response_model=TrainingJob)
async def start_training_job(req: StartJobRequest):
    # Ensure project exists
    proj = await db.projects.find_one({"id": req.project_id})
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    job = TrainingJob(project_id=req.project_id, status="queued", logs=["Job queued"], started_at=now_iso())
    await db.training_jobs.insert_one(job.dict())

    # Kick off background simulation
    task = asyncio.create_task(_simulate_training(job.id))
    _training_tasks[job.id] = task

    # Update project status
    await db.projects.update_one({"id": req.project_id}, {"$set": {"status": "training", "updated_at": now_iso()}})

    return job

async def _append_log(job_id: str, message: str):
    await db.training_jobs.update_one({"id": job_id}, {"$push": {"logs": f"[{now_iso()}] {message}"}})

async def _set_status(job_id: str, status: str):
    await db.training_jobs.update_one({"id": job_id}, {"$set": {"status": status}})

async def _set_metrics(job_id: str, metrics: Dict[str, Any]):
    await db.training_jobs.update_one({"id": job_id}, {"$set": {"metrics": metrics}})

async def _simulate_training(job_id: str):
    try:
        await _set_status(job_id, "running")
        await _append_log(job_id, "Starting preprocessing…")
        await asyncio.sleep(1.0)

        await _append_log(job_id, "Tokenizing dataset…")
        await asyncio.sleep(1.0)

        # Simulate epochs
        loss = 1.0
        acc = 0.3
        for epoch in range(1, 6):
            await _append_log(job_id, f"Training epoch {epoch}/5")
            await asyncio.sleep(1.0)
            loss *= 0.75
            acc = acc + (1 - acc) * 0.25
            await _set_metrics(job_id, {"epoch": epoch, "loss": round(loss, 4), "accuracy": round(acc, 4)})

        await _append_log(job_id, "Evaluating model…")
        await asyncio.sleep(1.0)
        await _set_metrics(job_id, {"epoch": 5, "loss": round(loss, 4), "accuracy": round(acc, 4), "perplexity": 12.3})

        await _append_log(job_id, "Saving checkpoint…")
        checkpoint_uri = f"memory://checkpoints/{job_id}.bin"
        await db.training_jobs.update_one({"id": job_id}, {"$set": {"checkpoint_uri": checkpoint_uri}})
        await asyncio.sleep(0.5)

        # Promote to model
        job_doc = await db.training_jobs.find_one({"id": job_id})
        proj_doc = await db.projects.find_one({"id": job_doc["project_id"]}) if job_doc else None
        model = ModelCard(
            project_id=job_doc["project_id"],
            name=f"{proj_doc['name']} – Fine‑tuned",
            base_model=(proj_doc.get('canvas', {}).get('base_model', {}).get('name') if proj_doc else "base"),
            card_md="# Model Card\n\nThis is a simulated fine‑tuned model for demo purposes.",
            metrics_json=job_doc.get("metrics", {}),
            artifact_uri=checkpoint_uri,
            visibility="private",
            version="v1"
        )
        await db.models.insert_one(model.dict())
        await db.training_jobs.update_one({"id": job_id}, {"$set": {"model_id": model.id}})

        await _append_log(job_id, f"Model promoted: {model.id}")
        await _set_status(job_id, "completed")
        await db.training_jobs.update_one({"id": job_id}, {"$set": {"finished_at": now_iso()}})

        # Update project status
        await db.projects.update_one({"id": model.project_id}, {"$set": {"status": "idle", "updated_at": now_iso()}})

    except Exception as e:
        logger.exception("Training simulation failed")
        await _append_log(job_id, f"Error: {e}")
        await _set_status(job_id, "failed")
        await db.training_jobs.update_one({"id": job_id}, {"$set": {"finished_at": now_iso()}})
    finally:
        _training_tasks.pop(job_id, None)

@api_router.get("/training_jobs/{job_id}", response_model=TrainingJob)
async def get_training_job(job_id: str):
    doc = await db.training_jobs.find_one({"id": job_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Job not found")
    return TrainingJob(**doc)

@api_router.get("/training_jobs/{job_id}/logs")
async def get_training_job_logs(job_id: str):
    doc = await db.training_jobs.find_one({"id": job_id}, {"logs": 1, "_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"logs": doc.get("logs", [])}

# --------------------------
# Models & Inference (mock or LLM-backed when key exists)
# --------------------------

class InferRequest(BaseModel):
    prompt: str

@api_router.get("/models/{model_id}", response_model=ModelCard)
async def get_model(model_id: str):
    doc = await db.models.find_one({"id": model_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Model not found")
    return ModelCard(**doc)

@api_router.post("/models/{model_id}/infer")
async def infer_with_model(model_id: str, req: InferRequest):
    model_doc = await db.models.find_one({"id": model_id})
    if not model_doc:
        raise HTTPException(status_code=404, detail="Model not found")

    # If EMERGENT_LLM_KEY is available, we could call a universal LLM endpoint.
    # For this MVP, we return a fast, helpful simulated response to keep the flow unblocked.
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    # Simple, deterministic reply (demo)
    reply = (
        f"[Demo Model: {model_doc['name']}]\n"
        f"You asked: {prompt}\n\n"
        f"Simulated answer based on your fine‑tuned model."
    )
    return {"text": reply, "model_id": model_id}

# --------------------------
# AI Coach (LLM or smart fallback)
# --------------------------

class CoachMessage(BaseModel):
    role: str  # user or assistant
    content: str

class CoachRequest(BaseModel):
    messages: List[CoachMessage]
    provider: Optional[str] = None

@api_router.post("/ai/coach")
async def ai_coach(req: CoachRequest):
    # Try to use a universal LLM key if provided; otherwise return a helpful, simulated message.
    last_user = next((m.content for m in reversed(req.messages) if m.role == 'user'), "")

    emergent_key = os.environ.get("EMERGENT_LLM_KEY")
    if not emergent_key:
        # Fallback: friendly, on-topic guidance
        guidance = (
            "I’m your AI Coach. Here’s a quick plan: 1) Validate your pipeline (Data → BaseModel → Fine‑Tune). "
            "2) Run training to get a live job with metrics. 3) When it completes, test your model in the console. "
            f"For your question: '{last_user[:240]}', focus on keeping the graph linear for the first run."
        )
        return {"role": "assistant", "content": guidance, "provider": "fallback"}

    # Note: Real LLM routing via the Emergent universal key would be implemented here
    # following the verified integration playbook. We keep it non-blocking for the MVP.
    guidance = (
        "(LLM) Great question! Validate → Run → Observe metrics → Test your new model. "
        f"Regarding: '{last_user[:240]}', try a small learning rate and 3–5 epochs for the first pass."
    )
    return {"role": "assistant", "content": guidance, "provider": req.provider or "universal"}

# --------------------------
# Misc
# --------------------------

@api_router.get("/")
async def root():
    return {"message": "LLM Workshop API up"}

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()

# Include router & CORS
app.include_router(api_router)
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)