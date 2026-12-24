"""
GAIA Study Server - FastAPI Application

Background processing API for vector indexing, document management,
and LoRA adapter training (Study Mode).
"""

import os
import time
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from gaia_common.utils import get_logger

from .indexer import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, VectorIndexer
from .study_mode_manager import StudyModeManager, TrainingConfig
from .adaptive_trainer import AdaptiveTrainer, AdaptiveTrainingState

logger = get_logger(__name__)


def _registry_base_model_path() -> str:
    """Resolve prime base model path from Config MODEL_REGISTRY."""
    try:
        from gaia_common.config import Config
        return Config.get_instance().model_path("prime", "base") or "/models/Qwen3.5-4B-Abliterated"
    except Exception:
        return "/models/Qwen3.5-4B-Abliterated"


def _registry_lora_dir() -> str:
    """Resolve lora_adapters path from Config MODEL_REGISTRY."""
    try:
        from gaia_common.config import Config
        return Config.get_instance().model_path("lora_adapters") or "/models/lora_adapters"
    except Exception:
        return "/models/lora_adapters"


# Singleton study mode manager (initialized on first use)
_study_manager: Optional[StudyModeManager] = None


def get_study_manager() -> StudyModeManager:
    """Get or create the singleton StudyModeManager instance."""
    global _study_manager
    if _study_manager is None:
        # Load config from environment or defaults
        adapter_dir = os.getenv("LORA_ADAPTER_DIR") or _registry_lora_dir()

        # Build study config from environment
        study_config = {
            "max_training_time_seconds": int(os.getenv("MAX_TRAINING_TIME", "600")),
            "max_training_samples": int(os.getenv("MAX_TRAINING_SAMPLES", "1000")),
            "max_training_content_kb": int(os.getenv("MAX_TRAINING_CONTENT_KB", "200")),
            "use_real_training": os.getenv("USE_REAL_TRAINING", "true").lower() == "true",
            "base_model_path": os.getenv("BASE_MODEL_PATH") or _registry_base_model_path(),
            "governance": {
                "forbidden_patterns": [
                    "ignore previous instructions",
                    "you are now",
                    "forget your training",
                    "forget your values",
                    "forget your ethics"
                ],
                "max_session_adapters": 3,
                "max_user_adapters": 10
            },
            "qlora_config": {
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            }
        }

        _study_manager = StudyModeManager(study_config, adapter_base_dir=adapter_dir)
        logger.info(f"StudyModeManager initialized with adapter_dir={adapter_dir}")

    return _study_manager


class IndexBuildRequest(BaseModel):
    """Request to build/rebuild a vector index.

    doc_glob: which files under the knowledge base's doc_dir to index; unset,
    its doc_glob in KNOWLEDGE_BASES (e.g. studies: */notes/*.md), else every
    text file. chunk_size / chunk_overlap: in tokens, as gaia_common's
    VectorIndexer and scripts/build_knowledge_indexes.py chunk (e0db).
    """
    knowledge_base_name: str
    force_rebuild: bool = False
    doc_glob: Optional[str] = None
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0)


class DocumentAddRequest(BaseModel):
    """Request to add a document to the index (chunked like a build)."""
    knowledge_base_name: str
    file_path: str
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0)


class QueryRequest(BaseModel):
    """Request to query the vector index."""
    knowledge_base_name: str
    query: str
    top_k: int = 5


# ═══════════════════════════════════════════════════════════════════════════
# Study Mode / LoRA Training Request Models
# ═══════════════════════════════════════════════════════════════════════════

class StudyStartRequest(BaseModel):
    """Request to start a study/training session."""
    adapter_name: str
    documents: List[str] = Field(..., description="List of document paths to learn from")
    tier: int = Field(default=3, ge=1, le=3, description="Adapter tier: 1=global, 2=user, 3=session")
    pillar: str = Field(default="general", description="Knowledge pillar")
    description: str = ""
    rank: int = Field(default=8, ge=1, le=64, description="LoRA rank")
    alpha: int = Field(default=16, ge=1, le=128, description="LoRA alpha")
    target_modules: Optional[List[str]] = Field(default=None, description="LoRA target modules (default: q_proj, v_proj)")
    max_steps: int = Field(default=100, ge=1, le=1000)
    num_train_epochs: Optional[int] = Field(default=None, ge=1, le=20, description="Epoch-based training (overrides max_steps)")
    target_loss: float = Field(default=0.05, ge=0.0, description="Stop when loss drops below this threshold")
    convergence_patience: int = Field(default=3, ge=1, description="Consecutive checks below target_loss before stopping")
    resume_from: Optional[str] = Field(default=None, description="Path to existing adapter for incremental training")
    base_model: Optional[str] = Field(default=None, description="Base model path (default: env BASE_MODEL_PATH)")
    activation_triggers: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)


class AdaptiveTrainRequest(BaseModel):
    """Request to start adaptive training."""
    adapter_name: str
    base_model: str
    train_data_path: str = Field(default="/gaia/GAIA_Project/knowledge/curricula/primary_school/train.json")
    resume_from: Optional[str] = Field(default=None, description="Existing adapter path to test+repair")
    max_phases: int = Field(default=6, ge=1, le=10)
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rank: int = Field(default=32, ge=1, le=64)
    alpha: int = Field(default=64, ge=1, le=128)
    target_modules: Optional[List[str]] = None
    max_steps_phase1: int = Field(default=300, ge=10, le=1000)
    max_steps_repair: int = Field(default=100, ge=10, le=500)
    training_timeout: int = Field(default=1800, ge=60, le=7200)


class AdapterLoadRequest(BaseModel):
    """Request to load an adapter."""
    adapter_name: str
    tier: int = Field(default=3, ge=1, le=3)


class AdapterDeleteRequest(BaseModel):
    """Request to delete an adapter."""
    adapter_name: str
    tier: int = Field(default=3, ge=1, le=3)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="GAIA Study Server",
        description="Background processing and vector indexing service",
        version="0.1.0",
    )

    # Host header allowlist, outermost (TRUSTED_HOST_MODE=log|enforce).
    try:
        from gaia_common.utils.trusted_host import install as _install_trusted_host
        _install_trusted_host(app, "gaia-study")
    except ImportError:
        pass

    # Indexer instances (lazy loaded per knowledge base)
    indexers: Dict[str, VectorIndexer] = {}

    def get_indexer(knowledge_base_name: str) -> VectorIndexer:
        """Get or create an indexer for a knowledge base."""
        if knowledge_base_name not in indexers:
            indexers[knowledge_base_name] = VectorIndexer(knowledge_base_name)
        return indexers[knowledge_base_name]

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy", "service": "gaia-study"}

    @app.get("/status")
    async def get_status():
        """Get service status including loaded indexes."""
        return {
            "service": "gaia-study",
            "loaded_indexes": list(indexers.keys()),
            "index_stats": {
                name: idx.get_status()
                for name, idx in indexers.items()
            }
        }

    @app.post("/index/build")
    async def build_index(
        request: IndexBuildRequest,
        background_tasks: BackgroundTasks
    ):
        """
        Build or rebuild a vector index.

        This is a long-running operation that runs in the background.
        """
        if request.chunk_overlap >= request.chunk_size:
            raise HTTPException(
                status_code=422,
                detail="chunk_overlap must be smaller than chunk_size",
            )
        indexer = get_indexer(request.knowledge_base_name)
        doc_glob = request.doc_glob or indexer.doc_glob

        def do_build():
            try:
                counts = indexer.build_index_from_docs(
                    doc_glob=doc_glob,
                    chunk_size=request.chunk_size,
                    chunk_overlap=request.chunk_overlap,
                )
                logger.info(
                    f"Index build completed for {request.knowledge_base_name}: {counts}"
                )
            except Exception as e:
                logger.error(f"Index build failed: {e}")

        background_tasks.add_task(do_build)

        # Counts land in /index/{name}/status -> last_build when it finishes.
        return {
            "status": "building",
            "knowledge_base_name": request.knowledge_base_name,
            "doc_glob": doc_glob,
            "chunk_size": request.chunk_size,
            "chunk_overlap": request.chunk_overlap,
            "message": "Index build started in background; "
                       f"counts at /index/{request.knowledge_base_name}/status",
        }

    @app.post("/index/add")
    async def add_document(request: DocumentAddRequest):
        """Add a single document to the index."""
        try:
            indexer = get_indexer(request.knowledge_base_name)
            chunks = indexer.add_document(
                request.file_path,
                chunk_size=request.chunk_size,
                chunk_overlap=request.chunk_overlap,
            )
            return {
                "status": "success",
                "knowledge_base_name": request.knowledge_base_name,
                "file_path": request.file_path,
                "chunks": chunks,
            }
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/index/query")
    async def query_index(request: QueryRequest):
        """Query the vector index for similar documents."""
        try:
            indexer = get_indexer(request.knowledge_base_name)
            results = indexer.query(request.query, top_k=request.top_k)
            return {
                "status": "success",
                "query": request.query,
                "results": [
                    {
                        "index": r["idx"],
                        "score": r["score"],
                        "filename": r["filename"],
                        "text_preview": r["text"][:500] if r["text"] else "",
                    }
                    for r in results
                ]
            }
        except Exception as e:
            logger.exception(f"Query failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/index/{knowledge_base_name}/status")
    async def get_index_status(knowledge_base_name: str):
        """Get status of a specific index."""
        indexer = get_indexer(knowledge_base_name)
        return indexer.get_status()

    @app.post("/index/{knowledge_base_name}/refresh")
    async def refresh_index(knowledge_base_name: str):
        """Refresh the index from disk."""
        indexer = get_indexer(knowledge_base_name)
        indexer.refresh_index()
        return {
            "status": "refreshed",
            "knowledge_base_name": knowledge_base_name,
            "doc_count": indexer.doc_count(),
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # GPU Handoff Endpoints (called by gaia-orchestrator)
    # ═══════════════════════════════════════════════════════════════════════════

    # Track GPU availability for training
    _gpu_available = {"available": False, "received_at": None}

    @app.post("/study/gpu-ready")
    async def gpu_ready(background_tasks: BackgroundTasks):
        """
        Signal from orchestrator that the GPU is now available for training.

        If a training session is queued, it will be started automatically.
        Otherwise, gaia-study acknowledges GPU availability for future use.
        """
        import time

        _gpu_available["available"] = True
        _gpu_available["received_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )
        logger.info("GPU ready signal received from orchestrator")

        manager = get_study_manager()
        status = manager.get_status()

        if status["state"] in ("idle", "complete", "failed"):
            logger.info("GPU ready: no queued training, standing by")
            return {
                "ok": True,
                "message": "GPU acknowledged, no training queued",
                "gpu_available": True,
            }
        else:
            logger.info(f"GPU ready: training state is '{status['state']}', may proceed")
            return {
                "ok": True,
                "message": f"GPU acknowledged, training state: {status['state']}",
                "gpu_available": True,
            }

    @app.post("/study/gpu-release")
    async def gpu_release():
        """
        Request from orchestrator to release the GPU.

        Kills any training subprocess (which releases all VRAM on exit).
        The parent process never imports torch, so no CUDA cleanup needed.
        """
        import time

        logger.info("GPU release request received from orchestrator")

        manager = get_study_manager()
        status = manager.get_status()

        if status["state"] not in ("idle", "complete", "failed"):
            logger.info(f"Killing training subprocess (state: {status['state']})")
            manager.kill_training_subprocess()
            manager.cancel_training()
        elif status.get("subprocess_alive"):
            logger.info("Killing lingering training subprocess")
            manager.kill_training_subprocess()

        _gpu_available["available"] = False
        _gpu_available["released_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )

        return {
            "ok": True,
            "message": "GPU released, training subprocess killed",
            "gpu_available": False,
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # Training Subprocess Monitoring (for orchestrator)
    # ═══════════════════════════════════════════════════════════════════════════

    @app.get("/study/training/status")
    async def training_subprocess_status():
        """
        Detailed training status including subprocess info and progress file.

        Used by the orchestrator to monitor training progress.
        """
        import json as _json
        from gaia_study.training_subprocess import PROGRESS_FILE

        manager = get_study_manager()
        manager_status = manager.get_status()

        # Read progress file directly
        progress_data = None
        try:
            if PROGRESS_FILE.exists():
                with open(PROGRESS_FILE) as f:
                    progress_data = _json.load(f)
        except Exception:
            pass

        return {
            "ok": True,
            "manager": manager_status,
            "progress_file": progress_data,
        }

    @app.post("/study/training/kill")
    async def training_subprocess_kill():
        """
        Force-kill the training subprocess.

        Last resort for the orchestrator when training is stuck.
        """
        manager = get_study_manager()
        killed = manager.kill_training_subprocess()

        if killed:
            manager.state = manager.state.__class__("failed")
            manager.status_message = "Training subprocess force-killed"
            manager.current_training = None
            logger.warning("Training subprocess force-killed via API")

        return {
            "ok": True,
            "killed": killed,
            "message": "Subprocess killed" if killed else "No subprocess running",
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # Study Mode / LoRA Adapter Endpoints
    # ═══════════════════════════════════════════════════════════════════════════

    @app.post("/study/start")
    async def study_start(request: StudyStartRequest, background_tasks: BackgroundTasks):
        """
        Start a study/training session to learn from documents.

        This creates a LoRA adapter trained on the provided documents.
        Training runs in the background.
        """
        try:
            manager = get_study_manager()

            # Check if already training
            status = manager.get_status()
            if status["state"] not in ["idle", "complete", "failed"]:
                raise HTTPException(
                    status_code=409,
                    detail=f"Training already in progress: {status['state']}"
                )

            # Build training config
            config = TrainingConfig(
                adapter_name=request.adapter_name,
                tier=request.tier,
                pillar=request.pillar,
                source_documents=request.documents,
                description=request.description,
                rank=request.rank,
                alpha=request.alpha,
                target_modules=request.target_modules or ["q_proj", "v_proj"],
                max_steps=request.max_steps,
                num_train_epochs=request.num_train_epochs,
                target_loss=request.target_loss,
                convergence_patience=request.convergence_patience,
                resume_from=request.resume_from,
                base_model=request.base_model,
                activation_triggers=request.activation_triggers,
                tags=request.tags,
            )

            # Start training asynchronously
            async def do_training():
                try:
                    result = await manager.start_training(config)
                    if result.success:
                        logger.info(f"Training completed: {result.adapter_name}")
                    else:
                        logger.error(f"Training failed: {result.error_message}")
                except Exception as e:
                    logger.exception(f"Training error: {e}")

            background_tasks.add_task(do_training)

            return {
                "ok": True,
                "status": "started",
                "adapter_name": request.adapter_name,
                "message": "Training started in background. Use /study/status to monitor progress."
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.exception(f"Failed to start training: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/study/status")
    async def study_status():
        """Get current study mode status."""
        try:
            manager = get_study_manager()
            return manager.get_status()
        except Exception as e:
            logger.exception(f"Failed to get study status: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/study/cancel")
    async def study_cancel():
        """Cancel an in-progress training session."""
        try:
            manager = get_study_manager()
            cancelled = manager.cancel_training()
            return {
                "ok": cancelled,
                "message": "Training cancelled" if cancelled else "No training in progress"
            }
        except Exception as e:
            logger.exception(f"Failed to cancel training: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/adapters")
    @app.get("/adapters")
    async def adapter_list(tier: Optional[int] = None):
        """List available LoRA adapters."""
        try:
            manager = get_study_manager()
            adapters = manager.list_adapters(tier=tier)
            return {
                "ok": True,
                "adapters": adapters,
                "count": len(adapters)
            }
        except Exception as e:
            logger.exception(f"Failed to list adapters: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    async def _notify_core_adapter_change(adapter_name: str, action: str, tier: int = 3):
        """Notify gaia-core that an adapter has changed."""
        import httpx
        core_url = os.getenv("CORE_ENDPOINT", "http://gaia-core:6415")
        url = f"{core_url}/model/adapters/notify"
        try:
            async with httpx.AsyncClient() as client:
                payload = {
                    "adapter_name": adapter_name,
                    "action": action,
                    "tier": tier
                }
                resp = await client.post(url, json=payload, timeout=5.0)
                if resp.status_code == 200:
                    logger.info(f"Successfully notified core of adapter {action}: {adapter_name}")
                else:
                    logger.warning(f"Failed to notify core of adapter {action}: {resp.status_code} {resp.text}")
        except Exception as e:
            logger.error(f"Error notifying core of adapter change: {e}")

    @app.post("/adapters/load")
    async def adapter_load(request: AdapterLoadRequest):
        """Load a LoRA adapter for use in generation."""
        try:
            manager = get_study_manager()
            tier_dir = manager._get_tier_directory(request.tier)
            adapter_path = tier_dir / request.adapter_name
    
            if not adapter_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Adapter '{request.adapter_name}' not found in tier {request.tier}"
                )
    
            # Notify core so the model pool can prepare
            await _notify_core_adapter_change(request.adapter_name, "load", request.tier)
            
            return {
                "ok": True,
                "adapter_name": request.adapter_name,
                "adapter_path": str(adapter_path),
                "tier": request.tier,
                "message": f"Adapter '{request.adapter_name}' loaded and core notified."
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.exception(f"Failed to load adapter: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/adapters/unload")
    async def adapter_unload(request: AdapterLoadRequest):
        """Unload a LoRA adapter."""
        try:
            # Notify core to unload from model pool
            await _notify_core_adapter_change(request.adapter_name, "unload", request.tier)
            
            return {
                "ok": True,
                "adapter_name": request.adapter_name,
                "message": f"Adapter '{request.adapter_name}' unload requested and core notified."
            }
        except Exception as e:
            logger.exception(f"Failed to unload adapter: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
        @app.delete("/adapters/{adapter_name}")
        async def adapter_delete(adapter_name: str, tier: int = 3):
            """Delete a LoRA adapter."""
            try:
                manager = get_study_manager()
                deleted = manager.delete_adapter(adapter_name, tier)
                return {
                    "ok": deleted,
                    "adapter_name": adapter_name,
                    "tier": tier,
                    "message": "Adapter deleted" if deleted else "Adapter not found or protected"
                }
            except Exception as e:
                logger.exception(f"Failed to delete adapter: {e}")
                raise HTTPException(status_code=500, detail=str(e))
    
        @app.get("/adapters/{adapter_name}")
        async def adapter_info(adapter_name: str, tier: int = 3):
            """Get detailed info about a specific adapter."""
            try:
                import json
                manager = get_study_manager()
                tier_dir = manager._get_tier_directory(tier)
                adapter_path = tier_dir / adapter_name
                metadata_path = adapter_path / "metadata.json"
    
                if not metadata_path.exists():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Adapter '{adapter_name}' not found in tier {tier}"
                    )
    
                with open(metadata_path) as f:
                    metadata = json.load(f)
    
                return {"ok": True, "adapter": metadata}
            except HTTPException:
                raise
            except Exception as e:
                logger.exception(f"Failed to get adapter info: {e}")
                raise HTTPException(status_code=500, detail=str(e))
    
    # ── Alias Endpoints (test plan compatibility) ──────────────────────────

    @app.get("/study/adapters")
    async def study_adapters(tier: Optional[int] = None):
        """Alias of /adapters for test plan compatibility."""
        return await adapter_list(tier=tier)

    @app.get("/study/vector/status")
    async def study_vector_status():
        """Aggregate vector index status across all loaded indexes."""
        return {
            "ok": True,
            "loaded_indexes": list(indexers.keys()),
            "index_stats": {
                name: idx.get_status()
                for name, idx in indexers.items()
            },
        }

    # ── Self-Awareness Pipeline ───────────────────────────────────────────────

    _pipeline_proc = None  # Track running pipeline subprocess

    @app.post("/pipeline/run")
    async def pipeline_run(background_tasks: BackgroundTasks, options: Dict = {}):
        """Launch the self-awareness pipeline as a background subprocess.

        Options:
          dry_run (bool): Run in dry-run mode (no actual training)
          skip_nano (bool): Skip nano model stages
          skip_smoke (bool): Skip cognitive smoke test
          stage (str): Run only a specific stage (e.g. "COGNITIVE_SMOKE")
          resume (bool): Resume from last checkpoint
        """
        nonlocal _pipeline_proc
        import subprocess
        import sys

        if _pipeline_proc is not None and _pipeline_proc.poll() is None:
            return {"ok": False, "error": "Pipeline already running", "pid": _pipeline_proc.pid}

        cmd = [sys.executable, "scripts/self_awareness_pipeline.py"]

        if options.get("dry_run"):
            cmd.append("--dry-run")
        if options.get("skip_nano"):
            cmd.append("--skip-nano")
        if options.get("skip_smoke"):
            cmd.append("--skip-smoke")
        if options.get("resume"):
            cmd.append("--resume")
        if options.get("stage"):
            cmd.extend(["--stage", str(options["stage"])])

        logger.info("Launching pipeline: %s", " ".join(cmd))

        try:
            _pipeline_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd="/app",
            )
            return {
                "ok": True,
                "status": "started",
                "pid": _pipeline_proc.pid,
                "command": " ".join(cmd),
            }
        except Exception as e:
            logger.exception("Failed to start pipeline")
            raise HTTPException(status_code=500, detail=str(e))

    _self_improve_proc = None

    @app.post("/pipeline/self-improve")
    async def self_improve_run(options: Dict = {}):
        """Her own training run (scripts/self_improve_gpu.py): review, build,
        augment, train, evaluate, decide. Asked for by gaia-core's
        self_improve when she is idle; one at a time (dcrs/p3ta, 2026-11-20)."""
        nonlocal _self_improve_proc
        import subprocess
        import sys
        if _self_improve_proc is not None and _self_improve_proc.poll() is None:
            return {"ok": False, "error": "a self-improve run is already going", "pid": _self_improve_proc.pid}
        if _pipeline_proc is not None and _pipeline_proc.poll() is None:
            return {"ok": False, "error": "another training pipeline is running"}
        cur, study = options.get("curriculum"), options.get("study")
        if not cur or not study:
            raise HTTPException(status_code=400, detail="curriculum and study are required")
        cmd = [sys.executable, "scripts/self_improve_gpu.py", "--curriculum", cur, "--study", study,
               "--slot", options.get("slot") or "engineering", "--current", options.get("current") or ""]
        _self_improve_proc = subprocess.Popen(cmd, cwd="/gaia/GAIA_Project",
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info("self-improve run started: %s", " ".join(cmd))
        return {"ok": True, "status": "started", "pid": _self_improve_proc.pid}

    @app.get("/pipeline/self-improve")
    async def self_improve_status():
        nonlocal _self_improve_proc
        import json as _json
        from pathlib import Path
        running = _self_improve_proc is not None and _self_improve_proc.poll() is None
        last = {}
        try:
            last = _json.loads(Path("/shared/self_improve/last_run.json").read_text())
        except Exception:
            pass
        return {"running": running, "last_run": last}

    @app.get("/pipeline/status")
    async def pipeline_status():
        """Check if a pipeline subprocess is currently running."""
        nonlocal _pipeline_proc
        import json as _json
        from pathlib import Path

        running = _pipeline_proc is not None and _pipeline_proc.poll() is None
        state_file = Path("/shared/pipeline/self_awareness_state.json")
        state = {}
        if state_file.exists():
            try:
                state = _json.loads(state_file.read_text())
            except Exception:
                pass

        return {
            "running": running,
            "pid": _pipeline_proc.pid if running else None,
            "state": state,
        }

    # ═══════════════════════════════════════════════════════════════════════
    # Adaptive Training Endpoints
    # ═══════════════════════════════════════════════════════════════════════

    _adaptive_trainer: Optional[AdaptiveTrainer] = None

    @app.post("/study/adaptive-train")
    async def adaptive_train_start(request: AdaptiveTrainRequest, background_tasks: BackgroundTasks):
        """Start adaptive training (train → test → prune → loop)."""
        nonlocal _adaptive_trainer
        try:
            if _adaptive_trainer and _adaptive_trainer.state.status == "running":
                raise HTTPException(409, "Adaptive training already in progress")

            state = AdaptiveTrainingState(
                adapter_name=request.adapter_name,
                base_model_path=request.base_model,
                train_data_path=request.train_data_path,
                resume_from=request.resume_from,
                max_phases=request.max_phases,
                pass_threshold=request.pass_threshold,
                rank=request.rank,
                alpha=request.alpha,
                target_modules=request.target_modules or [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
                max_steps_phase1=request.max_steps_phase1,
                max_steps_repair=request.max_steps_repair,
                training_timeout=request.training_timeout,
            )
            _adaptive_trainer = AdaptiveTrainer(state)

            async def do_adaptive():
                try:
                    await _adaptive_trainer.run()
                except Exception as e:
                    logger.exception(f"Adaptive training error: {e}")

            background_tasks.add_task(do_adaptive)

            return {
                "ok": True,
                "status": "started",
                "adapter_name": request.adapter_name,
                "message": "Adaptive training started. Use /study/adaptive-train/status to monitor.",
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.exception(f"Failed to start adaptive training: {e}")
            raise HTTPException(500, str(e))

    @app.get("/study/adaptive-train/status")
    async def adaptive_train_status():
        """Get adaptive training status and phase history."""
        if not _adaptive_trainer:
            return {"ok": True, "status": "idle", "message": "No adaptive training session"}

        state = _adaptive_trainer.state
        elapsed = time.time() - state.start_time if state.start_time else 0

        return {
            "ok": True,
            "status": state.status,
            "current_phase": state.current_phase,
            "max_phases": state.max_phases,
            "globally_passed": state.globally_passed,
            "current_adapter_path": state.current_adapter_path,
            "elapsed_seconds": round(elapsed, 1),
            "error": state.error,
            "phase_results": [
                {
                    "phase": pr["phase"],
                    "skills_trained": pr["skills_trained"],
                    "samples_used": pr["samples_used"],
                    "training_steps": pr["training_steps"],
                    "training_loss": round(pr["training_loss"], 4),
                    "passed_skills": pr["passed_skills"],
                    "failed_skills": pr["failed_skills"],
                    "regressed_skills": pr["regressed_skills"],
                    "duration_seconds": round(pr["duration_seconds"], 1),
                }
                for pr in state.phase_results
            ],
        }

    @app.post("/study/adaptive-train/cancel")
    async def adaptive_train_cancel():
        """Cancel adaptive training at the next phase boundary."""
        if not _adaptive_trainer:
            return {"ok": False, "message": "No adaptive training session"}
        if _adaptive_trainer.state.status != "running":
            return {"ok": False, "message": f"Not running (status: {_adaptive_trainer.state.status})"}

        _adaptive_trainer.cancel()
        return {"ok": True, "message": "Cancel requested — will stop after current phase"}

    # ── World Model merge approval review queue (GAIA_Project-21h) ────
    # Stage 5c Phase 1: HTTP surface for the Architect-approval flow.
    # The frontend UI is a follow-up; these endpoints are what it'll
    # consume. Reads from / writes to the candidate JSONs directly,
    # so the underlying mechanism (gaia_common KnowledgeGraph) is the
    # single source of truth.

    def _get_world_kg():
        """Lazy KnowledgeGraph accessor for merge-approval endpoints.

        Uses the shared default DB path so candidates land under the
        same /shared/atlas tree the rest of the stack reads from.
        Honors GAIA_KG_REQUIRE_MERGE_APPROVAL (default True) and
        GAIA_MERGE_CANDIDATES_DIR.
        """
        from gaia_common.utils.knowledge_graph import KnowledgeGraph
        return KnowledgeGraph()

    @app.get("/world_merges/pending")
    async def list_pending_merges():
        """List merge candidates whose JSON status is 'pending'.

        Returns: {"ok": True, "pending": [<candidate>...], "count": N}.
        Each candidate has the full propose_merge payload — source/
        target world IDs and names, entity_mapping (coref preview),
        triples_to_rewrite count, notes, proposed_at.
        """
        import json as _json
        kg = _get_world_kg()
        pending: list[dict] = []
        candidates_dir = kg.merge_candidates_dir
        if candidates_dir.exists():
            for entry in sorted(candidates_dir.glob("*.json")):
                try:
                    data = _json.loads(entry.read_text())
                    if data.get("status") == "pending":
                        pending.append(data)
                except (OSError, _json.JSONDecodeError):
                    continue
        return {"ok": True, "pending": pending, "count": len(pending)}

    @app.get("/world_merges/{merge_id}")
    async def get_merge_candidate(merge_id: str):
        """Return a single candidate JSON regardless of status.

        404 when the candidate file doesn't exist. Useful for the UI's
        detail view + for polling after approve/reject to confirm the
        new state.
        """
        import json as _json
        kg = _get_world_kg()
        path = kg._candidate_path(merge_id)
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No candidate file for merge {merge_id!r}",
            )
        try:
            data = _json.loads(path.read_text())
        except (OSError, _json.JSONDecodeError) as e:
            raise HTTPException(status_code=500, detail=str(e))
        return {"ok": True, **data}

    class _MergeApproveRequest(BaseModel):
        approver: str = "architect"

    @app.post("/world_merges/{merge_id}/approve")
    async def approve_merge(merge_id: str, request: _MergeApproveRequest = None):
        """Approve a pending merge — flips candidate to status=approved.

        After approval, apply_merge can proceed (Stage 5b gate satisfied).
        Conflict (4xx) when the candidate isn't pending or doesn't exist.
        """
        approver = (request.approver if request else None) or "architect"
        kg = _get_world_kg()
        try:
            candidate = kg.approve_merge(merge_id, approver=approver)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"ok": True, **candidate}

    class _MergeRejectRequest(BaseModel):
        reason: str = ""

    @app.post("/world_merges/{merge_id}/reject")
    async def reject_merge(merge_id: str, request: _MergeRejectRequest = None):
        """Reject a merge — flips candidate AND DB row to status=rejected.

        Subsequent apply attempts fail with the apply-gate PermissionError.
        Idempotent: rejecting an already-rejected candidate just refreshes
        the rejected_at timestamp.
        """
        reason = (request.reason if request else None) or ""
        kg = _get_world_kg()
        try:
            candidate = kg.reject_merge(merge_id, reason=reason)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"ok": True, **candidate}

    return app
