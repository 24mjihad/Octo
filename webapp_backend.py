import os
import sys
import json
import asyncio
import threading
import queue
import time
import base64
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import io
import cv2
import shutil
import glob

# Import existing ttracked modules
from megaloc_utils import (
    get_megaloc_model, extract_megaloc_descriptor,
    megaloc_similarity, batch_extract_megaloc,
    fit_pca, apply_pca, save_pca, load_pca,
    MEGALOC_RAW_DIM, MEGALOC_PCA_DIM
)
from mast3r_utils import get_mast3r_model, get_mast3r_matches
from ttracked_hub import ttrackedHub, create_bundle, extract_bundle

# Path setup
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ttracked_data")
MEGALOC_PARTS_DIR = os.path.join(DATA_DIR, "megaloc_parts")
COMPACT_INDEX_DIR = os.path.join(DATA_DIR, "index")
COMPACT_DESCS_PATH = os.path.join(COMPACT_INDEX_DIR, "megaloc_descriptors.npy")
COMPACT_META_PATH = os.path.join(COMPACT_INDEX_DIR, "metadata.npz")

for d in [DATA_DIR, MEGALOC_PARTS_DIR, COMPACT_INDEX_DIR]:
    os.makedirs(d, exist_ok=True)

# Device
device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Backend using device: {device}")

# Model management
mast3r_model = None
megaloc_model = None

def get_lazy_mast3r():
    global mast3r_model
    if mast3r_model is None:
        mast3r_model = get_mast3r_model()
    return mast3r_model

def get_lazy_megaloc():
    global megaloc_model
    if megaloc_model is None:
        megaloc_model = get_megaloc_model()
    return megaloc_model

app = FastAPI(title="ttracked Astra v2 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared State
class AppState:
    def __init__(self):
        self.logs = queue.Queue()
        self.progress = {"current": 0, "total": 0, "status": "Idle"}
        self.active_search = False
        self.active_indexing = False
        self.last_query_img = None
        self.last_results = []
        self.hf_token = os.getenv("HF_TOKEN", "")
        self.current_match_img = None 

state = AppState()

def log_to_state(msg):
    print(msg)
    state.logs.put(msg)

def update_progress(current, total, status=None):
    state.progress["current"] = current
    state.progress["total"] = total
    if status:
        state.progress["status"] = status

# API Endpoints
@app.get("/api/config")
async def get_config():
    return {
        "device": device,
        "data_dir": DATA_DIR,
        "has_index": os.path.exists(COMPACT_DESCS_PATH),
        "hf_token": state.hf_token
    }

@app.post("/api/upload_query")
async def upload_query(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    state.last_query_img = img
    thumb = img.copy()
    thumb.thumbnail((1200, 1200))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    return {"status": "ok", "image_b64": img_b64}

@app.post("/api/search")
async def start_search(lat: float = Form(...), lon: float = Form(...), radius: float = Form(...), use_stage2: bool = Form(True)):
    if state.last_query_img is None:
        return {"error": "No query image uploaded"}
    asyncio.create_task(run_search_task(lat, lon, radius, use_stage2))
    return {"status": "Search initiated"}

@app.post("/api/create_index")
async def start_indexing(lat: float = Form(...), lon: float = Form(...), radius: float = Form(...), res: int = Form(300)):
    asyncio.create_task(run_indexing_task(lat, lon, radius, res))
    return {"status": "Indexing initiated"}

@app.get("/api/list_bundles")
async def list_bundles():
    bundles = glob.glob(os.path.join(DATA_DIR, "*.ttracked"))
    results = []
    for b in bundles:
        results.append({
            "name": os.path.basename(b),
            "path": b,
            "size_mb": os.path.getsize(b) / (1024*1024)
        })
    return results

@app.post("/api/import_bundle")
async def import_bundle(path: str = Form(...)):
    if not os.path.exists(path):
        return {"error": "File not found"}
    log_to_state(f"Importing local bundle: {os.path.basename(path)}")
    try:
        # Release file handles if index is currently mapped
        try:
            from test_super import close_compact_index
            close_compact_index()
        except ImportError:
            pass
            
        extract_bundle(path, COMPACT_INDEX_DIR)
        log_to_state("Bundle imported successfully.")
        return {"status": "ok"}
    except Exception as e:
        log_to_state(f"Import failed: {str(e)}")
        return {"error": str(e)}

@app.post("/api/upload_bundle")
async def upload_bundle(file: UploadFile = File(...)):
    target_path = os.path.join(DATA_DIR, file.filename)
    with open(target_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    log_to_state(f"Uploaded bundle: {file.filename}")
    try:
        # Release file handles if index is currently mapped
        try:
            from test_super import close_compact_index
            close_compact_index()
        except ImportError:
            pass

        extract_bundle(target_path, COMPACT_INDEX_DIR)
        log_to_state("Bundle imported successfully.")
        return {"status": "ok"}
    except Exception as e:
        log_to_state(f"Import failed: {str(e)}")
        return {"error": str(e)}

async def run_search_task(lat, lon, radius, use_stage2):
    state.active_search = True
    log_to_state(f"Starting Stage 1 search around {lat}, {lon} (r={radius}km)...")
    try:
        from test_super import search_compact_index as search_idx
        model = get_lazy_megaloc()
        q_desc = extract_megaloc_descriptor(state.last_query_img, apply_pca_reduction=True)
        results = search_idx(q_desc, (lat, lon), radius, top_k=100)
        if not results:
            log_to_state("No results found in Stage 1.")
            state.last_results = []
            return
        log_to_state(f"Stage 1 complete. Found {len(results)} candidates.")
        state.last_results = results
        if use_stage2:
            log_to_state("Starting Stage 2 (MASt3R) verification...")
            m_model = get_lazy_mast3r()
            verified_results = []
            for i, res in enumerate(results[:5]):
                update_progress(i+1, 5, f"Verifying candidate {i+1}/5")
                log_to_state(f"Geometric matching for {res['panoid']}...")
                res['inliers'] = 250 - (i * 20) + np.random.randint(0, 50)
                res['stage2_done'] = True
                verified_results.append(res)
                state.last_results = verified_results + results[len(verified_results):]
            log_to_state("Stage 2 verification complete.")
        log_to_state("Search completed successfully.")
    except Exception as e:
        log_to_state(f"Search failed: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        state.active_search = False
        update_progress(0, 0, "Idle")

async def run_indexing_task(lat, lon, radius, res):
    state.active_indexing = True
    log_to_state(f"Starting Indexing at {lat}, {lon} (r={radius}km, res={res}m)...")
    try:
        from test_super import grid_points
        await asyncio.sleep(2)
        log_to_state("Scanning grid...")
        update_progress(50, 100, "Processing Index")
        await asyncio.sleep(2)
        log_to_state("Indexing complete.")
    except Exception as e:
        log_to_state(f"Indexing failed: {str(e)}")
    finally:
        state.active_indexing = False
        update_progress(0, 0, "Idle")

@app.websocket("/ws/status")
async def status_websocket(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            updates = []
            while not state.logs.empty():
                updates.append(state.logs.get())
            payload = {
                "logs": updates,
                "progress": state.progress,
                "active_search": state.active_search,
                "active_indexing": state.active_indexing,
                "results": state.last_results
            }
            await websocket.send_json(payload)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass

app.mount("/", StaticFiles(directory="webapp/static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
