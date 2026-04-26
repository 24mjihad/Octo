import os
import sys
import time
import numpy as np
import torch
from PIL import Image
import threading
import queue
import glob

# Ensure we can import from ttracked
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from megaloc_utils import get_megaloc_model, extract_megaloc_descriptor
from test_super import (
    grid_points, get_panoids, tiles_info, download_tiles, 
    stitch_tiles, get_projection_base_dirs, 
    equirectangular_to_rectilinear_torch, pil_to_tensor, 
    tensor_to_pil, build_compact_index,
    MEGALOC_PARTS_DIR, COMPACT_INDEX_DIR
)

def index_area(lat, lon, radius_km=1.0, res=300, crop_fov=90, crop_size=256, crop_step=90):
    print(f"--- Starting Indexing for NYC ({lat}, {lon}) ---")
    print(f"Radius: {radius_km}km, Resolution: {res}")
    
    # 1. Generate Grid Points
    print("[1/5] Generating grid points...")
    points = grid_points((lat, lon), radius_km, res)
    print(f"Generated {len(points)} grid points.")
    
    # 2. Fetch Panoids
    print("[2/5] Fetching Street View nodes...", flush=True)
    panoids = get_panoids(
        points, 
        max_workers=64,
        status_callback=lambda idx, total: print(f"Scan node fetch {idx}/{total}...", flush=True) if idx % 100 == 0 else None
    )
    print(f"Found {len(panoids)} unique panoramas.", flush=True)

    
    if not panoids:
        print("Error: No panoramas found in this area.")
        return

    # 3. Setup Extraction
    headings = sorted(list(set(((h // crop_step) * crop_step) % 360 for h in range(0, 360, crop_step))))
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_megaloc_model(device=device)
    
    os.makedirs(MEGALOC_PARTS_DIR, exist_ok=True)
    
    print(f"[3/5] Extracting features for {len(panoids)} panoramas x {len(headings)} angles...")
    
    buffer_descs = []
    buffer_paths = []
    buffer_lats = []
    buffer_lons = []
    
    total_count = 0
    base_dirs = get_projection_base_dirs(crop_fov, (crop_size, crop_size))

    for i, p in enumerate(panoids):
        pid = p['panoid']
        plat, plon = p['lat'], p['lon']
        
        if i % 10 == 0:
            print(f"Processing panorama {i}/{len(panoids)}...")
            
        try:
            tiles = tiles_info(pid)
            td = download_tiles(tiles, max_workers=16)
            if not td: continue
            
            pano_img = stitch_tiles(td)
            pano_t = pil_to_tensor(pano_img).to(device)
            
            # Extract features for each heading
            for hdg in headings:
                crop_t = equirectangular_to_rectilinear_torch(
                    pano_t, fov_deg=crop_fov, out_hw=(crop_size, crop_size),
                    yaw_deg=[hdg], pitch_deg=0, base_dirs=base_dirs)[0].unsqueeze(0)
                
                crop_pil = tensor_to_pil(crop_t)
                desc = extract_megaloc_descriptor(crop_pil)
                
                buffer_descs.append(desc)
                buffer_paths.append(f"{pid}_{hdg}.npz")
                buffer_lats.append(plat)
                buffer_lons.append(plon)
                total_count += 1
                
            # Save in chunks of 500 headings
            if len(buffer_descs) >= 500:
                save_chunk(buffer_descs, buffer_paths, buffer_lats, buffer_lons)
                buffer_descs, buffer_paths, buffer_lats, buffer_lons = [], [], [], []
                
            pano_img.close()
            if torch.backends.mps.is_available(): torch.mps.empty_cache()
            
        except Exception as e:
            print(f"Error processing {pid}: {e}")
            continue

    # Final save
    if buffer_descs:
        save_chunk(buffer_descs, buffer_paths, buffer_lats, buffer_lons)

    # 4. Build Compact Index
    print("[4/5] Building compact index (applying PCA)...")
    build_compact_index()
    
    print("[5/5] Indexing complete!")
    print(f"Total entries indexed: {total_count}")

def save_chunk(descs, paths, lats, lons):
    timestamp = int(time.time() * 1000)
    part_filename = os.path.join(MEGALOC_PARTS_DIR, f"megaloc_part_{timestamp}.npz")
    all_descs = np.vstack(descs)
    np.savez_compressed(
        part_filename,
        descriptors=all_descs,
        paths=np.array(paths, dtype=object),
        lats=np.array(lats, dtype=np.float32),
        lons=np.array(lons, dtype=np.float32),
    )
    print(f"Saved chunk with {len(paths)} entries.")

if __name__ == "__main__":
    # NYC Manhattan coordinates
    NYC_LAT = 40.7831
    NYC_LON = -73.9712
    # Start with a small 1km radius to test
    index_area(NYC_LAT, NYC_LON, radius_km=1.0)
