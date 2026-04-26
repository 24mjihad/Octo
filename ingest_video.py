import cv2
import os
import time
import argparse
from PIL import Image
import numpy as np
import torch
import asyncio

# Assuming we are in the ttracked directory
from megaloc_utils import extract_megaloc_descriptor, load_pca
from test_super import (
    search_compact_index, tiles_info, async_download_tiles, 
    stitch_tiles, get_projection_base_dirs, 
    equirectangular_to_rectilinear_torch, pil_to_tensor, 
    tensor_to_pil, COMPACT_INDEX_DIR
)
from mast3r_utils import get_mast3r_model, get_mast3r_matches

def extract_frames(video_path, interval_seconds=30):
    """Extract frames from a video file every interval_seconds."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    interval_frames = int(fps * interval_seconds)
    
    frame_count = 0
    extracted_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % interval_frames == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            yield pil_img, frame_count / fps
            extracted_count += 1
            
        frame_count += 1
    
    cap.release()
    print(f"Finished extraction. Total frames extracted: {extracted_count}")

class HeadlessTTracked:
    def __init__(self):
        self.mast3r_model = get_mast3r_model()
        self.device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load PCA model if it exists
        pca_path = os.path.join(COMPACT_INDEX_DIR, "megaloc_pca.pkl")
        if os.path.exists(pca_path):
            load_pca(pca_path)
        else:
            print(f"[WARNING] PCA model not found at {pca_path}. Search may fail if index is compact.")
        
    async def search(self, query_img, center, radius=5):
        """
        Run the search pipeline on a single PIL image.
        center: (lat, lon) to search around
        radius: search radius in km
        """
        # Parameters similar to test_super.py defaults
        crop_size = 512
        crop_fov = 90
        
        query_img_resize = query_img.resize((crop_size, crop_size), Image.BILINEAR)
        
        # Step 1: Extract Descriptor
        desc_original = extract_megaloc_descriptor(query_img_resize, apply_pca_reduction=True)
        
        # Multiscale: original + 80% center crop
        w, h = query_img_resize.size
        margin_x, margin_y = int(w * 0.1), int(h * 0.1)
        cropped = query_img_resize.crop((margin_x, margin_y, w - margin_x, h - margin_y))
        cropped = cropped.resize((crop_size, crop_size), Image.BILINEAR)
        desc_zoom = extract_megaloc_descriptor(cropped, apply_pca_reduction=True)
        
        query_desc = 0.65 * desc_original + 0.35 * desc_zoom
        query_desc = query_desc / (np.linalg.norm(query_desc) + 1e-8)
        
        # Step 2: Search Index
        results = search_compact_index(query_desc=query_desc, center=center, radius_km=radius, top_k=100)
        
        if not results:
            return None
        
        # Step 3: MASt3R Verification (on top 10 for performance)
        top_candidates = results[:10]
        best_match = None
        max_inliers = 0
        
        for i, match in enumerate(top_candidates):
            pid = match.get('panoid')
            hdg = match.get('heading')
            if not pid or hdg is None: continue
            
            try:
                tiles = tiles_info(pid)
                # USE AWAIT HERE
                td = await async_download_tiles(tiles, max_workers=16)
                if not td: continue
                
                pano_img = stitch_tiles(td)
                # Resize for processing
                maxw = 2048
                if pano_img.size[0] > maxw:
                    pano_img = pano_img.resize((maxw, int(pano_img.size[1] * (maxw / pano_img.size[0]))), Image.BILINEAR)
                
                pano_t = pil_to_tensor(pano_img).to(self.device)
                base_dirs = get_projection_base_dirs(crop_fov, (crop_size, crop_size))
                
                # Project equirectangular to rectilinear
                crop_t = equirectangular_to_rectilinear_torch(
                    pano_t, fov_deg=crop_fov, out_hw=(crop_size, crop_size),
                    yaw_deg=[hdg], pitch_deg=0, base_dirs=base_dirs)[0].unsqueeze(0)
                
                crop_pil = tensor_to_pil(crop_t)
                
                m3_matches0, m3_matches1, m3_conf = get_mast3r_matches(query_img_resize, crop_pil, self.mast3r_model)
                inliers = len(m3_matches0)
                
                if inliers > max_inliers:
                    max_inliers = inliers
                    best_match = {
                        'lat': match.get('lat'),
                        'lon': match.get('lon'),
                        'panoid': pid,
                        'inliers': inliers,
                        'score': match.get('score')
                    }
                
                if max_inliers > 300: # Early exit
                    break
                    
            except Exception as e:
                print(f"Error matching {pid}: {e}")
                continue
                
        return best_match

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TTracked Video Ingestion")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--lat", type=float, required=True, help="Approximate latitude")
    parser.add_argument("--lon", type=float, required=True, help="Approximate longitude")
    parser.add_argument("--radius", type=float, default=5.0, help="Search radius in km")
    parser.add_argument("--interval", type=int, default=30, help="Frame interval in seconds")
    
    args = parser.parse_args()
    
    pipeline = HeadlessTTracked()
    
    async def run_main():
        print(f"Starting TTracked pipeline on {args.video}...")
        for frame, timestamp in extract_frames(args.video, args.interval):
            print(f"Processing frame at {timestamp:.2f}s...")
            result = await pipeline.search(frame, (args.lat, args.lon), args.radius)
            if result:
                print(f"MATCH FOUND at {timestamp:.2f}s: {result['lat']}, {result['lon']} (Inliers: {result['inliers']})")
            else:
                print(f"No match found at {timestamp:.2f}s")
                
    asyncio.run(run_main())
