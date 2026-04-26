# ttracked - Open-source Geolocation Tool

**Team Name:** Mohammad Jihad  
**Track:** Wargaming

## What We Built
ttracked is an open-source geolocation system that takes a single image and finds precise GPS coordinates by matching it against a database of street-view panoramas. Within minutes, it identifies the street, city, and coordinates down to a few meters.

### The Pipeline
The system utilizes a streamlined three-stage pipeline for high accuracy:

1.  **MegaLoc Retrieval (CVPR 2025):** The most accurate image retrieval model for place recognition. Trained across six datasets (indoor, outdoor, day, night, and seasonal variations), it identifies the most likely neighborhood.
2.  **MASt3R Matching (ECCV 2024):** A 3D-aware dense matcher that understands scene geometry. It confirms the exact location, even from partial or heavily cropped photos that traditional matchers fail to process.
3.  **Spatial Consensus:** A final verification stage that determines which cluster of matches is the most trustworthy to provide the final 📍 GPS Coordinates.

```
Query Image
     │
     ▼
┌─────────────┐
│   MegaLoc   │  "Where in the city could this be?"
│  Retrieval  │  
└─────┬───────┘
      │  Top 500 candidates
      ▼
┌─────────────┐
│   MASt3R    │  "Is this actually the same place?"
│   Matching  │  
└─────┬───────┘
      │  Scored candidates
      ▼
┌─────────────┐
│   Spatial   │  "Which cluster of matches is most trustworthy?"
│  Consensus  │  
└─────┬───────┘
      │
      ▼
  📍 GPS Coordinates
```

## Datasets/APIs Used
- **MegaLoc:** Trained on six datasets covering diverse conditions (indoor, outdoor, day, night, and seasonal).
- **MASt3R:** 3D-aware dense matching model for geometric scene understanding.
- **Street-view panoramas:** Used for matching and verification.

## How to Run It
To run the application, execute the following file and use the provided GUI:

```bash
python test_super_copy.py
```
