# Step-by-Step Integration Guide
## NeurosurgGuide + Neuro Image Pipeline → Unified Illustrated Chapter Generator

---

## Executive Summary

| Step | Action | Time | Output |
|------|--------|------|--------|
| 1 | Setup environment | 10 min | Dependencies installed |
| 2 | Copy source files | 5 min | Unified directory structure |
| 3 | Configure API keys | 2 min | .env file |
| 4 | Build image library | 2-4 hrs | Pre-indexed images |
| 5 | Index with BiomedCLIP | 30 min | Embeddings computed |
| 6 | Generate first chapter | 5 min | .docx output |

---

## Step 1: Environment Setup

### 1.1 Create Project Directory

```bash
mkdir -p unified_pipeline
cd unified_pipeline
```

### 1.2 Install Node.js Dependencies

```bash
# Create package.json
cat > package.json << 'EOF'
{
  "name": "unified-neurosurg-pipeline",
  "version": "2.0.0",
  "dependencies": {
    "playwright": "^1.40.0",
    "playwright-extra": "^4.3.6",
    "puppeteer-extra-plugin-stealth": "^2.11.2"
  }
}
EOF

# Install
npm install
npx playwright install chromium
```

### 1.3 Install Python Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install core dependencies
pip install anthropic google-generativeai openai
pip install python-docx Pillow PyMuPDF
pip install torch transformers open_clip_torch
pip install aiosqlite aiohttp aiofiles httpx
pip install pyyaml pydantic click python-dotenv tenacity tqdm rich
pip install numpy scipy opencv-python imagehash
```

### 1.4 Verify Installation

```bash
python -c "import anthropic; import torch; from docx import Document; print('✓ All dependencies installed')"
node -e "require('playwright'); console.log('✓ Playwright ready')"
```

---

## Step 2: Create Directory Structure

### 2.1 Create Folders

```bash
mkdir -p src/{core,research,scraper,library,matching,document,pipeline}
mkdir -p scripts
mkdir -p image_library/images/{atlas,rhoton,sketchfab,pmc}
mkdir -p output
```

### 2.2 Copy Existing Files

```bash
# From NeurosurgGuide (if you have it)
cp /path/to/neurosurgguide/inputs.py src/core/
cp /path/to/neurosurgguide/impeccable.py src/core/
cp /path/to/neurosurgguide/procedure_generator.py src/research/

# From Neuro Image Pipeline
cp /path/to/scraper.js src/scraper/
```

### 2.3 Create __init__.py Files

```bash
touch src/__init__.py
touch src/core/__init__.py
touch src/research/__init__.py
touch src/scraper/__init__.py
touch src/library/__init__.py
touch src/matching/__init__.py
touch src/document/__init__.py
touch src/pipeline/__init__.py
```

---

## Step 3: Configure API Keys

### 3.1 Create .env File

```bash
cat > .env << 'EOF'
# LLM APIs
ANTHROPIC_API_KEY=sk-ant-xxxxx
GOOGLE_API_KEY=AIzaxxxxx
PERPLEXITY_API_KEY=pplx-xxxxx

# Optional
OPENAI_API_KEY=sk-xxxxx
EOF
```

### 3.2 Create Config Loader

```python
# src/core/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")
    
    LIBRARY_PATH = Path("./image_library")
    OUTPUT_PATH = Path("./output")
    
    # Scraper settings
    PAGE_CONCURRENCY = 4
    DOWNLOAD_CONCURRENCY = 10
    
    # Matching weights
    WEIGHTS = {
        "semantic_similarity": 0.25,
        "landmark_overlap": 0.20,
        "danger_zone_relevance": 0.15,
        "source_credibility": 0.15,
        "image_quality": 0.10,
        "instrument_visibility": 0.10,
        "is_3d_bonus": 0.05,
    }
```

---

## Step 4: Build Image Library (One-Time)

### 4.1 Run Comprehensive Scrape

This scrapes all sources and takes 2-4 hours:

```bash
# Option A: Using Node.js directly
node -e "
const { NeuroImageScraper } = require('./src/scraper/scraper.js');

(async () => {
    const scraper = new NeuroImageScraper({
        baseDir: './image_library/images',
        pageConcurrency: 4,
        downloadConcurrency: 10
    });
    
    await scraper.init();
    
    await scraper.scrapeAll({
        atlasTopics: [],  // Empty = all topics
        pmcTopics: [
            'circle of willis anatomy',
            'pterional craniotomy',
            'anterior cervical discectomy',
            'lumbar microdiscectomy',
            'skull base surgical anatomy'
        ],
        sketchfabMax: 200
    });
    
    await scraper.close();
})();
"
```

### 4.2 Alternative: Targeted Scrape (Faster)

For testing, scrape specific topics only:

```bash
node -e "
const { NeuroImageScraper } = require('./src/scraper/scraper.js');

(async () => {
    const scraper = new NeuroImageScraper({
        baseDir: './image_library/images',
        pageConcurrency: 2
    });
    
    await scraper.init();
    
    // Just one source for testing
    await scraper.scrapeNeurosurgicalAtlas(['pterional craniotomy']);
    
    await scraper.close();
})();
"
```

### 4.3 Index Images into SQLite

```python
# scripts/index_images.py
import asyncio
import json
from pathlib import Path
import sys
sys.path.insert(0, 'src')

from library.image_library import ImageLibrary

async def index_all():
    library = ImageLibrary("./image_library")
    await library.load()
    
    images_dir = Path("./image_library/images")
    indexed = 0
    
    for source_dir in images_dir.iterdir():
        if not source_dir.is_dir():
            continue
        
        source = source_dir.name
        print(f"Indexing {source}...")
        
        # Find all images
        for ext in ['jpg', 'jpeg', 'png', 'webp']:
            for img_file in source_dir.glob(f"**/*.{ext}"):
                # Get description from metadata if available
                meta_file = img_file.parent / "_metadata.json"
                description = ""
                
                if meta_file.exists():
                    try:
                        with open(meta_file) as f:
                            meta = json.load(f)
                            for img in meta.get("images", []):
                                if img.get("filename") == img_file.name:
                                    description = img.get("description", "")
                                    break
                    except:
                        pass
                
                try:
                    await library.add_image(
                        filepath=str(img_file),
                        source=source,
                        description=description,
                        section=img_file.parent.name,
                        is_3d_model="sketchfab" in source.lower()
                    )
                    indexed += 1
                except Exception as e:
                    print(f"  Warning: {img_file.name}: {e}")
    
    stats = await library.get_stats()
    print(f"\n✓ Indexed {indexed} images")
    print(f"  By source: {stats.get('by_source', {})}")
    
    await library.close()

asyncio.run(index_all())
```

Run it:

```bash
python scripts/index_images.py
```

---

## Step 5: Compute BiomedCLIP Embeddings

### 5.1 Create Indexing Script

```python
# scripts/compute_embeddings.py
import asyncio
import sys
sys.path.insert(0, 'src')

from library.image_library import ImageLibrary
from library.biomedclip_indexer import BiomedCLIPIndexer

async def compute_embeddings():
    print("Loading library...")
    library = ImageLibrary("./image_library")
    await library.load()
    
    stats = await library.get_stats()
    print(f"Library has {stats['total_images']} images")
    print(f"Embeddings already computed: {stats['embeddings_count']}")
    
    if stats['embeddings_count'] >= stats['total_images']:
        print("All embeddings already computed!")
        await library.close()
        return
    
    print("\nLoading BiomedCLIP model (this may take a minute)...")
    indexer = BiomedCLIPIndexer(batch_size=32)
    
    print("Computing embeddings...")
    
    def progress(current, total):
        pct = current / total * 100
        print(f"\r  Progress: {current}/{total} ({pct:.1f}%)", end="", flush=True)
    
    indexed = await indexer.index_library(library, progress_callback=progress)
    
    print(f"\n\n✓ Computed {indexed} embeddings")
    
    await library.close()

asyncio.run(compute_embeddings())
```

### 5.2 Run Embedding Computation

```bash
python scripts/compute_embeddings.py
```

Expected output:
```
Loading library...
Library has 1247 images
Embeddings already computed: 0

Loading BiomedCLIP model (this may take a minute)...
Computing embeddings...
  Progress: 1247/1247 (100.0%)

✓ Computed 1247 embeddings
```

---

## Step 6: Generate Your First Chapter

### 6.1 Create Generation Script

```python
# scripts/generate_chapter.py
import asyncio
import argparse
import logging
import sys
sys.path.insert(0, 'src')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

async def generate(topic: str, mode: str = "impeccable"):
    from pipeline.chapter_generator import ChapterGenerator
    
    generator = ChapterGenerator(
        library_path="./image_library",
        output_dir="./output"
    )
    
    result = await generator.generate(
        topic=topic,
        mode=mode,
        images_per_substep=3
    )
    
    await generator.close()
    
    if result.success:
        print(f"\n{'='*60}")
        print(f"✓ SUCCESS")
        print(f"{'='*60}")
        print(f"Document: {result.document_path}")
        print(f"Steps: {result.total_steps}")
        print(f"Substeps: {result.total_substeps}")
        print(f"Images: {result.total_images}")
        print(f"Time: {result.total_time:.1f}s")
    else:
        print(f"\n✗ FAILED: {result.errors}")
    
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", "-t", required=True)
    parser.add_argument("--mode", "-m", default="impeccable",
                       choices=["standard", "deep_research", "impeccable"])
    args = parser.parse_args()
    
    asyncio.run(generate(args.topic, args.mode))

if __name__ == "__main__":
    main()
```

### 6.2 Generate a Chapter

```bash
# Full impeccable chapter
python scripts/generate_chapter.py --topic "Pterional Craniotomy for MCA Aneurysm"

# Quick standard chapter
python scripts/generate_chapter.py --topic "ACDF C5-C6" --mode standard
```

---

## Quick Reference: File Locations

After completing all steps, your directory should look like:

```
unified_pipeline/
├── .env                          # API keys
├── package.json                  # Node dependencies
├── requirements.txt              # Python dependencies
│
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py             # Configuration loader
│   │   ├── inputs.py             # Input models (from NeurosurgGuide)
│   │   └── impeccable.py         # 7-element models (from NeurosurgGuide)
│   │
│   ├── research/
│   │   ├── __init__.py
│   │   └── procedure_generator.py # LLM cascade (from NeurosurgGuide)
│   │
│   ├── scraper/
│   │   ├── __init__.py
│   │   ├── scraper.js            # Node scraper (from Image Pipeline)
│   │   └── scraper_bridge.py     # Python↔Node bridge
│   │
│   ├── library/
│   │   ├── __init__.py
│   │   ├── image_library.py      # SQLite + embeddings index
│   │   ├── biomedclip_indexer.py # Embedding computation
│   │   └── query_generator.py    # Visual desc → queries
│   │
│   ├── matching/
│   │   ├── __init__.py
│   │   └── impeccable_matcher.py # 7-component scoring
│   │
│   ├── document/
│   │   ├── __init__.py
│   │   └── impeccable_builder.py # Word doc generation
│   │
│   └── pipeline/
│       ├── __init__.py
│       └── chapter_generator.py  # Main orchestrator
│
├── scripts/
│   ├── build_library.py          # One-time library build
│   ├── index_images.py           # Index scraped images
│   ├── compute_embeddings.py     # BiomedCLIP embeddings
│   └── generate_chapter.py       # Chapter generation CLI
│
├── image_library/                # Pre-indexed images
│   ├── index.sqlite              # Metadata database
│   ├── embeddings.npy            # BiomedCLIP vectors
│   └── images/
│       ├── neurosurgicalatlas/
│       ├── rhoton/
│       ├── sketchfab/
│       └── pmc/
│
└── output/                       # Generated chapters
    └── *.docx
```

---

## Troubleshooting

### Issue: "Scraper not found"

```bash
# Ensure scraper.js exists
ls src/scraper/scraper.js

# If missing, copy from original location
cp /path/to/original/scraper.js src/scraper/
```

### Issue: "BiomedCLIP model download fails"

```bash
# Pre-download the model
python -c "
from open_clip import create_model_from_pretrained
model, preprocess = create_model_from_pretrained(
    'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
)
print('Model downloaded successfully')
"
```

### Issue: "No images matched"

```bash
# Check library stats
python -c "
import asyncio
from src.library.image_library import ImageLibrary

async def check():
    lib = ImageLibrary('./image_library')
    await lib.load()
    print(await lib.get_stats())
    await lib.close()

asyncio.run(check())
"
```

### Issue: "CUDA out of memory"

```python
# Force CPU mode in biomedclip_indexer.py
import torch
_device = torch.device("cpu")  # Force CPU
```

---

## Performance Benchmarks

| Operation | Time | Notes |
|-----------|------|-------|
| Library build (all sources) | 2-4 hours | One-time |
| BiomedCLIP indexing (1000 images) | 20-30 min | One-time |
| Chapter generation | 3-5 min | Per procedure |
| Image matching | ~100ms | Per substep |

---

## Next Steps

1. **Customize matching weights** in `src/core/config.py`
2. **Add more PMC topics** for better coverage
3. **Create custom danger zone templates** per procedure type
4. **Integrate with EPA tracking** for education metrics
