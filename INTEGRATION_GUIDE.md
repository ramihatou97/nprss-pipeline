# NeurosurgGuide + Neuro Image Pipeline: Complete Integration Guide

## Overview

This guide integrates two complementary systems into a unified **Impeccable Illustrated Chapter Generator**:

1. **NeurosurgGuide** (Python): LLM cascade for procedure generation + BiomedCLIP semantic matching
2. **Neuro Image Pipeline** (Node.js): Multi-source surgical image scraping

**End Result**: Generate publication-quality, fully illustrated surgical chapters from a single procedure name.

---

## Integration Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         UNIFIED PIPELINE                                     │
│                                                                             │
│  INPUT: "Pterional Craniotomy for MCA Aneurysm"                            │
│                              │                                              │
│                              ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PHASE 1: PROCEDURE GENERATION (NeurosurgGuide)                     │   │
│  │                                                                      │   │
│  │  Perplexity → Gemini → Claude (fallback)                            │   │
│  │                              │                                       │   │
│  │                              ▼                                       │   │
│  │  ImpeccableProcedure with VisualDescription per substep             │   │
│  └──────────────────────────────┬──────────────────────────────────────┘   │
│                                 │                                           │
│                                 ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PHASE 2: IMAGE ACQUISITION (Image Pipeline)                        │   │
│  │                                                                      │   │
│  │  ┌─────────────┐    Query      ┌─────────────────────────────────┐  │   │
│  │  │   Query     │  Generator    │     PRE-INDEXED LIBRARY         │  │   │
│  │  │ Generator   │───────────────│  (SQLite + BiomedCLIP vectors)  │  │   │
│  │  │  (Claude)   │               │                                  │  │   │
│  │  └─────────────┘               │  atlas/ rhoton/ sketchfab/ pmc/ │  │   │
│  │        │                       └─────────────┬───────────────────┘  │   │
│  │        │                                     │                       │   │
│  │        │ If gaps found                       │ Fast retrieval        │   │
│  │        ▼                                     │ (~100ms)              │   │
│  │  ┌─────────────────────────────┐            │                       │   │
│  │  │   ON-DEMAND SCRAPER         │            │                       │   │
│  │  │   (Node.js/Playwright)      │────────────┤                       │   │
│  │  │                             │            │                       │   │
│  │  │  Atlas/Rhoton/Sketchfab/PMC │            │                       │   │
│  │  └─────────────────────────────┘            │                       │   │
│  └─────────────────────────────────────────────┼───────────────────────┘   │
│                                                │                            │
│                                                ▼                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PHASE 3: SEMANTIC MATCHING (BiomedCLIP + Impeccable Scoring)       │   │
│  │                                                                      │   │
│  │  For each substep:                                                   │   │
│  │    - Match visual.expected_view against image embeddings            │   │
│  │    - Score landmark overlap                                          │   │
│  │    - Score danger zone relevance                                     │   │
│  │    - Rank by composite score                                         │   │
│  │    - Select top 3-5 images                                           │   │
│  └──────────────────────────────────────────────┬──────────────────────┘   │
│                                                 │                           │
│                                                 ▼                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PHASE 4: DOCUMENT ASSEMBLY (python-docx)                           │   │
│  │                                                                      │   │
│  │  - Title page with procedure overview                                │   │
│  │  - Danger Zone Registry (with anatomical images)                     │   │
│  │  - Step-by-step with 7-element format                               │   │
│  │  - Images with semantic captions                                     │   │
│  │  - Appendices (equipment, references)                                │   │
│  └──────────────────────────────────────────────┬──────────────────────┘   │
│                                                 │                           │
│                                                 ▼                           │
│  OUTPUT: Pterional_Craniotomy_Impeccable.docx                              │
│          (~50 pages, ~100 images, publication-ready)                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
unified_pipeline/
├── INTEGRATION_GUIDE.md
├── package.json
├── requirements.txt
├── config.yaml
│
├── src/
│   ├── __init__.py
│   ├── core/                    # Data models
│   ├── research/                # LLM cascade
│   ├── scraper/                 # Image scraping
│   ├── library/                 # Pre-indexed images
│   ├── matching/                # BiomedCLIP + ranking
│   ├── document/                # DOCX generation
│   └── pipeline/                # Orchestration
│
├── scripts/
│   ├── build_library.py
│   ├── index_embeddings.py
│   └── generate_chapter.py
│
├── image_library/               # Pre-built (one-time)
│   ├── index.sqlite
│   ├── embeddings.npy
│   └── images/
│
└── output/
```

---

## Implementation Steps

### Step 1: Dependencies
### Step 2: Configuration
### Step 3: Python↔Node.js Bridge
### Step 4: Image Library System
### Step 5: BiomedCLIP Indexer
### Step 6: Query Generator
### Step 7: Impeccable Matcher
### Step 8: Document Builder
### Step 9: Unified Pipeline
### Step 10: CLI Scripts

See individual files for implementation details.

---

## Quick Start

```bash
# One-time setup
npm install && pip install -e .
python scripts/build_library.py --all-sources
python scripts/index_embeddings.py

# Generate chapters
python scripts/generate_chapter.py --topic "ACDF C5-C6" --mode impeccable
```
