#!/usr/bin/env python3
"""
STEP 2: INDEX LIBRARY WITH BIOMEDCLIP

Computes BiomedCLIP embeddings for all images in the library
and builds SQLite index for fast semantic search.

Run after: node scripts/01_build_library.js

Usage:
    python scripts/02_index_library.py                    # Standard
    python scripts/02_index_library.py --rebuild          # Force rebuild
    python scripts/02_index_library.py --batch-size 64    # Larger batches (needs GPU)
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Index image library with BiomedCLIP')
    parser.add_argument('--library', '-l', default='./image_library',
                        help='Image library directory')
    parser.add_argument('--rebuild', action='store_true',
                        help='Rebuild index even if exists')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for embedding computation')
    parser.add_argument('--device', default='auto',
                        help='Device: auto, cuda, mps, cpu')
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print('╔═══════════════════════════════════════════════════════════╗')
    print('║                                                           ║')
    print('║     STEP 2: INDEX LIBRARY WITH BIOMEDCLIP                 ║')
    print('║                                                           ║')
    print('╚═══════════════════════════════════════════════════════════╝')
    print()
    print(f'  Library: {args.library}')
    print(f'  Batch size: {args.batch_size}')
    print(f'  Device: {args.device}')
    print(f'  Rebuild: {args.rebuild}')
    print()
    
    # Check library exists
    if not Path(args.library).exists():
        print('ERROR: Image library not found!')
        print('Run first: node scripts/01_build_library.js')
        return 1
    
    # Check for metadata files (3 formats supported)
    has_metadata = False
    for root, dirs, files in os.walk(args.library):
        # Format 1 & 2: _metadata.json or _master_metadata.json
        if '_metadata.json' in files or '_master_metadata.json' in files:
            has_metadata = True
            break
        # Format 3: Per-image JSON files (e.g., image.png.json)
        for f in files:
            if f.endswith('.json') and not f.startswith('_'):
                # Check if it's a per-image metadata file
                potential_image = f[:-5]  # Remove .json
                if any(potential_image.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.webp', '.gif']):
                    has_metadata = True
                    break
        if has_metadata:
            break

    if not has_metadata:
        print('ERROR: No metadata files found in library!')
        print('Supported formats:')
        print('  1. _metadata.json in subdirectories')
        print('  2. _master_metadata.json in library root')
        print('  3. Per-image {filename}.json files')
        return 1
    
    try:
        from library.biomedclip_indexer import BiomedCLIPIndexer, IndexConfig
        
        config = IndexConfig(
            library_dir=args.library,
            batch_size=args.batch_size,
            device=args.device,
        )
        
        indexer = BiomedCLIPIndexer(config)
        indexer.build_index(rebuild=args.rebuild)
        
        print()
        print('╔═══════════════════════════════════════════════════════════╗')
        print('║                   INDEXING COMPLETE                       ║')
        print('╠═══════════════════════════════════════════════════════════╣')
        print('║  Index: ./image_library/index.sqlite                      ║')
        print('║  Embeddings: ./image_library/embeddings.npy               ║')
        print('╠═══════════════════════════════════════════════════════════╣')
        print('║  Next step:                                               ║')
        print('║    python scripts/03_generate_chapter.py --topic "..."    ║')
        print('╚═══════════════════════════════════════════════════════════╝')
        
        return 0
        
    except ImportError as e:
        print(f'ERROR: Missing dependency: {e}')
        print('Install with: pip install torch transformers open_clip_torch')
        return 1
    except Exception as e:
        print(f'ERROR: Indexing failed: {e}')
        logging.exception('Indexing error')
        return 1


if __name__ == '__main__':
    sys.exit(main())
