#!/usr/bin/env python3
"""
STEP 3: GENERATE ILLUSTRATED CHAPTER

Generates a fully illustrated Impeccable surgical chapter:
1. LLM Cascade generates procedure with 7-element format
2. Images matched from pre-indexed library
3. Publication-quality DOCX output

Usage:
    python scripts/03_generate_chapter.py --topic "Pterional Craniotomy"
    python scripts/03_generate_chapter.py --topic "ACDF C5-C6" --output ./output

Note: Use 'python main.py generate' for the preferred CLI interface.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import asyncio
import logging


async def main():
    parser = argparse.ArgumentParser(
        description='Generate illustrated Impeccable surgical chapter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --topic "Pterional Craniotomy for MCA Aneurysm"
  %(prog)s --topic "ACDF C5-C6" --region cervical_spine
  %(prog)s --topic "Lumbar Microdiscectomy L4-L5" --images-per-substep 5
        """
    )
    
    parser.add_argument('--topic', '-t', required=True,
                        help='Procedure topic (e.g., "Pterional Craniotomy")')
    parser.add_argument('--output', '-o', default=None,
                        help='Output filename (auto-generated if not specified)')
    parser.add_argument('--region', '-r', default=None,
                        help='Anatomical region hint (e.g., skull_base, cervical_spine)')
    parser.add_argument('--library', '-l', default='./image_library',
                        help='Image library directory')
    parser.add_argument('--images-per-substep', type=int, default=3,
                        help='Number of images per substep (1-5)')
    parser.add_argument('--no-scraping', action='store_true',
                        help='Disable on-demand scraping for gaps')
    parser.add_argument('--skip-enhancement', action='store_true',
                        help='Skip Gemini enhancement (faster but less detailed)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Validate
    if args.images_per_substep < 1 or args.images_per_substep > 5:
        print('ERROR: --images-per-substep must be between 1 and 5')
        return 1
    
    print('╔═══════════════════════════════════════════════════════════╗')
    print('║                                                           ║')
    print('║     STEP 3: GENERATE ILLUSTRATED CHAPTER                  ║')
    print('║                                                           ║')
    print('╚═══════════════════════════════════════════════════════════╝')
    print()
    print(f'  Topic: {args.topic}')
    print(f'  Region: {args.region or "auto-detect"}')
    print(f'  Images/substep: {args.images_per_substep}')
    print(f'  Library: {args.library}')
    print(f'  On-demand scraping: {"disabled" if args.no_scraping else "enabled"}')
    print()
    
    # Check for API keys
    missing_keys = []
    if not os.getenv('ANTHROPIC_API_KEY'):
        missing_keys.append('ANTHROPIC_API_KEY')
    
    if missing_keys:
        print('WARNING: Missing API keys:')
        for key in missing_keys:
            print(f'  - {key}')
        print()
        print('Set them with:')
        for key in missing_keys:
            print(f'  export {key}="your-key-here"')
        print()
    
    # Check library
    if not os.path.exists(args.library):
        print('WARNING: Image library not found!')
        print('Chapter will be generated without images.')
        print('To build library: node scripts/01_build_library.js')
        print()
    elif not os.path.exists(os.path.join(args.library, 'index.sqlite')):
        print('WARNING: Library not indexed!')
        print('Run: python scripts/02_index_library.py')
        print()
    
    try:
        from pathlib import Path
        from src.pipeline import UnifiedPipeline, PipelineConfig

        # Determine library path
        library_path = Path(args.library) if os.path.exists(args.library) else None

        config = PipelineConfig(
            library_path=library_path,
            output_dir=Path(args.output) if args.output else Path("output"),
            max_images_per_step=args.images_per_substep,
        )

        pipeline = UnifiedPipeline(config=config)

        def on_progress(msg: str):
            print(f"  {msg}")

        result = await pipeline.generate_chapter(
            topic=args.topic,
            on_progress=on_progress,
        )

        print()
        print('=' * 60)

        if result.success:
            print('  GENERATION COMPLETE')
            print('=' * 60)
            print()
            print(f'  Output: {result.output_path}')
            print()
            print('  Statistics:')
            print(f'    Phases:    {result.phases_count}')
            print(f'    Steps:     {result.steps_count}')
            print(f'    Substeps:  {result.substeps_count}')
            print(f'    Images:    {result.images_matched}')
            print(f'    Danger Zones: {result.danger_zones_count}')
            print(f'    Element Completeness: {result.element_completeness:.0%}')
            print()
            print(f'  Time: {result.total_time:.1f} seconds')
            print(f'    Phase 1: {result.phase1_time:.1f}s')
            print(f'    Phase 3: {result.phase3_time:.1f}s')
            print(f'    Phase 4: {result.phase4_time:.1f}s')

            if result.warnings:
                print()
                print('  Warnings:')
                for warning in result.warnings:
                    print(f'    - {warning}')

            return 0
        else:
            print('  GENERATION FAILED')
            print('=' * 60)
            print()
            print(f'  Error: {result.error}')
            return 1
            
    except ImportError as e:
        print(f'ERROR: Missing dependency: {e}')
        print()
        print('Install dependencies with:')
        print('  pip install -r requirements.txt --break-system-packages')
        return 1
    except Exception as e:
        print(f'ERROR: Generation failed: {e}')
        logging.exception('Generation error')
        return 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
