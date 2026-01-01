"""
Pipeline Module

Main orchestration for chapter generation.

Provides:
- UnifiedPipeline: New orchestrator wiring Phase 1, 3, 4
- ChapterGenerator: Legacy orchestrator (backwards compatibility)

Usage:
    from src.pipeline import UnifiedPipeline

    pipeline = UnifiedPipeline()
    result = await pipeline.generate_chapter(
        topic="Pterional Craniotomy",
        output_dir="output/"
    )
"""

# New unified orchestrator (recommended)
from .unified_orchestrator import (
    UnifiedPipeline,
    PipelineConfig,
    PipelineResult,
    generate_chapter,
    generate_chapter_sync,
)

# Legacy orchestrator (backwards compatibility)
from .chapter_generator import ChapterGenerator, GenerationResult

__all__ = [
    # New (recommended)
    "UnifiedPipeline",
    "PipelineConfig",
    "PipelineResult",
    "generate_chapter",
    "generate_chapter_sync",
    # Legacy
    "ChapterGenerator",
    "GenerationResult",
]
