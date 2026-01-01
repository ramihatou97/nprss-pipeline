"""
Unified Neurosurgical Pipeline

Integrates NeurosurgGuide (LLM cascade + BiomedCLIP) with 
Neuro Image Pipeline (multi-source scraping) for generating
publication-quality illustrated surgical chapters.

Usage:
    from unified_pipeline import ChapterGenerator
    
    generator = ChapterGenerator()
    result = await generator.generate(
        topic="Pterional Craniotomy for MCA Aneurysm",
        mode="impeccable"
    )
"""

__version__ = "2.0.0"
__author__ = "Neurosurgical Guide Team"

from .pipeline.chapter_generator import ChapterGenerator
from .core.inputs import ProcedureInput, OutputConfig
from .core.impeccable import ImpeccableSubstep, ImpeccableProcedure

__all__ = [
    "ChapterGenerator",
    "ProcedureInput",
    "OutputConfig",
    "ImpeccableSubstep",
    "ImpeccableProcedure",
]
