"""
Core Module

Data models and configuration for the unified pipeline.

Two model systems:
1. New image-optimized models (ImageAnchor, Step, Phase, Procedure)
2. Legacy impeccable models (ImpeccableProcedure, ImpeccableStep, etc.)
"""

# New image-optimized models
from .models import (
    ImageAnchor,
    DangerZone,
    Step,
    Phase,
    Procedure,
    ProcedureRequest,
    GenerationResult,
)

# Input/Output configuration
from .inputs import (
    ProcedureInput,
    OutputConfig,
    OutputMode,
    OutputFormat,
    InputType,
    LLMProvider,
    quick_generate,
    quick_impeccable,
)

# Legacy impeccable models (maintained for backward compatibility)
from .impeccable import (
    ImpeccableProcedure,
    ImpeccablePhase,
    ImpeccableStep,
    ImpeccableSubstep,
    VisualDescription,
    TheManeuver,
    Measurement,
    Trajectory,
    InstrumentSpec,
    BailoutProtocol,
    BailoutAction,
    DangerZone as ImpeccableDangerZone,
    DangerZoneSeverity,
    create_danger_zone,
    create_substep,
)

__all__ = [
    # New image-optimized models
    "ImageAnchor",
    "DangerZone",
    "Step",
    "Phase",
    "Procedure",
    "ProcedureRequest",
    "GenerationResult",
    # Input/Output configuration
    "ProcedureInput",
    "OutputConfig",
    "OutputMode",
    "OutputFormat",
    "InputType",
    "LLMProvider",
    "quick_generate",
    "quick_impeccable",
    # Legacy impeccable models
    "ImpeccableProcedure",
    "ImpeccablePhase",
    "ImpeccableStep",
    "ImpeccableSubstep",
    "VisualDescription",
    "TheManeuver",
    "Measurement",
    "Trajectory",
    "InstrumentSpec",
    "BailoutProtocol",
    "BailoutAction",
    "ImpeccableDangerZone",
    "DangerZoneSeverity",
    "create_danger_zone",
    "create_substep",
]
