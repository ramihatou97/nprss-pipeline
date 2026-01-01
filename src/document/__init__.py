"""
Document Module - Phase 4 Document Assembly
============================================

Publication-quality Word document generation for surgical procedures.

Components:
    - V1 Builder (legacy): ImpeccableDocumentBuilder
    - V2 Builder (production): OptimalImpeccableBuilder
    - Data Models: ImpeccableProcedure, ImpeccableSubstep, etc.
    - Adapter: Phase 1/3 -> Phase 4 conversion
    - Orchestrator: End-to-end document pipeline

Usage:
    # Simple: From Phase 1/3 outputs
    from src.document import build_document
    result = await build_document(generation_result, match_report, "output.docx")

    # Full pipeline: From topic string
    from src.document import generate_and_build
    result = await generate_and_build("Far Lateral Approach", output_dir="output/")

    # Direct: From ImpeccableProcedure
    from src.document import build_from_impeccable
    result = await build_from_impeccable(procedure, image_assignments, "output.docx")

    # Low-level: Use builder directly
    from src.document import OptimalImpeccableBuilder
    builder = OptimalImpeccableBuilder()
    await builder.build(procedure, image_assignments, output_path)
"""

# V1 Builder (legacy - backwards compatibility)
from .impeccable_builder import ImpeccableDocumentBuilder

# V2 Builder (production)
from .builder_v2 import (
    OptimalImpeccableBuilder,
    EquipmentCategorizer,
    DocumentTheme,
    THEME,
    build_impeccable_document,
    # OXML helpers
    set_cell_shading,
    add_cell_left_border,
    add_native_toc,
    get_severity_color,
    get_severity_bg,
    get_severity_emoji,
)

# Data Models (7-element format)
from .models import (
    # Procedure structure
    ImpeccableProcedure,
    ImpeccablePhase,
    ImpeccableStep,
    ImpeccableSubstep,
    # Components
    DangerZone,
    DangerZoneSeverity,
    Measurement,
    Trajectory,
    InstrumentSpec,
    TheManeuver,
    BailoutProtocol,
    BailoutAction,
    VisualDescription,
    # Helpers
    create_danger_zone,
    create_substep,
)

# Adapter (Phase 1/3 -> Phase 4 conversion)
from .adapter import (
    Phase1ToImpeccableAdapter,
    AdapterResult,
    adapt_for_document_builder,
)

# Orchestrator (end-to-end pipeline)
from .orchestrator import (
    DocumentOrchestrator,
    DocumentConfig,
    BuildResult,
    # Convenience functions
    build_document,
    build_document_sync,
    generate_and_build,
    build_from_impeccable,
)

__version__ = "2.0.0"
__author__ = "NPRSS Pipeline"

__all__ = [
    # V1 Builder (legacy)
    "ImpeccableDocumentBuilder",

    # V2 Builder (production)
    "OptimalImpeccableBuilder",
    "EquipmentCategorizer",
    "DocumentTheme",
    "THEME",
    "build_impeccable_document",

    # OXML helpers
    "set_cell_shading",
    "add_cell_left_border",
    "add_native_toc",
    "get_severity_color",
    "get_severity_bg",
    "get_severity_emoji",

    # Data Models
    "ImpeccableProcedure",
    "ImpeccablePhase",
    "ImpeccableStep",
    "ImpeccableSubstep",
    "DangerZone",
    "DangerZoneSeverity",
    "Measurement",
    "Trajectory",
    "InstrumentSpec",
    "TheManeuver",
    "BailoutProtocol",
    "BailoutAction",
    "VisualDescription",
    "create_danger_zone",
    "create_substep",

    # Adapter
    "Phase1ToImpeccableAdapter",
    "AdapterResult",
    "adapt_for_document_builder",

    # Orchestrator
    "DocumentOrchestrator",
    "DocumentConfig",
    "BuildResult",
    "build_document",
    "build_document_sync",
    "generate_and_build",
    "build_from_impeccable",
]
