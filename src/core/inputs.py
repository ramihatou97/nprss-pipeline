"""
Unified input specification for NeurosurgGuide pipeline.

Provides clean separation between three input sources:
1. TEXT - User provides complete step-by-step procedure
2. DOCUMENT - Extract procedure from uploaded file (PDF/DOCX/PPTX)
3. TOPIC - LLM generates comprehensive procedure from topic name

Usage:
    from neurosurg_guide.core.inputs import ProcedureInput, OutputConfig
    
    # Topic input (recommended)
    input = ProcedureInput.from_topic("ACDF C5-C6", provider="perplexity")
    
    # Document input
    input = ProcedureInput.from_document("procedure.pdf")
    
    # Text input
    input = ProcedureInput.from_text("Step 1: Position patient...")
"""

from enum import Enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union, List, Literal

# Import ProcedureRequest from models for backward compatibility
from .models import ProcedureRequest, GenerationResult


class InputType(str, Enum):
    """Type of input source for procedure generation."""
    TEXT = "text"           # User provides full procedure text
    DOCUMENT = "document"   # PDF/DOCX/PPTX to extract
    TOPIC = "topic"         # LLM generates procedure from topic


class LLMProvider(str, Enum):
    """LLM provider - used internally for cascade tracking."""
    PERPLEXITY = "perplexity"  # Stage 1: Primary generation
    GEMINI = "gemini"          # Stage 2: Enhancement
    CLAUDE = "claude"          # Fallback


class OutputFormat(str, Enum):
    """Output document format."""
    DOCX = "docx"
    PDF = "pdf"
    HTML = "html"


class OutputMode(str, Enum):
    """
    Output content mode - determines structure of generated content.
    
    STANDARD: Traditional prose-based surgical guide
    - Step descriptions in paragraph form
    - General safety notes
    - Standard image captions
    
    IMPECCABLE: 7-element structured format per substep
    - Standard Measurements
    - Trajectory Specification
    - Instrument Specification
    - THE MANEUVER (critical action)
    - Bailout Protocol (IF-THEN contingencies)
    - Danger Zone Cross-References
    - Visual Description
    
    The impeccable mode produces publication-quality surgical documentation
    suitable for training and reference.
    """
    STANDARD = "standard"
    IMPECCABLE = "impeccable"


@dataclass
class ProcedureInput:
    """
    Unified input specification for the pipeline.
    
    Three mutually exclusive input types:
    1. TEXT - User provides complete step-by-step procedure
    2. DOCUMENT - Extract procedure from uploaded file
    3. TOPIC - LLM cascade generates comprehensive procedure from topic name
    
    LLM Cascade (for TOPIC input):
    - Stage 1: Perplexity generates detailed procedure with citations
    - Stage 2: Gemini enhances with anatomical detail + safety
    - Fallback: Claude when others unavailable
    
    Attributes:
        input_type: Type of input (TEXT, DOCUMENT, or TOPIC)
        procedure_text: Complete procedure text (for TEXT input)
        document_path: Path to document file (for DOCUMENT input)
        topic: Procedure topic name (for TOPIC input)
        skip_enhancement: Skip Gemini enhancement (faster, less detail)
        anatomical_region: Optional hint for better results
    """
    input_type: InputType
    
    # For TEXT input
    procedure_text: Optional[str] = None
    
    # For DOCUMENT input
    document_path: Optional[Path] = None
    
    # For TOPIC input (LLM cascade)
    topic: Optional[str] = None
    skip_enhancement: bool = False  # Skip Gemini stage if True
    
    # Shared options
    anatomical_region: Optional[str] = None
    subspecialty: Optional[str] = None  # spine, cranial, vascular, functional, peripheral
    
    def __post_init__(self):
        """Validate input after initialization."""
        self.validate()
    
    # -------------------------------------------------------------------------
    # Factory Methods
    # -------------------------------------------------------------------------
    
    @classmethod
    def from_text(
        cls,
        text: str,
        anatomical_region: Optional[str] = None,
        subspecialty: Optional[str] = None,
    ) -> "ProcedureInput":
        """
        Create input from user-provided procedure text.
        
        Args:
            text: Complete procedure description with steps
            anatomical_region: Optional hint (e.g., "cervical_spine")
            subspecialty: Optional subspecialty hint
            
        Returns:
            ProcedureInput configured for text processing
            
        Example:
            input = ProcedureInput.from_text('''
                Step 1: Position patient supine
                Step 2: Make transverse incision at C5-C6 level
                ...
            ''')
        """
        return cls(
            input_type=InputType.TEXT,
            procedure_text=text.strip(),
            anatomical_region=anatomical_region,
            subspecialty=subspecialty,
        )
    
    @classmethod
    def from_document(
        cls,
        path: Union[str, Path],
        anatomical_region: Optional[str] = None,
        subspecialty: Optional[str] = None,
    ) -> "ProcedureInput":
        """
        Create input from PDF/DOCX/PPTX document.
        
        Args:
            path: Path to document file
            anatomical_region: Optional hint for better extraction
            subspecialty: Optional subspecialty hint
            
        Returns:
            ProcedureInput configured for document extraction
            
        Example:
            input = ProcedureInput.from_document(
                "OR_notes.pdf",
                anatomical_region="lumbar_spine"
            )
        """
        path = Path(path)
        
        # Validate file extension
        valid_extensions = {".pdf", ".docx", ".pptx", ".doc", ".ppt"}
        if path.suffix.lower() not in valid_extensions:
            raise ValueError(
                f"Unsupported document format: {path.suffix}. "
                f"Supported: {valid_extensions}"
            )
        
        return cls(
            input_type=InputType.DOCUMENT,
            document_path=path,
            anatomical_region=anatomical_region,
            subspecialty=subspecialty,
        )
    
    @classmethod
    def from_topic(
        cls,
        topic: str,
        anatomical_region: Optional[str] = None,
        subspecialty: Optional[str] = None,
        skip_enhancement: bool = False,
    ) -> "ProcedureInput":
        """
        Create input from topic name - LLM cascade generates full procedure.
        
        This is the recommended input method for comprehensive procedure
        generation. The LLM cascade will create a detailed step-by-step 
        breakdown including anatomical structures, instruments, and safety notes.
        
        LLM Cascade:
        1. Perplexity: Generates detailed procedure with citations
        2. Gemini: Enhances with anatomical detail + safety notes
        3. Claude: Fallback if others unavailable
        
        Args:
            topic: Procedure name (e.g., "ACDF C5-C6", "Lumbar Microdiscectomy")
            anatomical_region: Optional hint (e.g., "cervical_spine")
            subspecialty: Optional subspecialty hint
            skip_enhancement: Skip Gemini enhancement stage (faster but less detail)
        
        Returns:
            ProcedureInput configured for LLM cascade generation
            
        Example:
            input = ProcedureInput.from_topic(
                "Pterional Craniotomy for MCA Aneurysm Clipping",
                anatomical_region="middle_fossa",
                subspecialty="vascular"
            )
        """
        return cls(
            input_type=InputType.TOPIC,
            topic=topic.strip(),
            anatomical_region=anatomical_region,
            subspecialty=subspecialty,
            skip_enhancement=skip_enhancement,
        )
    
    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------
    
    def validate(self) -> None:
        """
        Validate input configuration.
        
        Raises:
            ValueError: If required fields are missing
            FileNotFoundError: If document path doesn't exist
        """
        if self.input_type == InputType.TEXT:
            if not self.procedure_text:
                raise ValueError("TEXT input requires procedure_text")
            if len(self.procedure_text) < 20:
                raise ValueError("procedure_text too short - provide complete steps")
                
        elif self.input_type == InputType.DOCUMENT:
            if not self.document_path:
                raise ValueError("DOCUMENT input requires document_path")
            if not self.document_path.exists():
                raise FileNotFoundError(f"Document not found: {self.document_path}")
                
        elif self.input_type == InputType.TOPIC:
            if not self.topic:
                raise ValueError("TOPIC input requires topic")
            if len(self.topic) < 3:
                raise ValueError("topic too short - provide descriptive procedure name")
    
    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------
    
    def get_description(self) -> str:
        """Get human-readable description of the input."""
        if self.input_type == InputType.TEXT:
            preview = self.procedure_text[:50] + "..." if len(self.procedure_text) > 50 else self.procedure_text
            return f"Text input: {preview}"
        elif self.input_type == InputType.DOCUMENT:
            return f"Document: {self.document_path.name}"
        else:
            return f"Topic: {self.topic} (via {self.llm_provider.value})"
    
    def to_dict(self) -> dict:
        """Convert to dictionary for logging/serialization."""
        return {
            "input_type": self.input_type.value,
            "topic": self.topic,
            "skip_enhancement": self.skip_enhancement,
            "document_path": str(self.document_path) if self.document_path else None,
            "has_text": bool(self.procedure_text),
            "anatomical_region": self.anatomical_region,
            "subspecialty": self.subspecialty,
        }

    def to_procedure_request(self) -> ProcedureRequest:
        """
        Convert to ProcedureRequest for use with the new ProcedureGenerator.

        Only works for TOPIC input type. For TEXT/DOCUMENT inputs, use the
        appropriate extraction pipeline first.

        Returns:
            ProcedureRequest configured for generation

        Raises:
            ValueError: If input_type is not TOPIC
        """
        if self.input_type != InputType.TOPIC:
            raise ValueError(
                f"Cannot convert {self.input_type.value} input to ProcedureRequest. "
                "Only TOPIC inputs can be converted. Extract procedure text first."
            )

        return ProcedureRequest(
            topic=self.topic,
            region_hint=self.anatomical_region,
            complexity="standard",
            custom_phases=None,
            target_level="attending"
        )


@dataclass
class OutputConfig:
    """
    Output configuration for the pipeline.
    
    Attributes:
        format: Output document format (docx, pdf, html)
        mode: Output content mode (standard or impeccable)
        images_per_step: Number of images per step (1-5)
        include_citations: Include source citations
        include_safety_notes: Include safety warnings
        include_instruments: Include instrument lists
        include_complications: Include complications section
        include_danger_zones: Include danger zone registry (impeccable mode)
        include_bailouts: Include bailout protocols (impeccable mode)
        template: Custom template path (optional)
    """
    format: OutputFormat = OutputFormat.DOCX
    mode: OutputMode = OutputMode.STANDARD
    images_per_step: int = 3
    include_citations: bool = True
    include_safety_notes: bool = True
    include_instruments: bool = True
    include_complications: bool = True
    
    # Impeccable mode specific
    include_danger_zones: bool = True       # Global danger zone registry
    include_bailouts: bool = True           # Bailout protocols per substep
    include_measurements: bool = True       # Standard measurements
    include_trajectories: bool = True       # Trajectory specifications
    include_visual_descriptions: bool = True  # Visual descriptions
    
    template: Optional[Path] = None
    output_dir: Optional[Path] = None
    
    def __post_init__(self):
        """Validate and convert types."""
        # Convert string format to enum
        if isinstance(self.format, str):
            self.format = OutputFormat(self.format.lower())
        
        # Convert string mode to enum
        if isinstance(self.mode, str):
            self.mode = OutputMode(self.mode.lower())
        
        # Validate images_per_step
        if not 1 <= self.images_per_step <= 5:
            raise ValueError("images_per_step must be between 1 and 5")
        
        # Convert paths
        if self.template and isinstance(self.template, str):
            self.template = Path(self.template)
        if self.output_dir and isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        
        # Auto-enable impeccable features when mode is IMPECCABLE
        if self.mode == OutputMode.IMPECCABLE:
            self.include_danger_zones = True
            self.include_bailouts = True
            self.include_measurements = True
            self.include_trajectories = True
            self.include_visual_descriptions = True
    
    @classmethod
    def default(cls) -> "OutputConfig":
        """Create default output configuration (standard mode)."""
        return cls()
    
    @classmethod
    def minimal(cls) -> "OutputConfig":
        """Create minimal output configuration (faster generation)."""
        return cls(
            mode=OutputMode.STANDARD,
            images_per_step=1,
            include_citations=False,
            include_complications=False,
        )
    
    @classmethod
    def comprehensive(cls) -> "OutputConfig":
        """Create comprehensive output configuration (publication quality)."""
        return cls(
            format=OutputFormat.PDF,
            mode=OutputMode.STANDARD,
            images_per_step=5,
            include_citations=True,
            include_safety_notes=True,
            include_instruments=True,
            include_complications=True,
        )
    
    @classmethod
    def impeccable(cls) -> "OutputConfig":
        """
        Create impeccable output configuration.
        
        Produces 7-element structured format per substep:
        1. Standard Measurements
        2. Trajectory Specification
        3. Instrument Specification
        4. THE MANEUVER
        5. Bailout Protocol
        6. Danger Zone Cross-References
        7. Visual Description
        """
        return cls(
            format=OutputFormat.DOCX,
            mode=OutputMode.IMPECCABLE,
            images_per_step=3,
            include_citations=True,
            include_safety_notes=True,
            include_instruments=True,
            include_complications=True,
            include_danger_zones=True,
            include_bailouts=True,
            include_measurements=True,
            include_trajectories=True,
            include_visual_descriptions=True,
        )
    
    def is_impeccable(self) -> bool:
        """Check if output mode is impeccable."""
        return self.mode == OutputMode.IMPECCABLE


# =============================================================================
# Convenience Functions
# =============================================================================

def quick_generate(topic: str, skip_enhancement: bool = False) -> tuple:
    """
    Quick helper to create input/output configs for standard mode.
    
    Args:
        topic: Procedure name
        skip_enhancement: Skip Gemini enhancement (faster)
        
    Returns:
        Tuple of (ProcedureInput, OutputConfig)
        
    Example:
        input, output = quick_generate("ACDF C5-C6")
        result = pipeline.run(input=input, output=output)
    """
    return (
        ProcedureInput.from_topic(topic, skip_enhancement=skip_enhancement),
        OutputConfig.default(),
    )


def quick_impeccable(topic: str, anatomical_region: Optional[str] = None) -> tuple:
    """
    Quick helper to create input/output configs for impeccable mode.

    Produces publication-quality 7-element structured output:
    1. Standard Measurements
    2. Trajectory Specification
    3. Instrument Specification
    4. THE MANEUVER (critical action)
    5. Bailout Protocol (IF-THEN contingencies)
    6. Danger Zone Cross-References
    7. Visual Description

    Args:
        topic: Procedure name
        anatomical_region: Optional anatomical hint

    Returns:
        Tuple of (ProcedureInput, OutputConfig)

    Example:
        input, output = quick_impeccable("Pterional Craniotomy for MCA Aneurysm")
        result = pipeline.run(input=input, output=output)
    """
    return (
        ProcedureInput.from_topic(
            topic,
            anatomical_region=anatomical_region,
            skip_enhancement=False,  # Always use full cascade for impeccable
        ),
        OutputConfig.impeccable(),
    )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Enums
    "InputType",
    "LLMProvider",
    "OutputFormat",
    "OutputMode",
    # Input/Output configs
    "ProcedureInput",
    "OutputConfig",
    # From models (re-exported for convenience)
    "ProcedureRequest",
    "GenerationResult",
    # Convenience functions
    "quick_generate",
    "quick_impeccable",
]
