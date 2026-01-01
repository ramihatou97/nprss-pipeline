"""
Research Module - LLM cascade for procedure generation.

Provides async 3-stage cascade: Perplexity → Gemini → Claude

Usage:
    from src.research import ProcedureGenerator, GeneratorConfig

    generator = ProcedureGenerator()
    result = await generator.generate("ACDF C5-C6")

    # Access results
    procedure = result.procedure
    image_queries = result.image_queries
    metrics = result.metrics
"""

from .procedure_generator import (
    ProcedureGenerator,
    GeneratorConfig,
    generate_procedure,
)

from .prompts import (
    PERPLEXITY_PROMPT,
    GEMINI_PROMPT,
    CLAUDE_PROMPT,
    CLAUDE_SINGLE_PROMPT,
    VISUAL_VOCABULARY,
    VISUAL_VOCABULARY_PROMPT,
    get_prompts,
    format_perplexity_prompt,
    format_gemini_prompt,
    format_claude_prompt,
    format_single_model_prompt,
)

from .utils import (
    extract_image_anchors,
    generate_search_queries,
    compute_metrics,
    validate_procedure,
    parse_json_response,
    generate_cache_key,
    flatten_for_docx,
    extract_measurements,
)

from .cache import (
    ProcedureCache,
    get_default_cache,
    cache_result,
    get_cached,
)

__all__ = [
    # Generator
    "ProcedureGenerator",
    "GeneratorConfig",
    "generate_procedure",
    # Prompts
    "PERPLEXITY_PROMPT",
    "GEMINI_PROMPT",
    "CLAUDE_PROMPT",
    "CLAUDE_SINGLE_PROMPT",
    "VISUAL_VOCABULARY",
    "VISUAL_VOCABULARY_PROMPT",
    "get_prompts",
    "format_perplexity_prompt",
    "format_gemini_prompt",
    "format_claude_prompt",
    "format_single_model_prompt",
    # Utilities
    "extract_image_anchors",
    "generate_search_queries",
    "compute_metrics",
    "validate_procedure",
    "parse_json_response",
    "generate_cache_key",
    "flatten_for_docx",
    "extract_measurements",
    # Cache
    "ProcedureCache",
    "get_default_cache",
    "cache_result",
    "get_cached",
]
