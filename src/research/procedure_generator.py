"""
Procedure Generator - Async Multi-LLM Cascade for Surgical Procedure Generation

Pipeline:
1. PERPLEXITY (sonar-deep-research) - Literature discovery with citations
2. GEMINI (2.0-flash-exp) - Structure into ~100 steps
3. CLAUDE (claude-sonnet-4) - Rich synthesis with image anchors

Features:
- Async/await for pipeline compatibility
- Retry with exponential backoff
- File-based caching (24-hour TTL)
- Progress callbacks
- Validation with warnings (non-blocking)

Usage:
    generator = ProcedureGenerator()
    result = await generator.generate("Pterional Craniotomy for MCA Aneurysm")
"""

import os
import json
import logging
import asyncio
import hashlib
from dataclasses import dataclass, field
from typing import Optional, Callable, Any, Union
from datetime import datetime

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log
)

from .prompts import (
    format_perplexity_prompt,
    format_gemini_prompt,
    format_claude_prompt,
    format_single_model_prompt
)
from .utils import (
    extract_image_anchors,
    generate_search_queries,
    compute_metrics,
    validate_procedure,
    parse_json_response,
    generate_cache_key
)
from .cache import ProcedureCache

from ..core.models import (
    Procedure,
    ProcedureRequest,
    GenerationResult
)

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class GeneratorConfig:
    """Configuration for procedure generation."""

    # API Keys (from environment)
    perplexity_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("PERPLEXITY_API_KEY")
    )
    gemini_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    )
    anthropic_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )

    # Model selection
    perplexity_model: str = "sonar-deep-research"
    gemini_model: str = "gemini-2.0-flash-exp"
    claude_model: str = "claude-sonnet-4-20250514"

    # Generation settings
    target_steps: int = 100
    target_images: int = 100
    max_retries: int = 3

    # Token limits
    perplexity_max_tokens: int = 8000
    gemini_max_tokens: int = 16000
    claude_max_tokens: int = 64000

    # Caching
    cache_enabled: bool = True
    cache_ttl_hours: int = 24

    def to_dict(self) -> dict:
        """Convert to dict for hashing (excluding API keys)"""
        return {
            "perplexity_model": self.perplexity_model,
            "gemini_model": self.gemini_model,
            "claude_model": self.claude_model,
            "target_steps": self.target_steps,
            "target_images": self.target_images,
        }

    def get_hash(self) -> str:
        """Get config hash for caching"""
        config_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:12]


# Default configuration
DEFAULT_CONFIG = GeneratorConfig()


# =============================================================================
# API Client Initialization
# =============================================================================

def get_perplexity_client(api_key: str):
    """Get OpenAI-compatible client for Perplexity"""
    try:
        from openai import OpenAI
        return OpenAI(
            api_key=api_key,
            base_url="https://api.perplexity.ai"
        )
    except ImportError:
        logger.warning("openai package required for Perplexity: pip install openai")
        return None


def get_gemini_client(api_key: str, model: str):
    """Get Gemini GenerativeModel"""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        return genai.GenerativeModel(model)
    except ImportError:
        logger.warning("google-generativeai required: pip install google-generativeai")
        return None


def get_anthropic_client(api_key: str):
    """Get Anthropic client"""
    try:
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        logger.warning("anthropic package required: pip install anthropic")
        return None


# =============================================================================
# Main Generator Class
# =============================================================================

class ProcedureGenerator:
    """
    Async multi-LLM cascade for surgical procedure generation.

    Pipeline:
    1. Perplexity: Literature discovery with web search + citations
    2. Gemini: Structure into ~100 steps with visual moments
    3. Claude: Rich synthesis with image anchors for BiomedCLIP

    Features:
    - Async/await throughout
    - Retry with exponential backoff (3 attempts)
    - File-based caching (24-hour TTL)
    - Progress callbacks
    - Validation with warnings (non-blocking)
    """

    def __init__(
        self,
        config: Optional[GeneratorConfig] = None,
        cache_enabled: Optional[bool] = None
    ):
        """
        Initialize the generator.

        Args:
            config: Generator configuration
            cache_enabled: Override config.cache_enabled
        """
        self.config = config or GeneratorConfig()

        # Override cache setting if provided
        if cache_enabled is not None:
            self.config.cache_enabled = cache_enabled

        # Initialize cache
        self.cache = ProcedureCache(
            ttl_hours=self.config.cache_ttl_hours
        ) if self.config.cache_enabled else None

        # Lazy-loaded clients
        self._perplexity_client = None
        self._gemini_client = None
        self._claude_client = None

    # -------------------------------------------------------------------------
    # Client Properties (Lazy Loading)
    # -------------------------------------------------------------------------

    @property
    def perplexity_client(self):
        if self._perplexity_client is None and self.config.perplexity_api_key:
            self._perplexity_client = get_perplexity_client(self.config.perplexity_api_key)
        return self._perplexity_client

    @property
    def gemini_client(self):
        if self._gemini_client is None and self.config.gemini_api_key:
            self._gemini_client = get_gemini_client(
                self.config.gemini_api_key,
                self.config.gemini_model
            )
        return self._gemini_client

    @property
    def claude_client(self):
        if self._claude_client is None and self.config.anthropic_api_key:
            self._claude_client = get_anthropic_client(self.config.anthropic_api_key)
        return self._claude_client

    # -------------------------------------------------------------------------
    # Main Generation Method
    # -------------------------------------------------------------------------

    async def generate(
        self,
        request: Union[ProcedureRequest, str],
        mode: str = "auto",
        on_progress: Optional[Callable[[str, str], None]] = None
    ) -> GenerationResult:
        """
        Generate procedure documentation.

        Args:
            request: ProcedureRequest or procedure topic string
            mode: "cascade" | "single" | "auto"
            on_progress: Optional callback (stage, status)

        Returns:
            GenerationResult with procedure, metrics, warnings
        """
        # Normalize request
        if isinstance(request, str):
            request = ProcedureRequest(topic=request)

        topic = request.topic
        config_hash = self.config.get_hash()

        # Check cache
        if self.cache:
            cached = self.cache.get(topic, config_hash)
            if cached:
                logger.info(f"Using cached result for: {topic}")
                return self._result_from_cache(cached)

        # Select mode
        if mode == "auto":
            has_cascade = all([
                self.perplexity_client,
                self.gemini_client,
                self.claude_client
            ])
            mode = "cascade" if has_cascade else "single"

        # Run generation
        if mode == "cascade":
            result = await self._generate_cascade(request, on_progress)
        else:
            result = await self._generate_single(request, on_progress)

        # Cache result
        if self.cache and result.procedure_json:
            self.cache.set(topic, config_hash, result.to_dict())

        return result

    # -------------------------------------------------------------------------
    # Cascade Generation
    # -------------------------------------------------------------------------

    async def _generate_cascade(
        self,
        request: ProcedureRequest,
        on_progress: Optional[Callable] = None
    ) -> GenerationResult:
        """Full three-stage cascade"""
        timestamps = {"start": datetime.now().isoformat()}
        raw_outputs = {}
        warnings = []

        def progress(stage: str, status: str):
            if on_progress:
                on_progress(stage, status)
            logger.info(f"[{stage}] {status}")

        # Stage 1: Perplexity
        progress("perplexity", "starting literature discovery")

        try:
            perplexity_output = await self._call_perplexity(request)
            raw_outputs["perplexity"] = perplexity_output
            timestamps["perplexity_complete"] = datetime.now().isoformat()
            progress("perplexity", f"complete ({len(perplexity_output)} chars)")
        except Exception as e:
            logger.error(f"Perplexity failed: {e}")
            warnings.append(f"Perplexity stage failed: {e}")
            # Fall back to single-model
            return await self._generate_single(request, on_progress)

        # Stage 2: Gemini
        progress("gemini", f"structuring into steps ({request.complexity} complexity)")

        try:
            gemini_output = await self._call_gemini(
                perplexity_output,
                complexity=request.complexity,
                target_level=request.target_level
            )
            raw_outputs["gemini"] = gemini_output
            timestamps["gemini_complete"] = datetime.now().isoformat()
            progress("gemini", f"complete ({len(gemini_output)} chars)")
        except Exception as e:
            logger.error(f"Gemini failed: {e}")
            warnings.append(f"Gemini stage failed: {e}")
            # Try direct Claude with perplexity output
            gemini_output = perplexity_output

        # Stage 3: Claude
        progress("claude", f"synthesizing with image anchors ({request.target_level} level)")

        try:
            claude_output = await self._call_claude(
                gemini_output,
                complexity=request.complexity,
                target_level=request.target_level
            )
            raw_outputs["claude"] = claude_output
            timestamps["claude_complete"] = datetime.now().isoformat()
            progress("claude", f"complete ({len(claude_output)} chars)")
        except Exception as e:
            logger.error(f"Claude failed: {e}")
            return GenerationResult(
                procedure=None,
                procedure_json={},
                image_queries=[],
                metrics={},
                warnings=[f"Claude stage failed: {e}"],
                raw_outputs=raw_outputs,
                timestamps=timestamps
            )

        # Parse and package - pass complexity/target_level for context-aware validation
        return self._package_result(
            claude_output, raw_outputs, timestamps, warnings,
            complexity=request.complexity,
            target_level=request.target_level
        )

    # -------------------------------------------------------------------------
    # Single-Model Generation
    # -------------------------------------------------------------------------

    async def _generate_single(
        self,
        request: ProcedureRequest,
        on_progress: Optional[Callable] = None
    ) -> GenerationResult:
        """Single-model generation with Claude"""
        timestamps = {"start": datetime.now().isoformat()}
        raw_outputs = {}
        warnings = ["Using single-model generation (no cascade)"]

        def progress(stage: str, status: str):
            if on_progress:
                on_progress(stage, status)
            logger.info(f"[{stage}] {status}")

        progress("claude", f"generating procedure (single model, {request.complexity} complexity)")

        prompt = format_single_model_prompt(
            request.topic,
            request.region_hint,
            complexity=request.complexity,
            target_level=request.target_level
        )

        try:
            loop = asyncio.get_event_loop()

            # Use streaming for large token requests (Anthropic requirement)
            def stream_response():
                full_text = ""
                with self.claude_client.messages.stream(
                    model=self.config.claude_model,
                    max_tokens=self.config.claude_max_tokens,
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    for text in stream.text_stream:
                        full_text += text
                return full_text

            claude_output = await loop.run_in_executor(None, stream_response)
            raw_outputs["claude"] = claude_output
            timestamps["complete"] = datetime.now().isoformat()
            progress("claude", f"complete ({len(claude_output)} chars)")

        except Exception as e:
            logger.error(f"Claude single-model failed: {e}")
            return GenerationResult(
                procedure=None,
                procedure_json={},
                image_queries=[],
                metrics={},
                warnings=[f"Generation failed: {e}"],
                raw_outputs=raw_outputs,
                timestamps=timestamps
            )

        return self._package_result(
            claude_output, raw_outputs, timestamps, warnings,
            complexity=request.complexity,
            target_level=request.target_level
        )

    # -------------------------------------------------------------------------
    # LLM Call Methods (with Retry)
    # -------------------------------------------------------------------------

    async def _call_perplexity(self, request: ProcedureRequest) -> str:
        """Stage 1: Literature discovery with retry"""

        @retry(
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential(multiplier=1, min=4, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING)
        )
        async def _call():
            prompt = format_perplexity_prompt(
                request.topic,
                request.region_hint,
                complexity=request.complexity,
                target_level=request.target_level
            )

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.perplexity_client.chat.completions.create(
                    model=self.config.perplexity_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a neurosurgical literature researcher. Prioritize Rhoton studies, JNS, and Neurosurgery journal sources. Include ALL measurements in mm and degrees."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=self.config.perplexity_max_tokens
                )
            )
            return response.choices[0].message.content

        return await _call()

    async def _call_gemini(
        self,
        perplexity_output: str,
        complexity: str = "standard",
        target_level: str = "fellow"
    ) -> str:
        """Stage 2: Structure into steps with retry"""

        @retry(
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential(multiplier=1, min=4, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING)
        )
        async def _call():
            prompt = format_gemini_prompt(
                perplexity_output,
                complexity=complexity,
                target_level=target_level
            )

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.gemini_client.generate_content(
                    prompt,
                    generation_config={
                        "temperature": 0.2,
                        "max_output_tokens": self.config.gemini_max_tokens
                    }
                )
            )
            return response.text

        return await _call()

    async def _call_claude(
        self,
        gemini_output: str,
        complexity: str = "standard",
        target_level: str = "fellow"
    ) -> str:
        """Stage 3: Rich synthesis with retry (uses streaming for large requests)"""

        @retry(
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential(multiplier=1, min=4, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING)
        )
        async def _call():
            prompt = format_claude_prompt(
                gemini_output,
                complexity=complexity,
                target_level=target_level
            )

            loop = asyncio.get_event_loop()

            # Use streaming for large token requests (Anthropic requirement)
            def stream_response():
                full_text = ""
                with self.claude_client.messages.stream(
                    model=self.config.claude_model,
                    max_tokens=self.config.claude_max_tokens,
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    for text in stream.text_stream:
                        full_text += text
                return full_text

            response = await loop.run_in_executor(None, stream_response)
            return response

        return await _call()

    # -------------------------------------------------------------------------
    # Result Packaging
    # -------------------------------------------------------------------------

    def _package_result(
        self,
        claude_output: str,
        raw_outputs: dict,
        timestamps: dict,
        warnings: list,
        complexity: str = "standard",
        target_level: str = "fellow"
    ) -> GenerationResult:
        """Parse output and package result"""

        # Parse JSON
        procedure_json = parse_json_response(claude_output)

        if not procedure_json:
            return GenerationResult(
                procedure=None,
                procedure_json={},
                image_queries=[],
                metrics={},
                warnings=warnings + ["Failed to parse JSON from output"],
                raw_outputs=raw_outputs,
                timestamps=timestamps
            )

        # Create Procedure object
        try:
            procedure = Procedure.from_dict(procedure_json)
        except Exception as e:
            logger.warning(f"Could not create Procedure object: {e}")
            procedure = None
            warnings.append(f"Procedure object creation failed: {e}")

        # Extract image queries for Phase 2
        image_anchors = extract_image_anchors(procedure_json)
        image_queries = generate_search_queries(image_anchors)

        # Compute metrics
        metrics = compute_metrics(procedure_json)

        # Validate (warnings only) - context-aware thresholds
        validation = validate_procedure(
            procedure_json,
            complexity=complexity,
            target_level=target_level
        )
        warnings.extend(validation.get("warnings", []))

        logger.info(f"Generated {metrics.get('total_steps', 0)} steps, {metrics.get('total_image_anchors', 0)} image anchors")

        return GenerationResult(
            procedure=procedure,
            procedure_json=procedure_json,
            image_queries=image_queries,
            metrics=metrics,
            warnings=warnings,
            raw_outputs=raw_outputs,
            timestamps=timestamps
        )

    def _result_from_cache(self, cached: dict) -> GenerationResult:
        """Create GenerationResult from cached data"""
        procedure_json = cached.get("procedure_json", {})

        try:
            procedure = Procedure.from_dict(procedure_json)
        except Exception:
            procedure = None

        return GenerationResult(
            procedure=procedure,
            procedure_json=procedure_json,
            image_queries=cached.get("image_queries", []),
            metrics=cached.get("metrics", {}),
            warnings=cached.get("warnings", []),
            raw_outputs={},
            timestamps=cached.get("timestamps", {}),
            cached=True
        )


# =============================================================================
# Sync Wrapper
# =============================================================================

class ProcedureGeneratorSync:
    """Synchronous wrapper for ProcedureGenerator."""

    def __init__(self, config: Optional[GeneratorConfig] = None):
        self._async_generator = ProcedureGenerator(config)

    def generate(
        self,
        topic: str,
        region_hint: Optional[str] = None,
        mode: str = "auto"
    ) -> GenerationResult:
        """Synchronously generate procedure."""
        request = ProcedureRequest(topic=topic, region_hint=region_hint)
        return asyncio.run(
            self._async_generator.generate(request, mode=mode)
        )


# =============================================================================
# Convenience Functions
# =============================================================================

async def generate_procedure(
    topic: str,
    region_hint: Optional[str] = None,
    mode: str = "auto",
    on_progress: Optional[Callable] = None
) -> GenerationResult:
    """
    Quick function to generate a surgical procedure.

    Args:
        topic: Procedure name (e.g., "ACDF C5-C6")
        region_hint: Optional anatomical region hint
        mode: "cascade" | "single" | "auto"
        on_progress: Optional progress callback

    Returns:
        GenerationResult

    Example:
        result = await generate_procedure("Pterional Craniotomy for MCA Aneurysm")
        print(f"Generated {result.metrics['total_steps']} steps")
    """
    generator = ProcedureGenerator()
    request = ProcedureRequest(topic=topic, region_hint=region_hint)
    return await generator.generate(request, mode=mode, on_progress=on_progress)


def generate_procedure_sync(
    topic: str,
    region_hint: Optional[str] = None,
    mode: str = "auto"
) -> GenerationResult:
    """Synchronous version of generate_procedure."""
    return asyncio.run(generate_procedure(topic, region_hint, mode))


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    if len(sys.argv) < 2:
        print("Usage: python procedure_generator.py 'Pterional Craniotomy'")
        sys.exit(1)

    topic = sys.argv[1]
    print(f"Generating procedure for: {topic}")
    print("=" * 60)

    def progress(stage, status):
        print(f"  [{stage}] {status}")

    try:
        result = asyncio.run(generate_procedure(topic, on_progress=progress))

        print("\n" + "=" * 60)
        print("RESULT")
        print("=" * 60)
        print(f"Steps: {result.metrics.get('total_steps', 0)}")
        print(f"Image Anchors: {result.metrics.get('total_image_anchors', 0)}")
        print(f"Danger Zones: {result.metrics.get('danger_zones', 0)}")
        print(f"Warnings: {len(result.warnings)}")
        for w in result.warnings:
            print(f"  - {w}")

        # Save output
        output_path = f"output_{topic.replace(' ', '_')[:30]}.json"
        with open(output_path, 'w') as f:
            json.dump(result.procedure_json, f, indent=2)
        print(f"\nSaved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
