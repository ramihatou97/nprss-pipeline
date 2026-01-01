"""
Visual Verifier Module for ImpeccableMatcher V3

Tiered verification system for ambiguous image matches:
1. BiomedCLIP Embedding (Fast, ~50ms) - First pass
2. VLM Analysis (Slow, ~3s) - Only for critical structures in gray zone

Usage:
    verifier = VisualVerifier(indexer=biomedclip_indexer, vlm_client=openai_client)
    
    # Fast verification
    score = verifier.verify_via_embedding(
        target_landmark="vertebral artery",
        cached_embedding=image.embedding
    )
    
    # Deep verification (only when needed)
    score = verifier.verify_landmark_vlm(image.file_path, "facial nerve")
"""

import logging
import numpy as np
from typing import Optional, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of visual verification."""
    score: float
    method: str  # "biomedclip", "vlm", "none"
    target: str
    confidence: str  # "clear", "partial", "absent", "uncertain"
    details: Optional[str] = None


class VisualVerifier:
    """
    Tiered verification system:
    1. BiomedCLIP Embedding (Fast, ~50ms)
    2. VLM Analysis (Slow, ~3s) - Only if needed
    """
    
    # Thresholds for the tiered logic
    REJECT_THRESHOLD = 0.55       # Below this, reject (text too weak)
    BIOMED_CHECK_THRESHOLD = 0.70 # Below this, try BiomedCLIP
    VLM_CHECK_THRESHOLD = 0.80    # Below this, try VLM for critical structures
    
    # BiomedCLIP confidence threshold
    CLIP_CONFIDENCE_THRESHOLD = 0.75
    
    def __init__(self, indexer=None, vlm_client=None):
        """
        Args:
            indexer: BiomedCLIP indexer for embedding-based verification
            vlm_client: Vision Language Model client (e.g., OpenAI GPT-4V)
        """
        self.indexer = indexer
        self.vlm_client = vlm_client
        
        # Cache for text embeddings (landmark queries)
        self._query_cache = {}

    def verify_via_embedding(
        self, 
        target_landmark: str, 
        image_path: Optional[str] = None,
        cached_embedding: Optional[np.ndarray] = None
    ) -> float:
        """
        FAST: Uses BiomedCLIP to check semantic similarity.
        Prioritizes cached_embedding if available to save compute.
        
        Args:
            target_landmark: Anatomical structure to verify
            image_path: Path to image file (fallback if no cached embedding)
            cached_embedding: Pre-computed image embedding from library
            
        Returns:
            Similarity score 0.0 to 1.0
        """
        if self.indexer is None:
            logger.warning("No indexer available for embedding verification")
            return 0.0
            
        try:
            # 1. Get Image Embedding
            if cached_embedding is not None:
                img_embedding = cached_embedding
            elif image_path:
                # Fallback: Encode from disk (~50-100ms)
                img_embedding = self.indexer.encode_image(image_path)
            else:
                logger.warning("No image embedding or path provided")
                return 0.0

            # 2. Get/Cache Query Embedding
            # "microsurgical view" prefix aligns text with visual domain
            query = f"microsurgical view of {target_landmark}"
            
            if query in self._query_cache:
                query_embedding = self._query_cache[query]
            else:
                query_embedding = self.indexer.encode_text(query)
                self._query_cache[query] = query_embedding
            
            # 3. Compute Cosine Similarity
            # Normalize if not already normalized
            img_norm = np.linalg.norm(img_embedding)
            if img_norm > 0:
                img_embedding = img_embedding / img_norm
                
            query_norm = np.linalg.norm(query_embedding)
            if query_norm > 0:
                query_embedding = query_embedding / query_norm
            
            similarity = float(np.dot(img_embedding, query_embedding))
            return max(0.0, min(1.0, similarity))

        except Exception as e:
            logger.warning(f"BiomedCLIP verification failed: {e}")
            return 0.0

    def verify_landmark_vlm(
        self, 
        image_path: str, 
        target_landmark: str
    ) -> VerificationResult:
        """
        SLOW: Uses VLM with 'Graduated Confidence' prompt.
        
        Args:
            image_path: Path to surgical image
            target_landmark: Anatomical structure to verify
            
        Returns:
            VerificationResult with score and confidence level:
            - 0.90 for CLEAR (unambiguous, central to view)
            - 0.70 for PARTIAL (visible but obscured or at edge)
            - 0.20 for ABSENT (definitely not visible)
            - 0.50 for UNCERTAIN (cannot determine)
        """
        if not self.vlm_client:
            return VerificationResult(
                score=0.50,
                method="vlm",
                target=target_landmark,
                confidence="unavailable",
                details="No VLM client configured"
            )

        prompt = f"""You are reviewing a neurosurgical operative photograph.

Target structure: '{target_landmark}'

Analyze step-by-step:
1. What surgical approach/phase does this appear to be?
2. What anatomical structures are clearly identifiable?
3. Is '{target_landmark}' visible?

Rate visibility as ONE of:
- CLEAR: Unambiguous, central to the operative view
- PARTIAL: Visible but obscured by blood/instrument or at periphery
- ABSENT: Definitely not visible in this image
- UNCERTAIN: Image quality or angle makes determination impossible

Format your final answer as: VISIBILITY: [CLEAR/PARTIAL/ABSENT/UNCERTAIN]

If UNCERTAIN, briefly explain why (blood obscuring, poor focus, ambiguous angle)."""
        
        try:
            # API call structure for OpenAI GPT-4V
            # Adapt this for your specific VLM client
            if hasattr(self.vlm_client, 'chat'):
                # OpenAI-style client
                response = self.vlm_client.chat.completions.create(
                    model="gpt-4-vision-preview",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"file://{image_path}"}
                                }
                            ]
                        }
                    ],
                    max_tokens=300
                )
                content = response.choices[0].message.content.upper()
            else:
                # Generic client with chat method
                content = self.vlm_client.chat(image=image_path, text=prompt)
                content = content.upper() if content else ""
            
            # Parse response
            if "VISIBILITY: CLEAR" in content or "VISIBILITY:CLEAR" in content:
                return VerificationResult(
                    score=0.90,
                    method="vlm",
                    target=target_landmark,
                    confidence="clear",
                    details="Structure clearly visible"
                )
            elif "VISIBILITY: PARTIAL" in content or "VISIBILITY:PARTIAL" in content:
                return VerificationResult(
                    score=0.70,
                    method="vlm",
                    target=target_landmark,
                    confidence="partial",
                    details="Structure partially visible"
                )
            elif "VISIBILITY: ABSENT" in content or "VISIBILITY:ABSENT" in content:
                return VerificationResult(
                    score=0.20,
                    method="vlm",
                    target=target_landmark,
                    confidence="absent",
                    details="Structure not visible"
                )
            else:
                return VerificationResult(
                    score=0.50,
                    method="vlm",
                    target=target_landmark,
                    confidence="uncertain",
                    details=content[:200] if content else "No clear determination"
                )
                
        except Exception as e:
            logger.error(f"VLM verification failed: {e}")
            return VerificationResult(
                score=0.50,
                method="vlm",
                target=target_landmark,
                confidence="error",
                details=str(e)
            )

    def should_verify(self, text_score: float, is_critical: bool = False) -> str:
        """
        Determine which verification tier to use.
        
        Args:
            text_score: Initial text/semantic match score
            is_critical: Whether the target structure is mandatory for the procedure
            
        Returns:
            "none", "biomedclip", or "vlm"
        """
        if text_score < self.REJECT_THRESHOLD:
            return "none"
        elif text_score < self.BIOMED_CHECK_THRESHOLD:
            return "biomedclip"
        elif text_score < self.VLM_CHECK_THRESHOLD and is_critical:
            return "vlm"
        else:
            return "none"


# =============================================================================
# MOCK VLM CLIENT FOR TESTING
# =============================================================================

class MockVLMClient:
    """Mock VLM client for testing without API calls."""
    
    def __init__(self, default_response: str = "VISIBILITY: PARTIAL"):
        self.default_response = default_response
        self.call_count = 0
        
    def chat(self, image: str, text: str) -> str:
        """Simulate VLM response."""
        self.call_count += 1
        return self.default_response


if __name__ == "__main__":
    print("Visual Verifier Test")
    print("=" * 50)
    
    # Test thresholds
    verifier = VisualVerifier()
    
    test_scores = [0.40, 0.55, 0.65, 0.75, 0.85]
    print("\nVerification tier selection:")
    for score in test_scores:
        tier = verifier.should_verify(score, is_critical=True)
        print(f"  Score {score:.2f} → {tier}")
    
    # Test mock VLM
    print("\nMock VLM test:")
    mock_client = MockVLMClient("VISIBILITY: CLEAR")
    verifier_with_vlm = VisualVerifier(vlm_client=mock_client)
    result = verifier_with_vlm.verify_landmark_vlm("/fake/path.jpg", "facial nerve")
    print(f"  Result: {result.confidence} (score: {result.score})")
