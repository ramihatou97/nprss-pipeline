"""
ImpeccableMatcher V3: Semantic + Tiered Visual Verification

Extends V2 with:
1. Semantic target selection (checks mandatory structures using synonym matching)
2. Sequential verification (BiomedCLIP fast pass → VLM deep pass)
3. Detailed audit trail for debugging and transparency

Verification Tiers:
- Score < 0.55: Reject immediately (no verification)
- Score 0.55-0.70: BiomedCLIP embedding verification (~50ms)
- Score 0.70-0.80: VLM verification for critical structures (~3s)
- Score > 0.80: Accept immediately (no verification)

Usage:
    from visual_verifier import VisualVerifier
    
    matcher = ImpeccableMatcherV3(
        library=image_library,
        indexer=biomedclip_indexer,
        vlm_client=openai_client,  # Optional
        procedure_type="far_lateral"
    )
    
    results = await matcher.match_substep(substep)
"""

import logging
import numpy as np
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class MatchScoreV3:
    """Extended match score with verification audit trail."""
    # Base scores (from V2)
    semantic_similarity: float = 0.0
    landmark_overlap: float = 0.0
    danger_zone_relevance: float = 0.0
    source_credibility: float = 0.0
    image_quality: float = 0.0
    instrument_visibility: float = 0.0
    is_3d_bonus: float = 0.0
    phase_relevance: float = 0.0
    
    # Weighted total
    total: float = 0.0
    
    # Verification audit trail (NEW in V3)
    verification_method: str = "none"  # "none", "biomedclip", "vlm"
    verification_target: Optional[str] = None
    verification_boost: float = 0.0
    vlm_confidence: Optional[str] = None  # "clear", "partial", "absent", "uncertain"
    
    # Detail tracking
    landmark_match_details: List[Dict] = field(default_factory=list)


class ImpeccableMatcherV3:
    """
    Phase 3 matcher with tiered visual verification.
    """
    
    # Default weights (can be adjusted per procedure)
    DEFAULT_WEIGHTS = {
        "semantic_similarity": 0.22,
        "landmark_overlap": 0.17,
        "danger_zone_relevance": 0.13,
        "source_credibility": 0.13,
        "image_quality": 0.10,
        "instrument_visibility": 0.08,
        "is_3d_bonus": 0.05,
        "phase_relevance": 0.12,
    }
    
    def __init__(
        self,
        library,
        indexer,
        landmark_matcher=None,
        instrument_matcher=None,
        visual_verifier=None,
        weight_adjuster=None,
        procedure_type: Optional[str] = None,
        vlm_client=None
    ):
        """
        Args:
            library: ImageLibrary with indexed images
            indexer: BiomedCLIPIndexer for embeddings
            landmark_matcher: SemanticLandmarkMatcher (created if None)
            instrument_matcher: SemanticInstrumentMatcher (created if None)
            visual_verifier: VisualVerifier (created if None)
            weight_adjuster: ProcedureWeightAdjuster (created if None)
            procedure_type: Surgical approach type for weight adjustment
            vlm_client: Vision Language Model client (optional)
        """
        self.library = library
        self.indexer = indexer
        self.procedure_type = procedure_type
        
        # Import and create matchers
        from .landmark_semantic_matcher import SemanticLandmarkMatcher
        from .impeccable_enhancements import (
            SemanticInstrumentMatcher,
            DangerZoneRegistry,
            ProcedureWeightAdjuster,
            PROCEDURE_WEIGHT_PROFILES
        )
        from .visual_verifier import VisualVerifier
        
        self.landmark_matcher = landmark_matcher or SemanticLandmarkMatcher(
            indexer=indexer, ontology_only=True
        )
        self.instrument_matcher = instrument_matcher or SemanticInstrumentMatcher()
        self.dz_registry = DangerZoneRegistry()
        self.weight_adjuster = weight_adjuster or ProcedureWeightAdjuster()
        self.visual_verifier = visual_verifier or VisualVerifier(
            indexer=indexer, vlm_client=vlm_client
        )
        self.procedure_profiles = PROCEDURE_WEIGHT_PROFILES
        
        # Adjust weights for procedure type
        self.weights = self.DEFAULT_WEIGHTS.copy()
        if procedure_type:
            self.weights = self.weight_adjuster.adjust_weights(
                self.weights, procedure_type
            )
    
    def _compute_score(
        self,
        image,
        query_embedding: np.ndarray,
        visual_landmarks: List[str],
        danger_zone_refs: List[str],
        instrument: str,
        target_phase: Optional[str] = None
    ) -> MatchScoreV3:
        """
        Compute match score with tiered verification.
        """
        score = MatchScoreV3()
        
        # 1. SEMANTIC SIMILARITY (image embedding vs query)
        if hasattr(image, 'embedding_index') and image.embedding_index >= 0:
            img_emb = self.library.embeddings[image.embedding_index]
            score.semantic_similarity = float(np.dot(query_embedding, img_emb))
        
        # 2. LANDMARK OVERLAP (semantic matching)
        if visual_landmarks:
            image_landmarks = getattr(image, 'landmarks', []) or []
            if not image_landmarks:
                image_landmarks = self._extract_landmarks(image.description)
            
            text_score, details = self.landmark_matcher.compute_landmark_similarity(
                target_landmarks=visual_landmarks,
                image_landmarks=image_landmarks,
                return_details=True
            )
            score.landmark_overlap = text_score
            score.landmark_match_details = [
                {"target": d.target_landmark, "match": d.best_match, 
                 "type": d.match_type, "score": d.similarity_score}
                for d in details
            ]
        
        # 3. DANGER ZONE RELEVANCE
        if danger_zone_refs:
            image_landmarks = getattr(image, 'landmarks', []) or []
            score.danger_zone_relevance = self.dz_registry.compute_danger_zone_relevance(
                image_landmarks=image_landmarks,
                procedure_danger_zones=danger_zone_refs
            )
        
        # 4. SOURCE CREDIBILITY
        score.source_credibility = self._compute_source_credibility(image)
        
        # 5. IMAGE QUALITY
        score.image_quality = getattr(image, 'quality_score', 0.7)
        
        # 6. INSTRUMENT VISIBILITY
        if instrument:
            score.instrument_visibility = self.instrument_matcher.compute_instrument_visibility(
                target_instruments=[instrument],
                image_description=image.description or ""
            )
        
        # 7. 3D BONUS
        if getattr(image, 'is_3d_model', False):
            score.is_3d_bonus = 1.0
        
        # 8. PHASE RELEVANCE
        if target_phase:
            score.phase_relevance = self._compute_phase_relevance(image, target_phase)
        
        # --- TIERED VERIFICATION ---
        score = self._apply_tiered_verification(
            score, image, visual_landmarks
        )
        
        # Calculate weighted total
        score.total = sum(
            getattr(score, key) * weight
            for key, weight in self.weights.items()
            if hasattr(score, key)
        )
        
        return score
    
    def _apply_tiered_verification(
        self,
        score: MatchScoreV3,
        image,
        visual_landmarks: List[str]
    ) -> MatchScoreV3:
        """
        Apply tiered BiomedCLIP → VLM verification.
        """
        text_score = score.landmark_overlap
        final_score = text_score
        
        # 1. REJECT LOW CONFIDENCE
        if text_score < self.visual_verifier.REJECT_THRESHOLD:
            return score
        
        # 2. SMART TARGET SELECTION (Semantic)
        target_to_verify = self._select_verification_target(visual_landmarks)
        
        if not target_to_verify:
            return score
        
        # Get cached embedding if available
        cached_emb = None
        if hasattr(image, 'embedding_index') and image.embedding_index >= 0:
            if self.library.embeddings is not None:
                cached_emb = self.library.embeddings[image.embedding_index]
        
        # 3. TIER 1: BIOMEDCLIP VERIFICATION (Fast)
        if text_score < self.visual_verifier.BIOMED_CHECK_THRESHOLD:
            clip_score = self.visual_verifier.verify_via_embedding(
                target_landmark=target_to_verify,
                image_path=getattr(image, 'file_path', None),
                cached_embedding=cached_emb
            )
            
            if clip_score > self.visual_verifier.CLIP_CONFIDENCE_THRESHOLD:
                old_score = final_score
                final_score = max(final_score, clip_score)
                
                if final_score > old_score:
                    score.verification_method = "biomedclip"
                    score.verification_target = target_to_verify
                    score.verification_boost = final_score - old_score
        
        # 4. TIER 2: VLM VERIFICATION (Deep)
        # Trigger if score is in gray zone after BiomedCLIP
        if (self.visual_verifier.BIOMED_CHECK_THRESHOLD <= final_score 
            < self.visual_verifier.VLM_CHECK_THRESHOLD):
            
            image_path = getattr(image, 'file_path', None)
            if image_path:
                result = self.visual_verifier.verify_landmark_vlm(
                    image_path, target_to_verify
                )
                
                vlm_score = result.score
                
                # High confidence VLM overrides text
                if vlm_score >= 0.9 or vlm_score <= 0.2:
                    old_score = final_score
                    # Weighted: 70% VLM, 30% Text
                    final_score = (vlm_score * 0.7) + (text_score * 0.3)
                    
                    score.verification_method = "vlm"
                    score.verification_target = target_to_verify
                    score.vlm_confidence = result.confidence
                    score.verification_boost = final_score - old_score
                    
                elif vlm_score == 0.7:  # Partial
                    final_score = max(final_score, 0.70)
        
        score.landmark_overlap = final_score
        return score
    
    def _select_verification_target(self, visual_landmarks: List[str]) -> Optional[str]:
        """
        Select the most critical landmark to verify.
        Prioritizes mandatory structures for the procedure type.
        """
        if not visual_landmarks:
            return None
        
        # Check for mandatory structure match
        if self.procedure_type and self.procedure_type in self.procedure_profiles:
            profile = self.procedure_profiles[self.procedure_type]
            
            for mandatory in profile.mandatory_structures:
                for landmark in visual_landmarks:
                    if self.landmark_matcher._is_synonym(landmark, mandatory):
                        return landmark
        
        # Fallback to first landmark
        return visual_landmarks[0]
    
    def _compute_source_credibility(self, image) -> float:
        """Compute source credibility score."""
        source = getattr(image, 'source', '').lower()
        
        credibility_map = {
            'rhoton': 1.0,
            'atlas': 0.95,
            'textbook': 0.90,
            'pmc': 0.85,
            'pubmed': 0.85,
            'radiopaedia': 0.75,
            'web': 0.50,
        }
        
        for key, score in credibility_map.items():
            if key in source:
                return score
        
        return 0.60  # Default
    
    def _compute_phase_relevance(self, image, target_phase: str) -> float:
        """Compute phase relevance score."""
        image_phase = getattr(image, 'surgical_phase', None)
        
        if not image_phase:
            return 0.5
        
        if image_phase == target_phase:
            return 1.0
        
        # Adjacent phases
        phase_order = ['exposure', 'approach', 'dissection', 'core', 'closure']
        try:
            target_idx = phase_order.index(target_phase)
            image_idx = phase_order.index(image_phase)
            distance = abs(target_idx - image_idx)
            
            if distance == 1:
                return 0.5
            elif distance == 2:
                return 0.2
        except ValueError:
            pass
        
        return 0.0
    
    def _extract_landmarks(self, description: str) -> List[str]:
        """Extract potential landmarks from image description."""
        if not description:
            return []
        
        # Simple extraction - could be enhanced with NER
        landmarks = []
        desc_lower = description.lower()
        
        # Check for known anatomical terms
        anatomical_terms = [
            'artery', 'vein', 'nerve', 'fissure', 'sulcus', 'gyrus',
            'foramen', 'canal', 'sinus', 'cistern', 'nucleus', 'tract'
        ]
        
        words = desc_lower.split()
        for i, word in enumerate(words):
            for term in anatomical_terms:
                if term in word:
                    # Get surrounding context
                    start = max(0, i - 2)
                    end = min(len(words), i + 2)
                    phrase = ' '.join(words[start:end])
                    landmarks.append(phrase)
                    break
        
        return landmarks[:10]  # Limit


if __name__ == "__main__":
    print("ImpeccableMatcher V3 - Structure Test")
    print("=" * 50)
    
    # Test weight adjustment
    from impeccable_enhancements import ProcedureWeightAdjuster
    
    adjuster = ProcedureWeightAdjuster()
    
    base = ImpeccableMatcherV3.DEFAULT_WEIGHTS.copy()
    
    for proc in ["pterional", "far_lateral", "retrosigmoid"]:
        adjusted = adjuster.adjust_weights(base, proc)
        print(f"\n{proc.upper()}:")
        print(f"  landmark_overlap: {base['landmark_overlap']:.2f} → {adjusted['landmark_overlap']:.2f}")
        print(f"  danger_zone:      {base['danger_zone_relevance']:.2f} → {adjusted['danger_zone_relevance']:.2f}")
