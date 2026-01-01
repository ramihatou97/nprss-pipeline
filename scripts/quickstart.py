#!/usr/bin/env python3
"""
Quick Start Demo

Demonstrates the unified pipeline with a simple example.
Run: python scripts/quickstart.py

This script:
1. Creates a minimal test procedure data structure
2. Creates mock image assignments
3. Builds a Word document using OptimalImpeccableBuilder
"""

import asyncio
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


async def quickstart():
    """Run quick demonstration of the unified pipeline."""

    print("=" * 60)
    print("  UNIFIED PIPELINE - QUICK START DEMO")
    print("=" * 60)
    print()

    # Step 1: Create test data models
    print("[1/4] Creating test procedure...")

    from src.document.models import (
        ImpeccableProcedure, ImpeccablePhase, ImpeccableStep,
        ImpeccableSubstep, VisualDescription, TheManeuver,
        DangerZone, DangerZoneSeverity, InstrumentSpec
    )
    
    # Create a minimal test procedure
    substep1 = ImpeccableSubstep(
        number="1.1",
        title="Skin Incision",
        visual=VisualDescription(
            expected_view="Linear incision along planned trajectory",
            landmarks=["skin markings", "midline"],
            color_cues="Pink/red skin edges",
            warning_signs=["Excessive bleeding", "Irregular edges"]
        ),
        the_maneuver=TheManeuver(
            action="Make linear incision",
            instrument="15-blade scalpel",
            technique="Single smooth pass through skin",
            endpoint="Full thickness through dermis"
        ),
        instruments=[
            InstrumentSpec(name="15-blade scalpel", type="cutting"),
            InstrumentSpec(name="Adson forceps", type="grasping"),
        ]
    )
    
    substep2 = ImpeccableSubstep(
        number="1.2",
        title="Subperiosteal Dissection",
        visual=VisualDescription(
            expected_view="Exposed bone surface with periosteal flaps reflected",
            landmarks=["periosteum", "bone surface", "muscle attachments"],
            color_cues="White glistening bone, pink periosteum",
            warning_signs=["Torn periosteum", "Bleeding from muscle"]
        ),
        the_maneuver=TheManeuver(
            action="Elevate periosteum",
            instrument="Penfield #1 dissector",
            technique="Gentle sweeping motion in subperiosteal plane",
            endpoint="Clean bone exposure to planned extent"
        ),
        instruments=[
            InstrumentSpec(name="Penfield #1 dissector", type="dissecting"),
            InstrumentSpec(name="Periosteal elevator", type="dissecting"),
        ]
    )
    
    step1 = ImpeccableStep(
        number="1",
        title="Approach and Exposure",
        substeps=[substep1, substep2]
    )
    
    phase1 = ImpeccablePhase(
        name="Approach Phase",
        steps=[step1],
        overview="Initial exposure of surgical field"
    )
    
    dz1 = DangerZone(
        id="DZ1",
        name="Superficial Vasculature",
        location="Subcutaneous layer",
        contents=["Superficial veins", "Small arteries"],
        consequence="Excessive bleeding, hematoma formation",
        recognition="Visible blue veins through skin, pulsatile vessels",
        avoidance="Identify and cauterize before incision",
        severity=DangerZoneSeverity.LOW,
        referenced_by=["1.1"]
    )
    
    procedure = ImpeccableProcedure(
        name="Sample Procedure Demo",
        indication="Demonstration purposes",
        surgical_approach="standard",
        anatomical_region="test",
        phases=[phase1],
        danger_zones=[dz1],
        equipment_checklist=["15-blade scalpel", "Penfield #1", "Periosteal elevator", "Bovie cautery"]
    )
    
    print(f"  Created procedure with {len(procedure.get_all_substeps())} substeps")

    # Step 2: Create mock image assignments (since we have no real images)
    print("[2/4] Creating mock image assignments...")

    # For demo, we use empty assignments (no real images)
    image_assignments = {}

    print(f"  No images in demo mode (library not required)")

    # Step 3: Build document (without actual images for demo)
    print("[3/4] Building document...")

    from src.document.builder_v2 import OptimalImpeccableBuilder

    output_path = Path("./output/demo_chapter.docx")
    output_path.parent.mkdir(exist_ok=True)

    builder = OptimalImpeccableBuilder()

    # Build the document (async method)
    doc_path = await builder.build(
        procedure=procedure,
        image_assignments=image_assignments,
        output_path=str(output_path)
    )

    print(f"  Document created: {doc_path}")

    # Step 4: Summary
    print("[4/4] Complete!")
    print()
    print("=" * 60)
    print("  DEMO COMPLETE")
    print("=" * 60)
    print()
    print(f"  Output document: {output_path.absolute()}")
    print()
    print("  Next steps:")
    print("  1. Review the generated document")
    print("  2. Run 'python main.py verify' to check installation")
    print("  3. Run 'python main.py generate \"Pterional Craniotomy\"' for full pipeline")
    print()

    return 0


def main():
    """Main entry point."""
    try:
        return asyncio.run(quickstart())
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 1
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
