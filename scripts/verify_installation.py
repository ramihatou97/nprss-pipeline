#!/usr/bin/env python3
"""
NPRSS Pipeline Installation Verification

Checks:
1. Python version >= 3.10
2. Required packages installed
3. API keys configured
4. Module imports work
5. Image library exists (optional)
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"


def check_mark(success: bool) -> str:
    return f"{GREEN}[OK]{RESET}" if success else f"{RED}[FAIL]{RESET}"


def warning_mark() -> str:
    return f"{YELLOW}[WARN]{RESET}"


def main():
    print(f"\n{BOLD}{BLUE}NPRSS Pipeline - Installation Verification{RESET}\n")
    print("=" * 60)

    all_passed = True
    warnings = []

    # 1. Python version
    print(f"\n{BOLD}1. Python Version{RESET}")
    py_version = sys.version_info
    py_ok = py_version >= (3, 10)
    print(f"   {check_mark(py_ok)} Python {py_version.major}.{py_version.minor}.{py_version.micro}")
    if not py_ok:
        print(f"      {RED}Required: Python 3.10+{RESET}")
        all_passed = False

    # 2. Required packages
    print(f"\n{BOLD}2. Required Packages{RESET}")
    packages = [
        ("anthropic", "Anthropic SDK"),
        ("google.generativeai", "Google Generative AI"),
        ("docx", "python-docx"),
        ("dotenv", "python-dotenv"),
        ("tenacity", "Tenacity (retry)"),
        ("aiohttp", "aiohttp"),
    ]

    for module, name in packages:
        try:
            __import__(module)
            print(f"   {check_mark(True)} {name}")
        except ImportError:
            print(f"   {check_mark(False)} {name}")
            all_passed = False

    # Optional packages
    print(f"\n{BOLD}3. Optional Packages{RESET}")
    optional_packages = [
        ("torch", "PyTorch (for BiomedCLIP)"),
        ("open_clip", "OpenCLIP (for embeddings)"),
        ("PIL", "Pillow (image processing)"),
        ("numpy", "NumPy"),
        ("playwright", "Playwright (web scraping)"),
    ]

    for module, name in optional_packages:
        try:
            __import__(module)
            print(f"   {check_mark(True)} {name}")
        except ImportError:
            print(f"   {warning_mark()} {name} (optional)")
            warnings.append(f"{name} not installed")

    # 3. API Keys
    print(f"\n{BOLD}4. API Keys{RESET}")

    # Try to load .env
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_keys = [
        ("ANTHROPIC_API_KEY", "Anthropic (Claude)", True),
        ("PERPLEXITY_API_KEY", "Perplexity", False),
        ("GOOGLE_API_KEY", "Google (Gemini)", False),
        ("OPENAI_API_KEY", "OpenAI", False),
    ]

    for env_var, name, required in api_keys:
        value = os.environ.get(env_var)
        if value:
            # Mask the key
            masked = value[:8] + "..." + value[-4:] if len(value) > 12 else "***"
            print(f"   {check_mark(True)} {name}: {masked}")
        elif required:
            print(f"   {check_mark(False)} {name}: NOT SET (required)")
            all_passed = False
        else:
            print(f"   {warning_mark()} {name}: NOT SET (optional)")
            warnings.append(f"{name} API key not set")

    # 4. Module imports
    print(f"\n{BOLD}5. NPRSS Module Imports{RESET}")
    modules = [
        ("src.core.models", "Core Models"),
        ("src.research.procedure_generator", "Phase 1: Procedure Generator"),
        ("src.matching.orchestrator", "Phase 3: Match Orchestrator"),
        ("src.document.orchestrator", "Phase 4: Document Orchestrator"),
        ("src.document.models", "Document Models"),
        ("src.document.builder_v2", "Document Builder V2"),
    ]

    for module, name in modules:
        try:
            __import__(module)
            print(f"   {check_mark(True)} {name}")
        except ImportError as e:
            print(f"   {check_mark(False)} {name}")
            print(f"      {RED}Error: {e}{RESET}")
            all_passed = False
        except Exception as e:
            print(f"   {warning_mark()} {name}")
            print(f"      {YELLOW}Warning: {e}{RESET}")
            warnings.append(f"{name}: {e}")

    # 5. Image library (optional)
    print(f"\n{BOLD}6. Image Library{RESET}")
    from pathlib import Path

    library_path = os.environ.get("LIBRARY_PATH", str(Path.home() / "neurosurg_library"))
    library_exists = Path(library_path).exists()

    if library_exists:
        print(f"   {check_mark(True)} Library found: {library_path}")
        # Check for index
        index_path = Path(library_path) / "_index" / "metadata.sqlite"
        if index_path.exists():
            print(f"   {check_mark(True)} Index database found")
        else:
            print(f"   {warning_mark()} Index database not found (run indexing)")
            warnings.append("Image library not indexed")
    else:
        print(f"   {warning_mark()} Library not found: {library_path}")
        print(f"      {YELLOW}Phase 3 matching will be skipped without library{RESET}")
        warnings.append("Image library not found")

    # 6. Output directory
    print(f"\n{BOLD}7. Output Directory{RESET}")
    output_dir = os.environ.get("OUTPUT_DIR", "output")
    output_path = Path(output_dir)
    if output_path.exists():
        print(f"   {check_mark(True)} Output directory: {output_path.absolute()}")
    else:
        print(f"   {warning_mark()} Output directory will be created: {output_path}")
        warnings.append("Output directory doesn't exist (will be created)")

    # Summary
    print("\n" + "=" * 60)
    if all_passed:
        print(f"\n{GREEN}{BOLD}VERIFICATION PASSED{RESET}")
        print("Pipeline is ready to use.\n")
    else:
        print(f"\n{RED}{BOLD}VERIFICATION FAILED{RESET}")
        print("Please fix the issues above before running the pipeline.\n")

    if warnings:
        print(f"{YELLOW}{BOLD}Warnings:{RESET}")
        for w in warnings:
            print(f"  - {w}")
        print()

    # Usage hints
    print(f"{BOLD}Quick Start:{RESET}")
    print("  python main.py generate \"Pterional Craniotomy\" --output output/")
    print()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
