"""
Impeccable Document Builder - OPTIMAL Phase 4 v2 (Golden Master)
================================================================

Production-ready builder for surgical procedure documentation.

FEATURES:
- Native OXML Table of Contents (Auto-updating)
- Semantic Layouts (Tables, Callout Boxes with left-accent borders)
- Smart Equipment Categorization (Regex-normalized)
- Full Danger Zone Registry with severity cards
- High-Fidelity Styling (Professional medical document theme)
- Complete 7-Element Visual Hierarchy
- Image integration with semantic captions

CHANGELOG v2:
- Fixed: build() now resets document state for multiple calls
- Fixed: Bullet styles use manual formatting (no template dependency)
- Fixed: Equipment column distribution clarified
- Added: Complete danger zone registry implementation
- Added: Full substep rendering with all 7 elements
- Added: Image handling with figure numbering
- Added: Complications, references, and image credits sections

Usage:
    builder = OptimalImpeccableBuilder()
    doc_path = await builder.build(
        procedure=impeccable_procedure,
        image_assignments=matched_images,
        output_path="Pterional_Impeccable.docx"
    )
"""

import os
import re
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

logger = logging.getLogger(__name__)


# =============================================================================
# DESIGN CONSTANTS
# =============================================================================

@dataclass
class DocumentTheme:
    """Professional medical document color scheme."""
    # Primary palette
    PRIMARY: RGBColor = None
    PRIMARY_HEX: str = "003366"
    SECONDARY: RGBColor = None
    ACCENT: RGBColor = None

    # Semantic colors for danger zones
    DANGER_CRITICAL: RGBColor = None
    DANGER_HIGH: RGBColor = None
    DANGER_MODERATE: RGBColor = None
    DANGER_LOW: RGBColor = None

    # Background colors (hex for OXML)
    BG_MANEUVER: str = "EBF5FB"
    BG_HEADER: str = "F5F7FA"
    BG_DANGER_CRITICAL: str = "FADBD8"
    BG_DANGER_HIGH: str = "FDEBD0"
    BG_DANGER_MODERATE: str = "FEF9E7"
    BG_DANGER_LOW: str = "E8F8F5"

    # Text colors
    TEXT: RGBColor = None
    MUTED: RGBColor = None

    # Element status colors
    ELEMENT_COMPLETE: RGBColor = None
    ELEMENT_PARTIAL: RGBColor = None
    ELEMENT_MISSING: RGBColor = None

    def __post_init__(self):
        self.PRIMARY = RGBColor(0, 51, 102)
        self.SECONDARY = RGBColor(0, 76, 153)
        self.ACCENT = RGBColor(41, 128, 185)
        self.DANGER_CRITICAL = RGBColor(192, 0, 0)
        self.DANGER_HIGH = RGBColor(255, 102, 0)
        self.DANGER_MODERATE = RGBColor(255, 192, 0)
        self.DANGER_LOW = RGBColor(0, 128, 0)
        self.TEXT = RGBColor(33, 33, 33)
        self.MUTED = RGBColor(102, 102, 102)
        self.ELEMENT_COMPLETE = RGBColor(39, 174, 96)
        self.ELEMENT_PARTIAL = RGBColor(243, 156, 18)
        self.ELEMENT_MISSING = RGBColor(189, 195, 199)


THEME = DocumentTheme()


# =============================================================================
# HELPER CLASSES
# =============================================================================

class EquipmentCategorizer:
    """
    Smart categorization for surgical equipment with regex normalization.

    Handles quantity prefixes (2x, 10 pk, etc.) and maps instruments
    to logical surgical categories.
    """

    CATEGORIES = {
        "Positioning & Prep": [
            "bed", "table", "mayfield", "pin", "headrest", "bean bag", "roll",
            "tape", "prep", "drape", "chloraprep", "betadine", "marker", "towel",
            "pad", "strap", "arm board"
        ],
        "Visualization": [
            "microscope", "loupe", "endoscope", "camera", "monitor", "light",
            "navigation", "stealth", "brainlab", "headlight", "fiber optic",
            "neuronavigation"
        ],
        "Power & Drills": [
            "drill", "burr", "perforator", "craniotome", "saw", "driver",
            "midas", "anspach", "stryker", "medtronic", "matchstick", "diamond"
        ],
        "Sharps & Dissection": [
            "blade", "scalpel", "knife", "scissor", "dissector", "elevator",
            "cobb", "curette", "rongeur", "kerrison", "hook", "pick", "penfield",
            "woodson", "freer", "joker", "metzenbaum", "mayo"
        ],
        "Hemostasis": [
            "bovie", "monopolar", "bipolar", "cautery", "wax", "gelfoam",
            "surgicel", "floseal", "thrombin", "cottonoid", "patty", "avitene",
            "hemostatic", "coagulation"
        ],
        "Retraction": [
            "retractor", "weitlaner", "cerebellar", "greenberg", "leyla",
            "fishhook", "spatula", "budde", "brain ribbon", "malleable",
            "self-retaining", "handheld"
        ],
        "Suction & Irrigation": [
            "suction", "frazier", "yankauer", "irrigation", "bulb", "syringe",
            "poole", "saline", "lactated"
        ],
        "Implants & Closure": [
            "suture", "vicryl", "silk", "nylon", "monocryl", "staple",
            "clip", "plate", "screw", "mesh", "drain", "dermabond", "glue",
            "tisseel", "duragen", "duraform", "cranioplasty", "titanium"
        ]
    }

    @staticmethod
    def _normalize_item(item: str) -> str:
        """Remove quantity prefixes like '2x', '10 pk', '5 pack', etc."""
        return re.sub(r'^\d+\s*(x|pk|pack|ea|each)?\s*', '', item, flags=re.IGNORECASE).strip()

    @classmethod
    def categorize(cls, equipment_list: List[str]) -> Dict[str, List[str]]:
        """
        Sorts a raw list of equipment strings into categories.

        Returns:
            Dict mapping category names to lists of equipment items.
            Empty categories are excluded. Items are sorted alphabetically.
        """
        sorted_eq = {cat: [] for cat in cls.CATEGORIES.keys()}
        sorted_eq["Other"] = []

        for item in equipment_list:
            clean_item = cls._normalize_item(item)
            item_lower = clean_item.lower()
            found = False

            for category, keywords in cls.CATEGORIES.items():
                if any(k in item_lower for k in keywords):
                    sorted_eq[category].append(item)
                    found = True
                    break

            if not found:
                sorted_eq["Other"].append(item)

        return {k: sorted(v) for k, v in sorted_eq.items() if v}


# =============================================================================
# OXML HELPER FUNCTIONS
# =============================================================================

def set_cell_shading(cell, color_hex: str):
    """Set cell background shading using OXML."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color_hex)
    shading.set(qn('w:val'), 'clear')
    tc_pr.append(shading)


def add_cell_left_border(cell, color_hex: str = "003366", size: str = "24"):
    """
    Add a thick left border to a table cell for callout effect.

    Args:
        cell: Table cell to modify
        color_hex: Border color (default: navy blue)
        size: Border width in eighths of a point (24 = 3pt)
    """
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()

    tcBorders = OxmlElement('w:tcBorders')
    left = OxmlElement('w:left')
    left.set(qn('w:val'), 'single')
    left.set(qn('w:sz'), size)
    left.set(qn('w:color'), color_hex)

    tcBorders.append(left)
    tcPr.append(tcBorders)


def add_native_toc(doc):
    """
    Insert a native Word TOC field that auto-updates.

    The TOC will include Heading levels 1-3 with hyperlinks.
    User must right-click > Update Field to populate page numbers.
    """
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()

    fldChar = OxmlElement('w:fldChar')
    fldChar.set(qn('w:fldCharType'), 'begin')

    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = 'TOC \\o "1-3" \\h \\z \\u'

    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')

    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')

    run._r.append(fldChar)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def get_severity_color(severity_value: str) -> RGBColor:
    """Map danger zone severity to text color."""
    mapping = {
        "critical": THEME.DANGER_CRITICAL,
        "high": THEME.DANGER_HIGH,
        "moderate": THEME.DANGER_MODERATE,
        "low": THEME.DANGER_LOW,
    }
    return mapping.get(severity_value.lower(), THEME.MUTED)


def get_severity_bg(severity_value: str) -> str:
    """Map danger zone severity to background color hex."""
    mapping = {
        "critical": THEME.BG_DANGER_CRITICAL,
        "high": THEME.BG_DANGER_HIGH,
        "moderate": THEME.BG_DANGER_MODERATE,
        "low": THEME.BG_DANGER_LOW,
    }
    return mapping.get(severity_value.lower(), THEME.BG_HEADER)


def get_severity_emoji(severity_value: str) -> str:
    """Map danger zone severity to visual indicator."""
    mapping = {
        "critical": "🔴",
        "high": "🟠",
        "moderate": "🟡",
        "low": "🟢",
    }
    return mapping.get(severity_value.lower(), "⚪")


def rgb_to_hex(color: RGBColor) -> str:
    """Convert RGBColor to hex string."""
    return f"{color[0]:02X}{color[1]:02X}{color[2]:02X}"


# =============================================================================
# OPTIMAL DOCUMENT BUILDER
# =============================================================================

class OptimalImpeccableBuilder:
    """
    Production-ready document builder for Impeccable surgical procedures.

    Creates publication-quality Word documents with:
    - Professional styling and layout
    - Auto-updating Table of Contents
    - Full 7-element format for each substep
    - Semantic image placement
    - Cross-referenced danger zones

    Document Structure:
    1. Title Page (with completeness badge)
    2. Quick Reference Card
    3. Table of Contents (native OXML)
    4. Danger Zone Registry
    5. Equipment Checklist (smart categorization)
    6. Procedure Phases -> Steps -> Substeps
    7. Complications & Management
    8. References
    9. Image Credits
    """

    def __init__(
        self,
        image_width: float = 5.0,
        thumbnail_width: float = 2.5,
        margins: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    ):
        """
        Initialize builder with layout settings.

        Args:
            image_width: Width in inches for main images
            thumbnail_width: Width in inches for thumbnails
            margins: Page margins (top, right, bottom, left) in inches
        """
        self.image_width = image_width
        self.thumbnail_width = thumbnail_width
        self.margins = margins

        self.doc = None
        self.figure_counter = 0
        self.procedure_name = ""

    async def build(
        self,
        procedure,
        image_assignments: Dict[str, Any],
        output_path: str = "output.docx"
    ) -> str:
        """
        Build complete document from procedure and matched images.

        Args:
            procedure: ImpeccableProcedure instance with full structure
            image_assignments: Dict mapping substep number to MatchResult or image info
            output_path: Output file path

        Returns:
            Path to generated document
        """
        self.doc = Document()
        self.figure_counter = 0
        self.procedure_name = procedure.name

        self._setup_page_layout()
        self._setup_styles()

        self._add_title_page(procedure)
        self._add_quick_reference_card(procedure)
        self._add_toc()

        if procedure.danger_zones:
            self._add_danger_zone_registry(procedure.danger_zones)

        if procedure.equipment_checklist:
            self._add_equipment_checklist(procedure.equipment_checklist)

        for phase_idx, phase in enumerate(procedure.phases):
            self._add_phase_section(
                phase,
                phase_idx + 1,
                len(procedure.phases),
                procedure.danger_zones,
                image_assignments
            )

        if hasattr(procedure, 'complications') and procedure.complications:
            self._add_complications_section(procedure.complications)

        if procedure.references:
            self._add_references_section(procedure.references)

        self._add_image_credits(image_assignments)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(output_path))

        logger.info(f"Document saved: {output_path} ({self.figure_counter} figures)")
        return str(output_path)

    def _setup_page_layout(self):
        """Configure page size and margins."""
        for section in self.doc.sections:
            section.page_height = Inches(11)
            section.page_width = Inches(8.5)
            section.top_margin = Inches(self.margins[0])
            section.right_margin = Inches(self.margins[1])
            section.bottom_margin = Inches(self.margins[2])
            section.left_margin = Inches(self.margins[3])

    def _setup_styles(self):
        """Configure professional document styles."""
        styles = self.doc.styles

        h1 = styles['Heading 1']
        h1.font.name = 'Arial'
        h1.font.size = Pt(20)
        h1.font.bold = True
        h1.font.color.rgb = THEME.PRIMARY
        h1.paragraph_format.space_before = Pt(24)
        h1.paragraph_format.space_after = Pt(12)

        h2 = styles['Heading 2']
        h2.font.name = 'Arial'
        h2.font.size = Pt(16)
        h2.font.bold = True
        h2.font.color.rgb = THEME.SECONDARY
        h2.paragraph_format.space_before = Pt(18)
        h2.paragraph_format.space_after = Pt(8)

        h3 = styles['Heading 3']
        h3.font.name = 'Arial'
        h3.font.size = Pt(13)
        h3.font.bold = True
        h3.font.color.rgb = THEME.TEXT
        h3.paragraph_format.space_before = Pt(12)
        h3.paragraph_format.space_after = Pt(6)

        normal = styles['Normal']
        normal.font.name = 'Arial'
        normal.font.size = Pt(11)
        normal.font.color.rgb = THEME.TEXT

    def _add_title_page(self, procedure):
        """Add professional title page with completeness indicator."""
        for _ in range(3):
            self.doc.add_paragraph()

        title = self.doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title.add_run(procedure.name)
        run.font.size = Pt(32)
        run.font.bold = True
        run.font.name = 'Arial'
        run.font.color.rgb = THEME.PRIMARY

        self.doc.add_paragraph()
        subtitle = self.doc.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = subtitle.add_run(f"{procedure.surgical_approach.title()} Approach")
        run.font.size = Pt(18)
        run.font.italic = True
        run.font.name = 'Arial'

        region = self.doc.add_paragraph()
        region.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = region.add_run(procedure.anatomical_region.replace("_", " ").title())
        run.font.size = Pt(14)
        run.font.color.rgb = THEME.MUTED
        run.font.name = 'Arial'

        if procedure.indication:
            self.doc.add_paragraph()
            indication = self.doc.add_paragraph()
            indication.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = indication.add_run(f"Primary Indication: {procedure.indication}")
            run.font.size = Pt(12)
            run.font.name = 'Arial'

        self.doc.add_paragraph()
        self.doc.add_paragraph()
        completeness = procedure.element_completeness()
        self._add_completeness_badge(completeness)

        self._add_stats_summary(procedure)

        for _ in range(2):
            self.doc.add_paragraph()

        footer = self.doc.add_paragraph()
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        run.font.size = Pt(10)
        run.font.color.rgb = THEME.MUTED

        badge = self.doc.add_paragraph()
        badge.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = badge.add_run("IMPECCABLE 7-ELEMENT FORMAT")
        run.font.size = Pt(11)
        run.font.bold = True
        run.font.color.rgb = THEME.ACCENT

        self.doc.add_page_break()

    def _add_completeness_badge(self, completeness: float):
        """Add visual completeness indicator."""
        badge = self.doc.add_paragraph()
        badge.alignment = WD_ALIGN_PARAGRAPH.CENTER

        if completeness >= 0.9:
            color = THEME.ELEMENT_COMPLETE
            status = "COMPLETE"
        elif completeness >= 0.7:
            color = THEME.ELEMENT_PARTIAL
            status = "SUBSTANTIAL"
        else:
            color = THEME.DANGER_HIGH
            status = "IN PROGRESS"

        run = badge.add_run(f"Element Completeness: {completeness:.0%} [{status}]")
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = color

    def _add_stats_summary(self, procedure):
        """Add procedure statistics summary."""
        self.doc.add_paragraph()

        total_substeps = sum(
            len(step.substeps)
            for phase in procedure.phases
            for step in phase.steps
        )

        stats_para = self.doc.add_paragraph()
        stats_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        stats = [
            f"{len(procedure.phases)} Phases",
            f"{sum(len(phase.steps) for phase in procedure.phases)} Steps",
            f"{total_substeps} Substeps",
            f"{len(procedure.danger_zones)} Danger Zones",
        ]

        run = stats_para.add_run("  |  ".join(stats))
        run.font.size = Pt(11)
        run.font.color.rgb = THEME.MUTED

    def _add_quick_reference_card(self, procedure):
        """Add 1-page quick reference summary."""
        self.doc.add_heading("Quick Reference Card", level=1)

        if procedure.danger_zones:
            dz_para = self.doc.add_paragraph()
            run = dz_para.add_run("CRITICAL STRUCTURES: ")
            run.bold = True
            run.font.color.rgb = THEME.DANGER_CRITICAL

            critical_dzs = [
                dz for dz in procedure.danger_zones
                if dz.severity.value in ("critical", "high")
            ][:5]

            dz_list = []
            for dz in critical_dzs:
                emoji = get_severity_emoji(dz.severity.value)
                dz_list.append(f"{emoji} {dz.name}")

            dz_para.add_run("  |  ".join(dz_list))

        self.doc.add_paragraph()
        overview_header = self.doc.add_paragraph()
        overview_header.add_run("PROCEDURE FLOW:").bold = True

        for phase in procedure.phases:
            phase_para = self.doc.add_paragraph()
            phase_para.paragraph_format.left_indent = Inches(0.25)
            run = phase_para.add_run(f"> {phase.name}")
            run.font.bold = True
            run.font.color.rgb = THEME.SECONDARY

            for step in phase.steps[:3]:
                step_para = self.doc.add_paragraph()
                step_para.paragraph_format.left_indent = Inches(0.5)
                step_para.add_run(f"- {step.number}. {step.title}")

            if len(phase.steps) > 3:
                more_para = self.doc.add_paragraph()
                more_para.paragraph_format.left_indent = Inches(0.5)
                run = more_para.add_run(f"... +{len(phase.steps) - 3} more steps")
                run.font.italic = True
                run.font.color.rgb = THEME.MUTED

        self.doc.add_page_break()

    def _add_toc(self):
        """Add native OXML Table of Contents."""
        self.doc.add_heading("Table of Contents", level=1)

        add_native_toc(self.doc)

        note = self.doc.add_paragraph()
        note.alignment = WD_ALIGN_PARAGRAPH.CENTER
        note.paragraph_format.space_before = Pt(12)
        run = note.add_run("(Right-click and select 'Update Field' to refresh page numbers)")
        run.font.size = Pt(9)
        run.font.color.rgb = THEME.MUTED
        run.font.italic = True

        self.doc.add_page_break()

    def _add_danger_zone_registry(self, danger_zones):
        """Add complete danger zone registry with visual cards."""
        self.doc.add_heading("Danger Zone Registry", level=1)

        intro = self.doc.add_paragraph()
        intro.add_run(
            "Critical anatomical regions requiring careful attention during the procedure. "
            "Each zone is cross-referenced in relevant surgical substeps."
        )
        intro.paragraph_format.space_after = Pt(12)

        for dz in danger_zones:
            self._add_danger_zone_card(dz)

        self.doc.add_page_break()

    def _add_danger_zone_card(self, dz):
        """Add a single danger zone as a styled card."""
        table = self.doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        cell = table.cell(0, 0)
        cell.width = Inches(6.5)

        severity_value = dz.severity.value
        set_cell_shading(cell, get_severity_bg(severity_value))
        severity_color = get_severity_color(severity_value)
        add_cell_left_border(cell, rgb_to_hex(severity_color), "36")

        p_header = cell.paragraphs[0]
        emoji = get_severity_emoji(severity_value)
        run = p_header.add_run(f"{emoji} {dz.id}: {dz.name}")
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = severity_color

        p_severity = cell.add_paragraph()
        run = p_severity.add_run(f"[{severity_value.upper()}]")
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = severity_color

        details = [
            ("Location", dz.location),
            ("Contents at Risk", ", ".join(dz.contents) if dz.contents else "-"),
            ("Consequence", dz.consequence),
            ("Recognition", dz.recognition),
            ("Avoidance", dz.avoidance),
        ]

        for label, value in details:
            p = cell.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            run = p.add_run(f"{label}: ")
            run.font.bold = True
            run.font.size = Pt(10)
            run = p.add_run(value)
            run.font.size = Pt(10)

        if dz.referenced_by:
            p_ref = cell.add_paragraph()
            p_ref.paragraph_format.space_before = Pt(8)
            run = p_ref.add_run("-> Referenced in substeps: ")
            run.font.italic = True
            run.font.size = Pt(9)
            p_ref.add_run(", ".join(dz.referenced_by))

        self.doc.add_paragraph()

    def _add_equipment_checklist(self, equipment: List[str]):
        """Add categorized equipment checklist in 2-column layout."""
        self.doc.add_heading("Equipment Checklist", level=1)

        categorized = EquipmentCategorizer.categorize(equipment)

        table = self.doc.add_table(rows=1, cols=2)
        table.autofit = False
        table.columns[0].width = Inches(3.25)
        table.columns[1].width = Inches(3.25)

        row = table.rows[0]
        left_cell = row.cells[0]
        right_cell = row.cells[1]

        cat_items = list(categorized.items())

        for i, (category, items) in enumerate(cat_items):
            target_cell = left_cell if i % 2 == 0 else right_cell

            p_cat = target_cell.add_paragraph()
            p_cat.paragraph_format.space_before = Pt(12)
            run = p_cat.add_run(category.upper())
            run.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = THEME.SECONDARY

            for item in items:
                p_item = target_cell.add_paragraph()
                p_item.paragraph_format.left_indent = Inches(0.15)
                p_item.paragraph_format.space_after = Pt(2)

                run = p_item.add_run("[ ] ")
                run.font.name = 'Arial'
                run = p_item.add_run(item)
                run.font.size = Pt(10)

        self.doc.add_page_break()

    def _add_phase_section(
        self,
        phase,
        phase_num: int,
        total_phases: int,
        danger_zones,
        image_assignments
    ):
        """Add a procedure phase with all steps and substeps."""
        self.doc.add_heading(f"Phase {phase_num}/{total_phases}: {phase.name}", level=1)

        if phase.overview:
            overview = self.doc.add_paragraph()
            overview.add_run(phase.overview)
            overview.paragraph_format.space_after = Pt(12)

        for step in phase.steps:
            self._add_step_section(step, danger_zones, image_assignments)

    def _add_step_section(self, step, danger_zones, image_assignments):
        """Add a procedure step with all substeps."""
        self.doc.add_heading(f"{step.number}. {step.title}", level=2)

        if step.duration_estimate:
            duration = self.doc.add_paragraph()
            run = duration.add_run(f"Estimated duration: {step.duration_estimate}")
            run.font.italic = True
            run.font.color.rgb = THEME.MUTED

        for note in step.critical_notes:
            note_para = self.doc.add_paragraph()
            run = note_para.add_run("! ")
            run.font.color.rgb = THEME.DANGER_HIGH
            note_para.add_run(note)

        for substep in step.substeps:
            self._add_substep_section(substep, danger_zones, image_assignments)

    def _add_substep_section(self, substep, danger_zones, image_assignments):
        """Add a substep with full 7-element format."""
        element_count = substep.element_count()
        self.doc.add_heading(f"Substep {substep.number}: {substep.title}", level=3)

        badge = self.doc.add_paragraph()
        badge_text = f"[{element_count}/7 elements]"
        run = badge.add_run(badge_text)
        run.font.size = Pt(9)
        if element_count >= 5:
            run.font.color.rgb = THEME.ELEMENT_COMPLETE
        elif element_count >= 3:
            run.font.color.rgb = THEME.ELEMENT_PARTIAL
        else:
            run.font.color.rgb = THEME.MUTED

        match_result = image_assignments.get(substep.number)
        images = []
        if match_result:
            if isinstance(match_result, list):
                # List of MatchResult objects from Phase 3
                images = match_result
            elif hasattr(match_result, 'images'):
                images = match_result.images or []
            elif hasattr(match_result, 'image_path'):
                images = [match_result]

        if images:
            self._add_image_with_caption(images[0], substep.number, 1, "Anatomical Overview")

        if substep.measurements or substep.instruments:
            self._add_measurements_instruments_table(substep)

        if substep.trajectory:
            self._add_element_header("2. TRAJECTORY")
            self._add_trajectory_display(substep.trajectory)

        if substep.the_maneuver:
            self._add_maneuver_box(substep.the_maneuver)

        if len(images) > 1:
            self._add_image_with_caption(images[1], substep.number, 2, "Technique")

        if substep.bailout:
            self._add_bailout_section(substep.bailout)

        if substep.danger_zone_refs:
            self._add_danger_zone_refs(substep.danger_zone_refs, danger_zones)

        if substep.visual:
            self._add_visual_description(substep.visual)

        for i, img in enumerate(images[2:], start=3):
            self._add_image_with_caption(img, substep.number, i, "Reference")

        if substep.tips:
            tips_header = self.doc.add_paragraph()
            tips_header.paragraph_format.space_before = Pt(8)
            tips_header.add_run("TIPS").bold = True

            for tip in substep.tips:
                tip_para = self.doc.add_paragraph()
                tip_para.paragraph_format.left_indent = Inches(0.25)
                tip_para.add_run(f"- {tip}")

        sep = self.doc.add_paragraph()
        sep.paragraph_format.space_before = Pt(12)
        run = sep.add_run("-" * 70)
        run.font.size = Pt(8)
        run.font.color.rgb = THEME.MUTED

    def _add_element_header(self, text: str):
        """Add a styled element section header."""
        para = self.doc.add_paragraph()
        para.paragraph_format.space_before = Pt(10)
        run = para.add_run(text)
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.all_caps = True
        run.font.color.rgb = THEME.SECONDARY

    def _add_measurements_instruments_table(self, substep):
        """Add measurements and instruments in side-by-side layout."""
        table = self.doc.add_table(rows=1, cols=2)
        table.autofit = False
        table.columns[0].width = Inches(3.25)
        table.columns[1].width = Inches(3.25)

        cell_m = table.cell(0, 0)
        if substep.measurements:
            p = cell_m.paragraphs[0]
            run = p.add_run("1. MEASUREMENTS")
            run.font.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = THEME.SECONDARY

            for m in substep.measurements:
                p_item = cell_m.add_paragraph()
                p_item.paragraph_format.left_indent = Inches(0.1)
                p_item.add_run(f"- {m.description}: ")
                run = p_item.add_run(m.value)
                run.font.bold = True
                if m.reference:
                    p_item.add_run(f" ({m.reference})")

        cell_i = table.cell(0, 1)
        if substep.instruments:
            p = cell_i.paragraphs[0]
            run = p.add_run("3. INSTRUMENTS")
            run.font.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = THEME.SECONDARY

            for inst in substep.instruments:
                p_item = cell_i.add_paragraph()
                p_item.paragraph_format.left_indent = Inches(0.1)
                run = p_item.add_run(f"- {inst.name}")
                run.font.bold = True
                if inst.settings:
                    p_item.add_run(f" ({inst.settings})")
                if inst.notes:
                    p_item.add_run(f" - {inst.notes}")

    def _add_trajectory_display(self, trajectory):
        """Add trajectory information."""
        traj_para = self.doc.add_paragraph()
        traj_para.paragraph_format.left_indent = Inches(0.25)

        traj_para.add_run("Entry: ").bold = True
        traj_para.add_run(trajectory.entry_point)
        traj_para.add_run("  ->  ")
        traj_para.add_run("Target: ").bold = True
        traj_para.add_run(trajectory.target_point)

        if trajectory.angle:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run(f"Angle: {trajectory.angle}")

        if trajectory.depth:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run(f"Depth: {trajectory.depth}")

        if trajectory.corridor:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run(f"Corridor: {trajectory.corridor}")

    def _add_maneuver_box(self, maneuver):
        """Add THE MANEUVER as a shaded callout box with left border accent."""
        table = self.doc.add_table(rows=1, cols=1)
        table.style = 'Table Grid'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        cell = table.cell(0, 0)
        cell.width = Inches(6.5)

        set_cell_shading(cell, THEME.BG_MANEUVER)
        add_cell_left_border(cell, THEME.PRIMARY_HEX, "24")

        p_header = cell.paragraphs[0]
        run = p_header.add_run("4. THE MANEUVER")
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = THEME.PRIMARY

        p_action = cell.add_paragraph()
        p_action.paragraph_format.space_before = Pt(6)

        run = p_action.add_run(maneuver.action)
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = THEME.TEXT

        if maneuver.instrument:
            p_action.add_run(" using ")
            run = p_action.add_run(maneuver.instrument)
            run.font.italic = True

        if maneuver.technique:
            p_action.add_run(f" via {maneuver.technique}")

        if maneuver.endpoint or maneuver.force or maneuver.speed:
            p_details = cell.add_paragraph()
            p_details.paragraph_format.space_before = Pt(6)

            if maneuver.endpoint:
                run = p_details.add_run(f"Endpoint: {maneuver.endpoint}   ")
                run.font.size = Pt(10)

            if maneuver.force:
                run = p_details.add_run(f"Force: {maneuver.force}   ")
                run.font.size = Pt(10)

            if maneuver.speed:
                run = p_details.add_run(f"Speed: {maneuver.speed}")
                run.font.size = Pt(10)

        self.doc.add_paragraph()

    def _add_bailout_section(self, bailout):
        """Add bailout protocol section."""
        self._add_element_header("5. BAILOUT PROTOCOL")

        if_para = self.doc.add_paragraph()
        if_para.paragraph_format.left_indent = Inches(0.25)
        run = if_para.add_run("IF: ")
        run.font.bold = True
        run.font.color.rgb = THEME.DANGER_CRITICAL
        if_para.add_run(bailout.trigger)

        then_para = self.doc.add_paragraph()
        then_para.paragraph_format.left_indent = Inches(0.25)
        then_para.add_run("THEN:").bold = True

        for action in bailout.actions:
            action_para = self.doc.add_paragraph()
            action_para.paragraph_format.left_indent = Inches(0.5)
            action_para.add_run(f"{action.step_number}. {action.action}")
            if action.instrument:
                run = action_para.add_run(f" ({action.instrument})")
                run.font.italic = True

        if bailout.abort_criteria:
            abort_para = self.doc.add_paragraph()
            abort_para.paragraph_format.left_indent = Inches(0.25)
            run = abort_para.add_run("ABORT IF: ")
            run.font.bold = True
            run.font.color.rgb = THEME.DANGER_CRITICAL
            abort_para.add_run(bailout.abort_criteria)

    def _add_danger_zone_refs(self, refs: List[str], danger_zones):
        """Add danger zone cross-references."""
        self._add_element_header("6. DANGER ZONES")

        for ref in refs:
            for dz in danger_zones:
                if dz.id == ref:
                    emoji = get_severity_emoji(dz.severity.value)
                    color = get_severity_color(dz.severity.value)

                    dz_para = self.doc.add_paragraph()
                    dz_para.paragraph_format.left_indent = Inches(0.25)

                    run = dz_para.add_run(f"{emoji} {dz.id}: {dz.name}")
                    run.font.bold = True
                    run.font.color.rgb = color

                    dz_para.add_run(f" - {dz.avoidance}")
                    break

    def _add_visual_description(self, visual):
        """Add visual cues section."""
        self._add_element_header("7. VISUAL CUES")

        if visual.expected_view:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run("Expected View: ").bold = True
            p.add_run(visual.expected_view)

        if visual.landmarks:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run("Landmarks: ").bold = True
            p.add_run(", ".join(visual.landmarks))

        if visual.color_cues:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run("Color Cues: ").bold = True
            p.add_run(visual.color_cues)

        if visual.warning_signs:
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            run = p.add_run("Warning Signs: ")
            run.font.color.rgb = THEME.DANGER_HIGH
            run.font.bold = True
            p.add_run(", ".join(visual.warning_signs))

    def _add_image_with_caption(
        self,
        matched_image,
        substep_number: str,
        image_num: int,
        context: str = ""
    ):
        """Add an image with professional caption."""
        filepath = None
        if hasattr(matched_image, 'filepath'):
            filepath = matched_image.filepath
        elif hasattr(matched_image, 'image_path'):
            filepath = matched_image.image_path
        elif hasattr(matched_image, 'path'):
            filepath = matched_image.path

        if not filepath or not os.path.exists(filepath):
            logger.warning(f"Image not found: {filepath}")
            return

        self.figure_counter += 1
        figure_id = f"{substep_number}.{image_num}"

        try:
            self.doc.add_picture(filepath, width=Inches(self.image_width))
            last_para = self.doc.paragraphs[-1]
            last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

            caption = self.doc.add_paragraph()
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

            run = caption.add_run(f"Figure {figure_id}")
            run.font.bold = True
            run.font.size = Pt(9)

            desc = ""
            if hasattr(matched_image, 'description') and matched_image.description:
                desc = matched_image.description
            elif hasattr(matched_image, 'filename'):
                desc = matched_image.filename
            elif hasattr(matched_image, 'alt_text'):
                desc = matched_image.alt_text

            if desc:
                caption.add_run(f": {desc[:100]}")

            meta_parts = []
            if hasattr(matched_image, 'source') and matched_image.source:
                meta_parts.append(f"Source: {matched_image.source}")
            elif hasattr(matched_image, 'source_type') and matched_image.source_type:
                meta_parts.append(f"Source: {matched_image.source_type}")

            if hasattr(matched_image, 'score') and matched_image.score:
                if hasattr(matched_image.score, 'total'):
                    meta_parts.append(f"Match: {matched_image.score.total:.0%}")
            elif hasattr(matched_image, 'total_score') and matched_image.total_score:
                meta_parts.append(f"Match: {matched_image.total_score:.0%}")

            if meta_parts:
                run = caption.add_run(f" ({', '.join(meta_parts)})")
                run.font.italic = True
                run.font.color.rgb = THEME.MUTED
                run.font.size = Pt(8)

            self.doc.add_paragraph()

        except Exception as e:
            logger.error(f"Error adding image {filepath}: {e}")

    def _add_complications_section(self, complications):
        """Add complications and management section."""
        self.doc.add_page_break()
        self.doc.add_heading("Complications & Management", level=1)

        for comp in complications:
            comp_name = comp.get('name', 'Unknown Complication')
            self.doc.add_heading(comp_name, level=2)

            if comp.get('risk_level'):
                risk = self.doc.add_paragraph()
                run = risk.add_run(f"Risk Level: {comp['risk_level'].upper()}")
                run.font.bold = True

                risk_lower = comp['risk_level'].lower()
                if risk_lower in ('high', 'critical'):
                    run.font.color.rgb = THEME.DANGER_CRITICAL
                elif risk_lower == 'moderate':
                    run.font.color.rgb = THEME.DANGER_MODERATE
                else:
                    run.font.color.rgb = THEME.DANGER_LOW

            if comp.get('prevention'):
                prev = self.doc.add_paragraph()
                prev.add_run("Prevention: ").bold = True
                prev.add_run(comp['prevention'])

            if comp.get('management'):
                mgmt = self.doc.add_paragraph()
                mgmt.add_run("Management: ").bold = True
                mgmt.add_run(comp['management'])

    def _add_references_section(self, references: List[str]):
        """Add references section."""
        self.doc.add_page_break()
        self.doc.add_heading("References", level=1)

        for i, ref in enumerate(references, 1):
            ref_para = self.doc.add_paragraph()
            run = ref_para.add_run(f"{i}. ")
            run.font.bold = True
            ref_para.add_run(ref)

    def _add_image_credits(self, image_assignments: Dict[str, Any]):
        """Add image credits appendix."""
        self.doc.add_page_break()
        self.doc.add_heading("Image Credits", level=1)

        sources = {}
        for substep_num, match_result in image_assignments.items():
            if not match_result:
                continue

            images = []
            if hasattr(match_result, 'images') and match_result.images:
                images = match_result.images
            elif hasattr(match_result, 'image_path'):
                images = [match_result]

            for img in images:
                source = None
                if hasattr(img, 'source'):
                    source = img.source
                elif hasattr(img, 'source_type'):
                    source = img.source_type
                else:
                    source = "Unknown"

                filename = None
                if hasattr(img, 'filename'):
                    filename = img.filename
                elif hasattr(img, 'image_path'):
                    filename = Path(img.image_path).name
                else:
                    filename = "image"

                if source not in sources:
                    sources[source] = []
                sources[source].append(filename)

        if not sources:
            self.doc.add_paragraph("No images included in this document.")
            return

        for source, filenames in sorted(sources.items()):
            source_header = self.doc.add_paragraph()
            run = source_header.add_run(f"{source}")
            run.font.bold = True
            source_header.add_run(f" ({len(filenames)} images)")

            for fname in filenames[:5]:
                fname_para = self.doc.add_paragraph()
                fname_para.paragraph_format.left_indent = Inches(0.25)
                fname_para.add_run(f"- {fname}")

            if len(filenames) > 5:
                more_para = self.doc.add_paragraph()
                more_para.paragraph_format.left_indent = Inches(0.25)
                run = more_para.add_run(f"... and {len(filenames) - 5} more")
                run.font.italic = True
                run.font.color.rgb = THEME.MUTED


# =============================================================================
# CONVENIENCE FUNCTION
# =============================================================================

async def build_impeccable_document(
    procedure,
    image_assignments: Dict[str, Any],
    output_path: str = "output.docx",
    **kwargs
) -> str:
    """
    Convenience function to build an Impeccable document.

    Args:
        procedure: ImpeccableProcedure instance
        image_assignments: Dict mapping substep numbers to MatchResult
        output_path: Output file path
        **kwargs: Additional arguments passed to OptimalImpeccableBuilder

    Returns:
        Path to generated document
    """
    builder = OptimalImpeccableBuilder(**kwargs)
    return await builder.build(procedure, image_assignments, output_path)
