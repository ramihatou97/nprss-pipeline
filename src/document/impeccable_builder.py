"""
Impeccable Document Builder

Generates publication-quality Word documents from ImpeccableProcedure
with matched images.

Features:
- Title page with procedure overview
- Danger Zone Registry with anatomical images
- Step-by-step 7-element format
- Embedded images with semantic captions
- Equipment checklist
- References

Usage:
    builder = ImpeccableDocumentBuilder()
    doc_path = await builder.build(
        procedure=impeccable_procedure,
        image_assignments=matched_images,
        output_path="chapter.docx"
    )
"""

import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT

logger = logging.getLogger(__name__)


class ImpeccableDocumentBuilder:
    """
    Build publication-quality Word documents from Impeccable procedures.
    
    Document structure:
    1. Title Page
    2. Table of Contents
    3. Overview & Indications
    4. Danger Zone Registry
    5. Equipment Checklist
    6. Procedure Steps (with 7-element substeps)
    7. Complications
    8. References
    """
    
    # Color scheme
    COLORS = {
        "primary": RGBColor(0, 51, 102),      # Dark blue
        "secondary": RGBColor(0, 76, 153),    # Medium blue
        "accent": RGBColor(192, 0, 0),        # Dark red (for warnings)
        "success": RGBColor(0, 128, 0),       # Green
        "muted": RGBColor(80, 80, 80),        # Gray
        "danger": RGBColor(192, 0, 0),        # Red for danger zones
    }
    
    def __init__(
        self,
        image_width: float = 5.5,
        page_margins: float = 1.0
    ):
        self.image_width = image_width
        self.page_margins = page_margins
        self.doc = None
        self.figure_counter = 0
    
    async def build(
        self,
        procedure,  # ImpeccableProcedure
        image_assignments: Dict[str, Any],  # substep_number -> MatchResult
        output_path: str = "output.docx"
    ) -> str:
        """
        Build complete document from procedure and matched images.
        
        Args:
            procedure: ImpeccableProcedure instance
            image_assignments: Dict mapping substep number to MatchResult
            output_path: Output file path
            
        Returns:
            Path to generated document
        """
        self.doc = Document()
        self.figure_counter = 0
        
        self._setup_styles()
        
        # 1. Title page
        self._add_title_page(procedure)
        
        # 2. Table of contents
        self._add_toc(procedure)
        
        # 3. Overview
        self._add_overview(procedure)
        
        # 4. Danger Zone Registry
        if procedure.danger_zones:
            self._add_danger_zone_registry(procedure.danger_zones, image_assignments)
        
        # 5. Equipment checklist
        if procedure.equipment_checklist:
            self._add_equipment_checklist(procedure.equipment_checklist)
        
        # 6. Procedure phases and steps
        for phase in procedure.phases:
            self._add_phase(phase, procedure.danger_zones, image_assignments)
        
        # 7. Complications
        if hasattr(procedure, 'complications') and procedure.complications:
            self._add_complications(procedure.complications)
        
        # 8. References
        if procedure.references:
            self._add_references(procedure.references)
        
        # Save document
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(output_path))
        
        logger.info(f"Document saved: {output_path} ({self.figure_counter} figures)")
        
        return str(output_path)
    
    def _setup_styles(self):
        """Configure document styles."""
        styles = self.doc.styles
        
        # Heading 1
        h1 = styles['Heading 1']
        h1.font.size = Pt(18)
        h1.font.bold = True
        h1.font.color.rgb = self.COLORS["primary"]
        
        # Heading 2
        h2 = styles['Heading 2']
        h2.font.size = Pt(14)
        h2.font.bold = True
        h2.font.color.rgb = self.COLORS["secondary"]
        
        # Heading 3
        h3 = styles['Heading 3']
        h3.font.size = Pt(12)
        h3.font.bold = True
        
        # Create custom styles
        try:
            # Maneuver style (highlighted)
            maneuver_style = styles.add_style('Maneuver', WD_STYLE_TYPE.PARAGRAPH)
            maneuver_style.font.size = Pt(11)
            maneuver_style.font.bold = True
            maneuver_style.font.color.rgb = self.COLORS["primary"]
        except:
            pass
        
        try:
            # Bailout style (warning)
            bailout_style = styles.add_style('Bailout', WD_STYLE_TYPE.PARAGRAPH)
            bailout_style.font.size = Pt(10)
            bailout_style.font.color.rgb = self.COLORS["accent"]
        except:
            pass
        
        try:
            # Caption style
            caption_style = styles.add_style('ImageCaption', WD_STYLE_TYPE.PARAGRAPH)
            caption_style.font.size = Pt(9)
            caption_style.font.italic = True
            caption_style.font.color.rgb = self.COLORS["muted"]
        except:
            pass
    
    def _add_title_page(self, procedure):
        """Add title page."""
        # Spacing
        for _ in range(4):
            self.doc.add_paragraph()
        
        # Title
        title_para = self.doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title_para.add_run(procedure.name)
        run.font.size = Pt(28)
        run.font.bold = True
        run.font.color.rgb = self.COLORS["primary"]
        
        # Subtitle - Approach
        self.doc.add_paragraph()
        approach_para = self.doc.add_paragraph()
        approach_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = approach_para.add_run(f"{procedure.surgical_approach.title()} Approach")
        run.font.size = Pt(16)
        run.font.italic = True
        
        # Region
        region_para = self.doc.add_paragraph()
        region_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = region_para.add_run(procedure.anatomical_region.replace("_", " ").title())
        run.font.size = Pt(14)
        run.font.color.rgb = self.COLORS["muted"]
        
        # Indication
        if procedure.indication:
            self.doc.add_paragraph()
            ind_para = self.doc.add_paragraph()
            ind_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = ind_para.add_run(f"Indication: {procedure.indication}")
            run.font.size = Pt(12)
        
        # Generation info
        for _ in range(4):
            self.doc.add_paragraph()
        
        info_para = self.doc.add_paragraph()
        info_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = info_para.add_run(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        run.font.size = Pt(10)
        run.font.color.rgb = self.COLORS["muted"]
        
        # Impeccable badge
        badge_para = self.doc.add_paragraph()
        badge_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = badge_para.add_run("IMPECCABLE 7-ELEMENT FORMAT")
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = self.COLORS["secondary"]
        
        self.doc.add_page_break()
    
    def _add_toc(self, procedure):
        """Add table of contents."""
        self.doc.add_heading("Table of Contents", level=1)
        
        sections = [
            ("Overview & Indications", 1),
            ("Danger Zone Registry", 1),
            ("Equipment Checklist", 1),
        ]
        
        # Add phases
        for phase in procedure.phases:
            sections.append((phase.name, 1))
            for step in phase.steps:
                sections.append((f"  {step.title}", 2))
        
        sections.extend([
            ("Complications", 1),
            ("References", 1),
        ])
        
        for section_name, level in sections:
            para = self.doc.add_paragraph()
            if level == 1:
                para.add_run(f"• {section_name}").bold = True
            else:
                para.add_run(f"    ○ {section_name}")
        
        self.doc.add_page_break()
    
    def _add_overview(self, procedure):
        """Add procedure overview."""
        self.doc.add_heading("Overview & Indications", level=1)
        
        # Indication
        if procedure.indication:
            self.doc.add_heading("Primary Indication", level=2)
            self.doc.add_paragraph(procedure.indication)
        
        # Contraindications
        if procedure.contraindications:
            self.doc.add_heading("Contraindications", level=2)
            for contra in procedure.contraindications:
                para = self.doc.add_paragraph(f"• {contra}")
        
        # Summary stats
        self.doc.add_heading("Procedure Summary", level=2)
        
        total_substeps = sum(
            len(step.substeps)
            for phase in procedure.phases
            for step in phase.steps
        )
        
        stats = [
            f"Phases: {len(procedure.phases)}",
            f"Steps: {sum(len(phase.steps) for phase in procedure.phases)}",
            f"Substeps: {total_substeps}",
            f"Danger Zones: {len(procedure.danger_zones)}",
        ]
        
        for stat in stats:
            self.doc.add_paragraph(f"• {stat}")
        
        self.doc.add_page_break()
    
    def _add_danger_zone_registry(self, danger_zones, image_assignments):
        """Add danger zone registry section."""
        self.doc.add_heading("Danger Zone Registry", level=1)
        
        intro = self.doc.add_paragraph()
        intro.add_run(
            "Critical anatomical regions requiring careful attention during the procedure. "
            "Each danger zone is cross-referenced in the relevant surgical steps."
        )
        
        for dz in danger_zones:
            # Danger zone heading
            self.doc.add_heading(f"{dz.id}: {dz.name}", level=2)
            
            # Severity badge
            severity_para = self.doc.add_paragraph()
            severity_run = severity_para.add_run(f"[{dz.severity.value.upper()}]")
            severity_run.font.bold = True
            if dz.severity.value == "critical":
                severity_run.font.color.rgb = self.COLORS["danger"]
            
            # Details table
            table = self.doc.add_table(rows=5, cols=2)
            table.style = 'Table Grid'
            
            details = [
                ("Location", dz.location),
                ("Contents", ", ".join(dz.contents)),
                ("Consequence", dz.consequence),
                ("Recognition", dz.recognition),
                ("Avoidance", dz.avoidance),
            ]
            
            for i, (label, value) in enumerate(details):
                table.cell(i, 0).text = label
                table.cell(i, 0).paragraphs[0].runs[0].bold = True
                table.cell(i, 1).text = value
            
            # Referenced by
            if dz.referenced_by:
                ref_para = self.doc.add_paragraph()
                ref_para.add_run("Referenced by: ").bold = True
                ref_para.add_run(f"Steps {', '.join(dz.referenced_by)}")
            
            self.doc.add_paragraph()  # Spacing
        
        self.doc.add_page_break()
    
    def _add_equipment_checklist(self, equipment):
        """Add equipment checklist."""
        self.doc.add_heading("Equipment Checklist", level=1)
        
        for item in equipment:
            para = self.doc.add_paragraph()
            para.add_run("☐ ")
            para.add_run(item)
        
        self.doc.add_page_break()
    
    def _add_phase(self, phase, danger_zones, image_assignments):
        """Add a procedure phase with all its steps."""
        self.doc.add_heading(phase.name, level=1)
        
        if phase.overview:
            self.doc.add_paragraph(phase.overview)
        
        for step in phase.steps:
            self._add_step(step, danger_zones, image_assignments)
    
    def _add_step(self, step, danger_zones, image_assignments):
        """Add a procedure step with all substeps."""
        self.doc.add_heading(f"{step.number}. {step.title}", level=2)
        
        if step.duration_estimate:
            duration_para = self.doc.add_paragraph()
            duration_para.add_run(f"Estimated duration: {step.duration_estimate}")
            duration_para.runs[0].font.italic = True
            duration_para.runs[0].font.color.rgb = self.COLORS["muted"]
        
        if step.critical_notes:
            for note in step.critical_notes:
                note_para = self.doc.add_paragraph()
                note_para.add_run("⚠ ").font.color.rgb = self.COLORS["accent"]
                note_para.add_run(note)
        
        for substep in step.substeps:
            self._add_substep(substep, danger_zones, image_assignments)
    
    def _add_substep(self, substep, danger_zones, image_assignments):
        """Add a substep with full 7-element format."""
        
        # Substep heading
        heading = self.doc.add_heading(f"Substep {substep.number}: {substep.title}", level=3)
        
        # Get matched images for this substep
        match_result = image_assignments.get(substep.number)
        images = match_result.images if match_result else []
        
        # Add primary image if available
        if images:
            self._add_image(images[0], substep.number, 1)
        
        # 1. MEASUREMENTS
        if substep.measurements:
            self.doc.add_paragraph().add_run("MEASUREMENTS").bold = True
            for m in substep.measurements:
                self.doc.add_paragraph(f"• {m.description}: {m.value} ({m.reference})")
        
        # 2. TRAJECTORY
        if substep.trajectory:
            self.doc.add_paragraph().add_run("TRAJECTORY").bold = True
            traj = substep.trajectory
            self.doc.add_paragraph(f"Entry: {traj.entry_point}")
            self.doc.add_paragraph(f"Target: {traj.target_point}")
            if traj.angle:
                self.doc.add_paragraph(f"Angle: {traj.angle}")
        
        # 3. INSTRUMENTS
        if substep.instruments:
            self.doc.add_paragraph().add_run("INSTRUMENTS").bold = True
            for inst in substep.instruments:
                inst_text = f"• {inst.name}"
                if inst.settings:
                    inst_text += f" ({inst.settings})"
                if inst.notes:
                    inst_text += f" - {inst.notes}"
                self.doc.add_paragraph(inst_text)
        
        # 4. THE MANEUVER (highlighted)
        if substep.the_maneuver:
            self.doc.add_paragraph()
            maneuver_header = self.doc.add_paragraph()
            run = maneuver_header.add_run("═" * 50)
            run.font.color.rgb = self.COLORS["primary"]
            
            title_para = self.doc.add_paragraph()
            title_para.add_run("THE MANEUVER").bold = True
            title_para.runs[0].font.color.rgb = self.COLORS["primary"]
            title_para.runs[0].font.size = Pt(12)
            
            maneuver = substep.the_maneuver
            maneuver_para = self.doc.add_paragraph()
            maneuver_para.add_run(f"{maneuver.action} ").bold = True
            maneuver_para.add_run(f"using {maneuver.instrument} ")
            maneuver_para.add_run(f"with {maneuver.technique}")
            
            if maneuver.endpoint:
                endpoint_para = self.doc.add_paragraph()
                endpoint_para.add_run("Endpoint: ").bold = True
                endpoint_para.add_run(maneuver.endpoint)
            
            footer_para = self.doc.add_paragraph()
            run = footer_para.add_run("═" * 50)
            run.font.color.rgb = self.COLORS["primary"]
        
        # Add secondary image showing technique if available
        if len(images) > 1:
            self._add_image(images[1], substep.number, 2)
        
        # 5. BAILOUT PROTOCOL
        if substep.bailout:
            self.doc.add_paragraph()
            bailout_header = self.doc.add_paragraph()
            run = bailout_header.add_run("⚠️ BAILOUT PROTOCOL")
            run.bold = True
            run.font.color.rgb = self.COLORS["accent"]
            
            bailout = substep.bailout
            
            if_para = self.doc.add_paragraph()
            if_para.add_run("IF: ").bold = True
            if_para.add_run(bailout.trigger)
            if_para.runs[0].font.color.rgb = self.COLORS["accent"]
            
            then_para = self.doc.add_paragraph()
            then_para.add_run("THEN:").bold = True
            
            for action in bailout.actions:
                action_text = f"  {action.step_number}. {action.action}"
                if action.instrument:
                    action_text += f" ({action.instrument})"
                self.doc.add_paragraph(action_text)
            
            if bailout.abort_criteria:
                abort_para = self.doc.add_paragraph()
                abort_para.add_run("ABORT IF: ").bold = True
                abort_para.add_run(bailout.abort_criteria)
                abort_para.runs[0].font.color.rgb = self.COLORS["danger"]
        
        # 6. DANGER ZONE REFERENCES
        if substep.danger_zone_refs:
            self.doc.add_paragraph()
            dz_para = self.doc.add_paragraph()
            run = dz_para.add_run("🔴 DANGER ZONES: ")
            run.bold = True
            run.font.color.rgb = self.COLORS["danger"]
            
            dz_names = []
            for ref in substep.danger_zone_refs:
                for dz in danger_zones:
                    if dz.id == ref:
                        dz_names.append(f"{dz.id} ({dz.name})")
                        break
            
            dz_para.add_run(", ".join(dz_names))
        
        # 7. VISUAL DESCRIPTION
        if substep.visual:
            self.doc.add_paragraph()
            visual_header = self.doc.add_paragraph()
            visual_header.add_run("VISUAL CUES").bold = True
            
            visual = substep.visual
            
            if visual.expected_view:
                self.doc.add_paragraph(f"Expected view: {visual.expected_view}")
            
            if visual.landmarks:
                self.doc.add_paragraph(f"Landmarks: {', '.join(visual.landmarks)}")
            
            if visual.color_cues:
                self.doc.add_paragraph(f"Color cues: {visual.color_cues}")
            
            if visual.warning_signs:
                warn_para = self.doc.add_paragraph()
                warn_para.add_run("Warning signs: ").bold = True
                warn_para.add_run(", ".join(visual.warning_signs))
                warn_para.runs[0].font.color.rgb = self.COLORS["accent"]
        
        # Add remaining images
        for i, img in enumerate(images[2:], start=3):
            self._add_image(img, substep.number, i)
        
        # Tips
        if substep.tips:
            self.doc.add_paragraph()
            tips_header = self.doc.add_paragraph()
            tips_header.add_run("💡 Tips").bold = True
            for tip in substep.tips:
                self.doc.add_paragraph(f"• {tip}")
        
        # Spacing before next substep
        self.doc.add_paragraph()
    
    def _add_image(self, matched_image, substep_number: str, image_num: int):
        """Add an image with caption."""
        filepath = matched_image.filepath
        
        if not os.path.exists(filepath):
            logger.warning(f"Image not found: {filepath}")
            return
        
        self.figure_counter += 1
        figure_num = f"{substep_number}.{image_num}"
        
        try:
            # Add image
            self.doc.add_picture(filepath, width=Inches(self.image_width))
            
            # Center
            last_para = self.doc.paragraphs[-1]
            last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Caption
            caption_para = self.doc.add_paragraph()
            caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            caption_text = f"Figure {figure_num}: "
            if matched_image.description:
                caption_text += matched_image.description[:120]
            else:
                caption_text += matched_image.filename
            
            caption_text += f" (Source: {matched_image.source})"
            
            if matched_image.score and matched_image.score.total > 0:
                caption_text += f" [Match: {matched_image.score.total:.0%}]"
            
            run = caption_para.add_run(caption_text)
            run.font.size = Pt(9)
            run.font.italic = True
            run.font.color.rgb = self.COLORS["muted"]
            
            self.doc.add_paragraph()  # Spacing
            
        except Exception as e:
            logger.error(f"Error adding image {filepath}: {e}")
    
    def _add_complications(self, complications):
        """Add complications section."""
        self.doc.add_page_break()
        self.doc.add_heading("Complications", level=1)
        
        for comp in complications:
            self.doc.add_heading(comp.get('name', 'Unknown'), level=2)
            
            if comp.get('risk_level'):
                risk_para = self.doc.add_paragraph()
                risk_para.add_run(f"Risk Level: {comp['risk_level'].upper()}")
                risk_para.runs[0].bold = True
            
            if comp.get('prevention'):
                prev_para = self.doc.add_paragraph()
                prev_para.add_run("Prevention: ").bold = True
                prev_para.add_run(comp['prevention'])
            
            if comp.get('management'):
                mgmt_para = self.doc.add_paragraph()
                mgmt_para.add_run("Management: ").bold = True
                mgmt_para.add_run(comp['management'])
    
    def _add_references(self, references):
        """Add references section."""
        self.doc.add_page_break()
        self.doc.add_heading("References", level=1)
        
        for i, ref in enumerate(references, 1):
            self.doc.add_paragraph(f"{i}. {ref}")
