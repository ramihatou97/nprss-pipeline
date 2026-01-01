#!/usr/bin/env python3
"""
STAGE 2: DOCUMENT CREATION
Creates Word document with embedded images from aggregated metadata
"""

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.style import WD_STYLE_TYPE
except ImportError:
    print("Error: python-docx not installed")
    print("Run: pip install python-docx")
    exit(1)


class NeuroDocumentGenerator:
    def __init__(self, structure_path: str = "./document_input/document_structure.json"):
        self.structure_path = Path(structure_path)
        self.structure = {}
        self.doc = None
        self.figure_counter = 0
        
    def load_structure(self) -> dict:
        """Load document structure from JSON"""
        with open(self.structure_path, 'r') as f:
            self.structure = json.load(f)
        return self.structure
    
    def create_document(self, output_path: str = "Neurosurgical_Image_Reference.docx"):
        """Generate complete Word document"""
        
        self.doc = Document()
        self._setup_styles()
        
        # Title page
        self._add_title_page()
        
        # Table of contents placeholder
        self._add_toc()
        
        # Add each section
        sections = self.structure.get('sections', [])
        for idx, section in enumerate(sections):
            self._add_section(section, idx + 1)
        
        # Save
        self.doc.save(output_path)
        print(f"\n✓ Document saved: {output_path}")
        print(f"  Total figures: {self.figure_counter}")
        
        return output_path
    
    def _setup_styles(self):
        """Configure document styles"""
        styles = self.doc.styles
        
        # Heading 1 style
        h1_style = styles['Heading 1']
        h1_style.font.size = Pt(18)
        h1_style.font.bold = True
        h1_style.font.color.rgb = RGBColor(0, 51, 102)
        
        # Heading 2 style
        h2_style = styles['Heading 2']
        h2_style.font.size = Pt(14)
        h2_style.font.bold = True
        h2_style.font.color.rgb = RGBColor(0, 76, 153)
        
        # Caption style
        try:
            caption_style = styles.add_style('ImageCaption', WD_STYLE_TYPE.PARAGRAPH)
            caption_style.font.size = Pt(10)
            caption_style.font.italic = True
            caption_style.font.color.rgb = RGBColor(80, 80, 80)
        except:
            pass  # Style may already exist
    
    def _add_title_page(self):
        """Add title page"""
        title = self.structure.get('title', 'Neurosurgical Image Reference')
        subtitle = self.structure.get('subtitle', '')
        
        # Add spacing
        for _ in range(3):
            self.doc.add_paragraph()
        
        # Title
        title_para = self.doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title_para.add_run(title)
        run.font.size = Pt(28)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0, 51, 102)
        
        # Subtitle
        if subtitle:
            sub_para = self.doc.add_paragraph()
            sub_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = sub_para.add_run(subtitle)
            run.font.size = Pt(14)
            run.font.italic = True
        
        # Stats
        stats = self.structure.get('stats', {})
        if stats:
            self.doc.add_paragraph()
            stats_para = self.doc.add_paragraph()
            stats_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            stats_text = f"Images: {stats.get('images', 0)} | 3D Models: {stats.get('models', 0)} | PDFs: {stats.get('pdfs', 0)}"
            run = stats_para.add_run(stats_text)
            run.font.size = Pt(11)
        
        # Date
        self.doc.add_paragraph()
        date_para = self.doc.add_paragraph()
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        date_str = datetime.now().strftime("%B %d, %Y")
        run = date_para.add_run(f"Generated: {date_str}")
        run.font.size = Pt(10)
        
        # Page break
        self.doc.add_page_break()
    
    def _add_toc(self):
        """Add table of contents"""
        self.doc.add_heading("Table of Contents", level=1)
        
        sections = self.structure.get('sections', [])
        for idx, section in enumerate(sections):
            name = section.get('name', f'Section {idx+1}')
            count = section.get('image_count', 0)
            
            toc_para = self.doc.add_paragraph()
            toc_para.add_run(f"{idx+1}. {name}").bold = True
            toc_para.add_run(f" ({count} images)")
        
        self.doc.add_page_break()
    
    def _add_section(self, section: dict, section_num: int):
        """Add a section with all its images"""
        name = section.get('name', f'Section {section_num}')
        images = section.get('images', [])
        
        # Section heading
        self.doc.add_heading(f"{section_num}. {name}", level=1)
        
        # Brief intro
        intro_para = self.doc.add_paragraph()
        intro_para.add_run(f"This section contains {len(images)} images from {section.get('source', 'various sources')}.")
        
        # Add each image
        for img_idx, img in enumerate(images):
            self._add_image_with_caption(img, section_num, img_idx + 1)
        
        # Page break between sections
        if section_num < len(self.structure.get('sections', [])):
            self.doc.add_page_break()
    
    def _add_image_with_caption(self, img: dict, section_num: int, img_num: int):
        """Add single image with caption"""
        filepath = img.get('filepath', '')
        description = img.get('description', '')
        filename = img.get('filename', '')
        source = img.get('source', '')
        
        if not os.path.exists(filepath):
            # Try relative path from document_input
            alt_path = Path(self.structure_path).parent.parent / filepath
            if os.path.exists(alt_path):
                filepath = str(alt_path)
            else:
                print(f"  Warning: Image not found: {filepath}")
                return
        
        self.figure_counter += 1
        figure_num = f"{section_num}.{img_num}"
        
        try:
            # Add image
            self.doc.add_picture(filepath, width=Inches(5.5))
            
            # Center the image
            last_paragraph = self.doc.paragraphs[-1]
            last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            # Add caption
            caption_para = self.doc.add_paragraph()
            caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            
            caption_text = f"Figure {figure_num}: "
            if description:
                caption_text += description[:150]
            else:
                caption_text += filename
            
            if source:
                caption_text += f" (Source: {source})"
            
            run = caption_para.add_run(caption_text)
            run.font.size = Pt(10)
            run.font.italic = True
            
            # Add spacing
            self.doc.add_paragraph()
            
        except Exception as e:
            print(f"  Error adding image {filepath}: {e}")
    
    def create_from_images_dict(self, images_dict: dict, output_path: str = "output.docx"):
        """Create document directly from IMAGES dictionary format"""
        
        # Convert IMAGES dict to structure format
        self.structure = {
            "title": "Neurosurgical Image Reference",
            "subtitle": f"Generated from {len(images_dict)} sections",
            "stats": {},
            "sections": []
        }
        
        total_images = 0
        for section_name, images in images_dict.items():
            section_images = []
            for item in images:
                if len(item) >= 2:
                    filename = item[0]
                    filepath = item[1]
                    description = item[2] if len(item) > 2 else ""
                    
                    section_images.append({
                        "filename": filename,
                        "filepath": filepath,
                        "description": description,
                        "source": ""
                    })
                    total_images += 1
            
            if section_images:
                self.structure["sections"].append({
                    "name": section_name.replace('_', ' '),
                    "image_count": len(section_images),
                    "images": section_images
                })
        
        self.structure["stats"]["images"] = total_images
        
        return self.create_document(output_path)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Word document from scraped images')
    parser.add_argument('--input', '-i', default='./document_input/document_structure.json',
                        help='Document structure JSON file')
    parser.add_argument('--output', '-o', default='Neurosurgical_Image_Reference.docx',
                        help='Output Word document path')
    parser.add_argument('--images-dict', '-d', default=None,
                        help='Use Python IMAGES dict file instead of JSON structure')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  DOCUMENT GENERATION")
    print("=" * 60)
    
    generator = NeuroDocumentGenerator(args.input)
    
    if args.images_dict:
        # Load from Python IMAGES dict
        print(f"\n  Loading IMAGES dict from: {args.images_dict}")
        
        # Execute the Python file to get IMAGES
        with open(args.images_dict, 'r') as f:
            code = f.read()
        
        local_vars = {}
        exec(code, {}, local_vars)
        images_dict = local_vars.get('IMAGES', {})
        
        print(f"  Found {len(images_dict)} sections")
        generator.create_from_images_dict(images_dict, args.output)
    else:
        # Load from JSON structure
        print(f"\n  Loading structure from: {args.input}")
        generator.load_structure()
        
        sections = generator.structure.get('sections', [])
        print(f"  Found {len(sections)} sections")
        
        generator.create_document(args.output)
    
    print("\n" + "=" * 60)
    print("  DOCUMENT GENERATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
