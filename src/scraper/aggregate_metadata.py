#!/usr/bin/env python3
"""
STAGE 1: METADATA AGGREGATION
Reads all _metadata.json files from scraper output
Generates unified IMAGES dictionary for document creation
"""

import os
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any

class MetadataAggregator:
    def __init__(self, scraped_dir: str = "./scraped_images"):
        self.scraped_dir = Path(scraped_dir)
        self.master_metadata = {}
        self.all_images = defaultdict(list)
        self.section_order = []
        
    def load_master_metadata(self) -> dict:
        """Load the master metadata file from scraper"""
        master_path = self.scraped_dir / "_master_metadata.json"
        if master_path.exists():
            with open(master_path, 'r') as f:
                self.master_metadata = json.load(f)
        return self.master_metadata
    
    def discover_metadata_files(self) -> List[Path]:
        """Find all _metadata.json files in scraped directories"""
        metadata_files = []
        for root, dirs, files in os.walk(self.scraped_dir):
            for file in files:
                if file == "_metadata.json":
                    metadata_files.append(Path(root) / file)
        return metadata_files
    
    def load_all_metadata(self) -> Dict[str, Any]:
        """Load and parse all metadata files"""
        all_meta = {}
        
        for meta_path in self.discover_metadata_files():
            try:
                with open(meta_path, 'r') as f:
                    data = json.load(f)
                    
                # Determine section name
                section = data.get('section') or data.get('topic') or meta_path.parent.name
                source = data.get('source', 'unknown')
                
                # Normalize section name
                section_key = self._normalize_section_name(section, source)
                
                # Extract images
                images = data.get('images', [])
                if isinstance(images, list):
                    for img in images:
                        if isinstance(img, dict):
                            img_entry = {
                                'filename': img.get('filename', ''),
                                'filepath': str(meta_path.parent / img.get('filename', '')),
                                'url': img.get('url', ''),
                                'description': img.get('description', ''),
                                'source': source,
                                'section': section
                            }
                            self.all_images[section_key].append(img_entry)
                
                all_meta[str(meta_path)] = data
                
                if section_key not in self.section_order:
                    self.section_order.append(section_key)
                    
            except Exception as e:
                print(f"  Warning: Could not load {meta_path}: {e}")
                
        return all_meta
    
    def _normalize_section_name(self, section: str, source: str) -> str:
        """Create consistent section naming"""
        # Clean up section name
        section = section.replace('_', ' ').replace('-', ' ').title()
        
        # Add source prefix for clarity
        source_prefixes = {
            'neurosurgicalatlas': 'Atlas',
            'rhoton_collection': 'Rhoton',
            'sketchfab': '3D',
            'pmc': 'PMC',
            'google': 'Web',
            'bing': 'Web',
            'ddg': 'Web',
            'web': 'Web'
        }
        
        prefix = source_prefixes.get(source, '')
        if prefix and not section.startswith(prefix):
            return f"{prefix}: {section}"
        return section
    
    def generate_images_dict(self, format: str = 'python') -> str:
        """Generate IMAGES dictionary in requested format"""
        
        # Sort sections logically
        sorted_sections = self._sort_sections()
        
        images_dict = {}
        for idx, section in enumerate(sorted_sections):
            section_key = f"{idx+1:02d}_{section.replace(' ', '_').replace(':', '_')}"
            images_dict[section_key] = [
                (img['filename'], img['filepath'], img['description'])
                for img in self.all_images[section]
                if os.path.exists(img['filepath'])
            ]
        
        if format == 'python':
            return self._format_python_dict(images_dict)
        elif format == 'json':
            return json.dumps(images_dict, indent=4)
        else:
            return str(images_dict)
    
    def _sort_sections(self) -> List[str]:
        """Sort sections in logical order for document"""
        # Priority order for sources
        priority = {
            'Atlas': 1,
            'Rhoton': 2,
            '3D': 3,
            'PMC': 4,
            'Web': 5
        }
        
        def sort_key(section):
            for prefix, pri in priority.items():
                if section.startswith(prefix):
                    return (pri, section)
            return (99, section)
        
        return sorted(self.section_order, key=sort_key)
    
    def _format_python_dict(self, images_dict: dict) -> str:
        """Format as valid Python dictionary"""
        lines = ["IMAGES = {"]
        
        for section, images in images_dict.items():
            lines.append(f'    "{section}": [')
            for filename, filepath, description in images:
                # Escape quotes in description
                desc_escaped = description.replace('"', '\\"').replace('\n', ' ')[:100]
                lines.append(f'        ("{filename}", r"{filepath}", "{desc_escaped}"),')
            lines.append("    ],")
        
        lines.append("}")
        return "\n".join(lines)
    
    def generate_document_structure(self) -> dict:
        """Generate complete document structure for Word generation"""
        
        sorted_sections = self._sort_sections()
        
        structure = {
            "title": "Neurosurgical Anatomical Image Reference",
            "subtitle": f"Generated from {len(self.master_metadata.get('sources', []))} sources",
            "generated_at": self.master_metadata.get('completed_at', ''),
            "stats": self.master_metadata.get('stats', {}),
            "sections": []
        }
        
        for section in sorted_sections:
            images = self.all_images[section]
            if not images:
                continue
                
            # Filter to existing files
            valid_images = [
                img for img in images 
                if os.path.exists(img['filepath'])
            ]
            
            if valid_images:
                structure["sections"].append({
                    "name": section,
                    "image_count": len(valid_images),
                    "images": [
                        {
                            "filename": img['filename'],
                            "filepath": img['filepath'],
                            "description": img['description'],
                            "source": img['source']
                        }
                        for img in valid_images
                    ]
                })
        
        return structure
    
    def save_outputs(self, output_dir: str = "./document_input"):
        """Save all aggregated outputs"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 1. Python IMAGES dict
        images_py = self.generate_images_dict(format='python')
        with open(output_path / "images_dict.py", 'w') as f:
            f.write("# Auto-generated IMAGES dictionary\n")
            f.write("# Use with create_word_document.py\n\n")
            f.write(images_py)
        
        # 2. JSON structure
        structure = self.generate_document_structure()
        with open(output_path / "document_structure.json", 'w') as f:
            json.dump(structure, f, indent=2)
        
        # 3. Summary report
        summary = self._generate_summary()
        with open(output_path / "summary.txt", 'w') as f:
            f.write(summary)
        
        print(f"\n✓ Outputs saved to {output_path}/")
        print(f"  - images_dict.py       (Python IMAGES dict)")
        print(f"  - document_structure.json (Full structure)")
        print(f"  - summary.txt          (Statistics)")
        
        return output_path
    
    def _generate_summary(self) -> str:
        """Generate summary statistics"""
        total_images = sum(len(imgs) for imgs in self.all_images.values())
        total_sections = len(self.section_order)
        
        lines = [
            "=" * 60,
            "SCRAPER OUTPUT SUMMARY",
            "=" * 60,
            "",
            f"Total Sections: {total_sections}",
            f"Total Images:   {total_images}",
            "",
            "By Source:",
            "-" * 40
        ]
        
        source_counts = defaultdict(int)
        for section, images in self.all_images.items():
            for img in images:
                source_counts[img['source']] += 1
        
        for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {source:20s}: {count:5d} images")
        
        lines.extend([
            "",
            "Sections:",
            "-" * 40
        ])
        
        for section in self._sort_sections():
            count = len(self.all_images[section])
            lines.append(f"  {section[:40]:40s}: {count:5d} images")
        
        return "\n".join(lines)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Aggregate scraped image metadata')
    parser.add_argument('--input', '-i', default='./scraped_images',
                        help='Scraped images directory')
    parser.add_argument('--output', '-o', default='./document_input',
                        help='Output directory for aggregated data')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  METADATA AGGREGATION")
    print("=" * 60)
    print(f"\n  Input:  {args.input}")
    print(f"  Output: {args.output}\n")
    
    aggregator = MetadataAggregator(args.input)
    
    print("  Loading master metadata...")
    aggregator.load_master_metadata()
    
    print("  Discovering metadata files...")
    files = aggregator.discover_metadata_files()
    print(f"  Found {len(files)} metadata files")
    
    print("  Loading all metadata...")
    aggregator.load_all_metadata()
    
    print("  Generating outputs...")
    aggregator.save_outputs(args.output)
    
    print("\n" + "=" * 60)
    print("  AGGREGATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
