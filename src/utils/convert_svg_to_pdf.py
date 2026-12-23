#!/usr/bin/env python3
"""
Convert SVG to PDF for LaTeX inclusion.
This script converts SVG files from diagrams/system_model/ to PDFs in docs/images/

Can convert:
- system_architecture.svg (for main.tex)
- adversary_detection_system_model.svg (for Adversary_Detection_Manuscript_LaTeX.tex)
- realtime_defense_system_model.svg (for Real_Time_Manipulation_Detection_LaTeX.tex)

Can be run from any directory - automatically finds SVG files.
"""

import sys
import os
from pathlib import Path

def find_project_root():
    """Find the project root directory (where this script is located)."""
    # This script is in utils/, so project root is parent
    script_dir = Path(__file__).parent.absolute()
    return script_dir.parent

def convert_svg_to_pdf(svg_path=None, pdf_path=None):
    """
    Convert SVG to PDF using available tools.
    
    Args:
        svg_path: Path to SVG file (if None, searches in diagrams/system_model/)
        pdf_path: Path to output PDF file (if None, outputs to docs/images/)
    
    Returns:
        bool: True if conversion successful, False otherwise
    """
    project_root = find_project_root()
    
    # Default paths
    if svg_path is None:
        svg_path = project_root  / "diagrams" / "system_model" / "system_architecture.svg"
    else:
        svg_path = Path(svg_path)
    
    if pdf_path is None:
        # Output PDF to docs/images/ for LaTeX to find it
        pdf_path = project_root / "docs" / "images" / "system_architecture.pdf"
    else:
        pdf_path = Path(pdf_path)
    
    # Convert to absolute paths
    svg_path = svg_path.resolve()
    pdf_path = pdf_path.resolve()
    
    if not svg_path.exists():
        print(f"Error: {svg_path} not found")
        return False
    
    # Check if PDF is newer than SVG (skip conversion if up-to-date)
    if pdf_path.exists():
        svg_mtime = svg_path.stat().st_mtime
        pdf_mtime = pdf_path.stat().st_mtime
        if pdf_mtime >= svg_mtime:
            print(f"PDF is up-to-date: {pdf_path.name}")
            return True
    
    # Try Inkscape first (best quality: handles gradients/patterns, no black areas)
    try:
        import subprocess
        print(f"Converting {svg_path.name} to {pdf_path.name} using Inkscape...")
        subprocess.run(
            ['inkscape', str(svg_path), '--export-filename=' + str(pdf_path), '--export-type=pdf'],
            capture_output=True,
            text=True,
            check=True,
            timeout=120
        )
        print(f"Success! Created {pdf_path}")
        return True
    except FileNotFoundError:
        pass  # Inkscape not in PATH, try next
    except subprocess.CalledProcessError:
        pass
    except Exception:
        pass
    
    # Try cairosvg (Cairo-based; best fidelity: preserves shapes, gradients, patterns)
    try:
        import cairosvg
        print(f"Converting {svg_path.name} to {pdf_path.name} using cairosvg...")
        cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
        print(f"Success! Created {pdf_path}")
        return True
    except ImportError:
        pass  # cairosvg not installed, try next
    except Exception as e:
        print(f"cairosvg failed: {e}")
    
    # Try svglib + reportlab (Windows-compatible; may drop gradients/shapes)
    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPDF
        print(f"Converting {svg_path.name} to {pdf_path.name} using svglib...")
        drawing = svg2rlg(str(svg_path))
        if drawing is None:
            raise ValueError(f"Could not parse SVG file {svg_path}")
        renderPDF.drawToFile(drawing, str(pdf_path))
        print(f"Success! Created {pdf_path}")
        return True
    except ImportError:
        pass
    except Exception as e:
        print(f"svglib failed: {e}")
    
    # If all methods fail, provide instructions
    print("\n" + "="*60)
    print("ERROR: Could not convert SVG to PDF automatically.")
    print("="*60)
    print("\nPlease install one of the following:")
    print("\nOption 1: Install svglib + reportlab (Recommended for Windows)")
    print("  pip install svglib reportlab")
    print("\nOption 2: Install cairosvg (Python library, requires Cairo C library)")
    print("  pip install cairosvg")
    print("  Note: On Windows, you may also need GTK+ Runtime")
    print("\nOption 3: Install Inkscape (standalone application)")
    print("  Download from: https://inkscape.org/release/")
    print("  Make sure it's in your system PATH")
    print("\nOption 4: Convert manually")
    print(f"  Open {svg_path} in Inkscape or any SVG editor")
    print(f"  Export/Save as {pdf_path}")
    print("="*60)
    return False

def convert_all_system_models():
    """
    Convert all system model SVG files to PDF.
    Returns True if all conversions succeeded, False otherwise.
    """
    project_root = find_project_root()
    system_model_dir = project_root  / "diagrams" / "system_model"
    images_dir = project_root / "docs" / "images"
    
    # Ensure images directory exists
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # List of SVG files to convert (renamed set only)
    svg_files = [
        "problem_statement.svg",              # For problem_statement.tex
        "system_model.svg",                   # For proposed_approach.tex
        "proposed_solution_model.svg",        # For proposed_approach.tex
        "trust_management_system_tms_assessment.svg",  # TMS assessment diagram
    ]
    
    all_success = True
    for svg_file in svg_files:
        svg_path = system_model_dir / svg_file
        if svg_path.exists():
            # Output PDF with same name but .pdf extension directly in images/
            pdf_file = svg_file.replace(".svg", ".pdf")
            pdf_path = images_dir / pdf_file
            success = convert_svg_to_pdf(svg_path, pdf_path)
            if not success:
                all_success = False
        else:
            print(f"Warning: {svg_file} not found, skipping...")
    
    return all_success

if __name__ == "__main__":
    # If no arguments, convert all system models
    if len(sys.argv) == 1:
        success = convert_all_system_models()
        sys.exit(0 if success else 1)
    else:
        # Allow command-line arguments for custom paths
        svg_path = sys.argv[1] if len(sys.argv) > 1 else None
        pdf_path = sys.argv[2] if len(sys.argv) > 2 else None
        
        success = convert_svg_to_pdf(svg_path, pdf_path)
        sys.exit(0 if success else 1)

