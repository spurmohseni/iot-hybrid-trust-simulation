#!/usr/bin/env python3
"""
Trim SVG viewBox to content bounds (remove empty borders).
Tries svglib for bounds; falls back to parsing SVG XML for translate/rect/image/path.
Call with one or more SVG file paths; edits files in place.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _collect_points(elem, cx: float, cy: float, points: list) -> None:
    """Recursively collect (x,y) points from elem and children with accumulated transform."""
    tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
    transform = elem.get("transform") or ""
    tx, ty = cx, cy
    m = re.search(r"translate\s*\(\s*([-\d.]+)\s*[,]\s*([-\d.]+)\s*\)", transform)
    if m:
        tx = cx + float(m.group(1))
        ty = cy + float(m.group(2))
    if tag == "rect":
        x = float(elem.get("x", 0))
        y = float(elem.get("y", 0))
        w = float(elem.get("width", 0))
        h = float(elem.get("height", 0))
        points.extend([(tx + x, ty + y), (tx + x + w, ty + y + h)])
    elif tag == "image":
        x = float(elem.get("x", 0))
        y = float(elem.get("y", 0))
        w = float(elem.get("width", 0))
        h = float(elem.get("height", 0))
        points.extend([(tx + x, ty + y), (tx + x + w, ty + y + h)])
    elif tag == "path":
        d = elem.get("d") or ""
        for m in re.finditer(r"[ML]\s*([-\d.]+)\s*[,]\s*([-\d.]+)", d):
            points.append((tx + float(m.group(1)), ty + float(m.group(2))))
        for m in re.finditer(r"[ML]\s*([-\d.]+)\s+([-\d.]+)", d):
            points.append((tx + float(m.group(1)), ty + float(m.group(2))))
    else:
        points.append((tx, ty))
    for child in elem:
        _collect_points(child, tx, ty, points)


def _bounds_from_xml(svg_path: Path, margin: float):
    """Approximate content bounds by parsing SVG: translate(tx,ty), rect, image, path d."""
    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()
        points = []
        _collect_points(root, 0.0, 0.0, points)
        if not points:
            return None
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max_x - min_x + 2 * margin
        h = max_y - min_y + 2 * margin
        if w <= 0 or h <= 0:
            return None
        return (min_x - margin, min_y - margin, w, h)
    except Exception:
        return None


def get_drawing_bounds(svg_path: Path, margin: float = 5.0):
    """Get (min_x, min_y, width, height) of SVG content. Tries svglib then XML fallback."""
    try:
        from svglib.svglib import svg2rlg
        drawing = svg2rlg(str(svg_path))
        if drawing is not None:
            try:
                bounds = drawing.getBounds()
                if bounds and len(bounds) == 4:
                    x1, y1, x2, y2 = bounds
                    w, h = x2 - x1, y2 - y1
                    if w > 0 and h > 0:
                        return (x1 - margin, y1 - margin, w + 2 * margin, h + 2 * margin)
            except Exception:
                pass
    except Exception:
        pass
    return _bounds_from_xml(svg_path, margin)


def trim_svg_viewbox(svg_path: Path, margin: float = 5.0) -> bool:
    """Update SVG file so viewBox (and width/height) match content bounds. Returns True if updated."""
    svg_path = Path(svg_path).resolve()
    if not svg_path.is_file() or svg_path.suffix.lower() != ".svg":
        return False
    bounds = get_drawing_bounds(svg_path, margin)
    if not bounds:
        return False
    min_x, min_y, w, h = bounds
    new_viewbox = f"{min_x} {min_y} {w} {h}"
    # Read file as text to preserve formatting and namespaces
    text = svg_path.read_text(encoding="utf-8", errors="replace")
    # Replace viewBox="..."; allow for different spacing
    viewbox_pat = re.compile(r'\bviewBox\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
    if not viewbox_pat.search(text):
        return False
    text = viewbox_pat.sub(f'viewBox="{new_viewbox}"', text, count=1)
    # Optionally set width/height to same aspect so it scales
    width_pat = re.compile(r'\bwidth\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
    height_pat = re.compile(r'\bheight\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
    if width_pat.search(text):
        text = width_pat.sub(f'width="{w}"', text, count=1)
    if height_pat.search(text):
        text = height_pat.sub(f'height="{h}"', text, count=1)
    svg_path.write_text(text, encoding="utf-8")
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: trim_svg_viewbox.py <svg_file> [<svg_file> ...]", file=sys.stderr)
        return 1
    margin = 5.0
    n = 0
    for path in sys.argv[1:]:
        p = Path(path)
        if trim_svg_viewbox(p, margin):
            print(f"Trimmed: {p}")
            n += 1
        else:
            print(f"Skip/fail: {p}", file=sys.stderr)
    return 0 if n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
