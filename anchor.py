"""Provides specialized spatial text and image bounding box anchoring for PDF pages.

This module ports the core ideas of the allenai/olmocr spatial `pdfreport` rendering approach
to intercept `pypdf` operations, transform text and image coordinates to a unified dimensional grid,
and output strings that provide layout and structural signals out-of-band to the OCR LLM.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Union

from ftfy import fix_text
from pypdf import PdfReader


@dataclass
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0


@dataclass
class Element:
    box: BoundingBox


@dataclass
class TextElement(Element):
    text: str


@dataclass
class ImageElement(Element):
    pass


@dataclass
class PageReport:
    image_elements: List[ImageElement] = field(default_factory=list)
    text_elements: List[TextElement] = field(default_factory=list)


def _mult(m1: tuple, m2: tuple) -> tuple:
    """Multiplies two affine transformation matrices."""
    return (
        m1[0] * m2[0] + m1[1] * m2[2],
        m1[0] * m2[1] + m1[1] * m2[3],
        m1[2] * m2[0] + m1[3] * m2[2],
        m1[2] * m2[1] + m1[3] * m2[3],
        m1[4] * m2[0] + m1[5] * m2[2] + m2[4],
        m1[4] * m2[1] + m1[5] * m2[3] + m2[5],
    )


def _transform_point(pt: Tuple[float, float], m: tuple) -> Tuple[float, float]:
    """Transforms a point (x, y) by an affine matrix."""
    return (
        pt[0] * m[0] + pt[1] * m[2] + m[4],
        pt[0] * m[1] + pt[1] * m[3] + m[5],
    )


def _cleanup_element_text(text: str) -> str:
    """Cleans up malformed unicode artifacts from PDF extraction."""
    # Run ftfy to repair bad encodings/smart quotes
    text = fix_text(text)
    # Strip leading/trailing structural spaces
    text = text.strip()
    return text


def _cap_split_string(text: str, max_length: int = 250) -> List[str]:
    """Splits a very long string into chunks for anchoring to avoid overwhelming."""
    if len(text) <= max_length:
        return [text]
    return [text[i : i + max_length] for i in range(0, len(text), max_length)]


def _merge_image_elements(image_elements: List[ImageElement], tolerance: float = 2.0) -> List[ImageElement]:
    """Merges overlapping or extremely close ImageElements using a Union-Find approach."""
    if not image_elements:
        return []

    parent = list(range(len(image_elements)))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # Rect overlap check with tolerance
    def is_close(box1: BoundingBox, box2: BoundingBox) -> bool:
        return not (
            box1.x1 < box2.x0 - tolerance
            or box1.x0 > box2.x1 + tolerance
            or box1.y1 < box2.y0 - tolerance
            or box1.y0 > box2.y1 + tolerance
        )

    # N^2 comparison algorithm - safe for typically low numbers of images per page
    for i in range(len(image_elements)):
        for j in range(i + 1, len(image_elements)):
            if is_close(image_elements[i].box, image_elements[j].box):
                union(i, j)

    # Group the elements by root
    groups = {}
    for i in range(len(image_elements)):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(image_elements[i])

    # Merge each group into a single BoundingBox spanning the min/max coordinates
    merged_elements = []
    for group in groups.values():
        min_x0 = min(el.box.x0 for el in group)
        min_y0 = min(el.box.y0 for el in group)
        max_x1 = max(el.box.x1 for el in group)
        max_y1 = max(el.box.y1 for el in group)
        merged_elements.append(ImageElement(BoundingBox(min_x0, min_y0, max_x1, max_y1)))

    return merged_elements


def _pdf_report(pdf_path: str, page_num: int) -> PageReport:
    """Analyzes a specific page of a PDF file to extract spatial text and image locations."""
    reader = PdfReader(pdf_path)
    # pypdf pages are 0-indexed; DocumentProcessor uses 1-indexed integers
    page = reader.pages[page_num - 1]
    
    report = PageReport()
    
    # State stacks for graphics state
    ctm_stack = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    
    def visitor_body(text, cm, tm, fontDict, fontSize):
        """Called for every string inside the PDF page text rendering stream."""
        if not text.strip():
            return
            
        clean_text = _cleanup_element_text(text)
        if not clean_text:
            return

        # Handle text chunks over 250 characters
        chunks = _cap_split_string(clean_text)
        
        # We need the absolute position of the text bounding box.
        # This requires matching the Text Matrix (tm) to the Current Transformation Matrix (cm).
        # We estimate bounding box using fontSize.
        effective_tm = _mult(tm, cm)
        x0, y0 = _transform_point((0, 0), effective_tm)
        x1, y1 = _transform_point((len(text) * fontSize * 0.5, fontSize), effective_tm) # Rough layout
        
        # Enforce valid bounding box geometry
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0

        box = BoundingBox(x0, y0, x1, y1)
        for chunk in chunks:
            report.text_elements.append(TextElement(box, chunk))

    def visitor_op(operator, operands, current_ctm, text_matrix):
        """Called for every raw Content Stream operator to trap images."""
        if operator == b"Do":
            # XObject drawn
            xobj_name = operands[0]
            resources = page.get("/Resources", {})
            if "/XObject" in resources:
                xobjects = resources["/XObject"]
                if xobj_name in xobjects:
                    obj = xobjects[xobj_name].get_object()
                    # If this XObject is an image, establish a bounding box.
                    if obj.get("/Subtype") == "/Image":
                        # ctm scales from 1x1 to actual image width/height in page coords
                        x0, y0 = _transform_point((0, 0), current_ctm)
                        x1, y1 = _transform_point((1, 1), current_ctm)
                        
                        box = BoundingBox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                        report.image_elements.append(ImageElement(box))

    page.extract_text(visitor_text=visitor_body, visitor_operand_before=visitor_op)
    
    # Run the image union algorithm to clean up fragmented image bands (very common in PDFs)
    report.image_elements = _merge_image_elements(report.image_elements)

    return report


def _linearize_pdf_report(report: PageReport, max_chars: int = 4000) -> str:
    """Converts the extracted elements into the final anchor string format for LLM prompt."""
    lines = []
    
    # Append Images first
    # Format: [Image {x0}x{y0} to {x1}x{y1}]\n
    for img in report.image_elements:
        lines.append(f"[Image {int(img.box.x0)}x{int(img.box.y0)} to {int(img.box.x1)}x{int(img.box.y1)}]")
        
    # Append Text
    # For large text, prioritize edges, then sample. Since we sort by Y then X,
    # the reading order naturally forms the top/bottom edges over large documents.
    report.text_elements.sort(key=lambda te: (-te.box.y0, te.box.x0))
    
    for te in report.text_elements:
        # Avoid zero/float formatting noise
        x = int(te.box.x0)
        y = int(te.box.y0)
        line = f"[{x}x{y}]{te.text}"
        lines.append(line)
        
    full_text = "\n".join(lines)
    
    # If we exceed max length, we do edge-prioritized capping
    if len(full_text) > max_chars:
        # As roughly proposed: prioritize elements matching min/max X and Y coordinates (edges).
        # We'll just do a simpler top/bottom truncation for safety to not scramble the reading order.
        midpoint = max_chars // 2
        # Keep the start and end of the document, where headers/footers live
        head = full_text[:midpoint - 10]
        tail = full_text[-(midpoint - 10):]
        return f"{head}\n...[content truncated]...\n{tail}"
        
    return full_text


def get_anchor_text(local_pdf_path: str, page: int, pdf_engine: str = "pdfreport") -> str:
    """
    Main entry point for generating the structured anchor text for olmOCR.
    
    Args:
        local_pdf_path: Absolute path to the local PDF.
        page: 1-indexed page number to extract.
        pdf_engine: Expected to be "pdfreport". (Provided for compatibility).
        
    Returns:
        A spatial anchor string formatted with coordinate bounds.
    """
    if pdf_engine != "pdfreport":
        raise ValueError(f"Unsupported pdf_engine '{pdf_engine}', only 'pdfreport' is supported.")
        
    report = _pdf_report(local_pdf_path, page)
    anchor_text = _linearize_pdf_report(report)
    return anchor_text
