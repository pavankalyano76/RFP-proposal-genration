import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Add these imports to the top of your script
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# ---------------------------
# Table Conversion Utility
# ---------------------------
def to_markdown_table(table_data: List[List[str]]) -> str:
    """Converts a list of lists from a table into a Markdown formatted string."""
    if not table_data or not table_data[0]:
        return ""
    
    # Clean up cell content by removing newlines and stripping whitespace
    cleaned_data = []
    for row in table_data:
        cleaned_row = [str(cell).replace('\n', ' ').strip() if cell is not None else '' for cell in row]
        cleaned_data.append(cleaned_row)
        
    header = " | ".join(cleaned_data[0])
    separator = " | ".join(["---"] * len(cleaned_data[0]))
    body = "\n".join([" | ".join(row) for row in cleaned_data[1:]])
    
    # Return the table in Markdown format, surrounded by newlines for clear separation
    return f"\n\n{header}\n{separator}\n{body}\n\n"


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    and base64-like data while preserving emails and table structures.
    Dates are preserved in the text but handled during the sectioning phase.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            # Step 1: Collect possible headers and footers from all pages
            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            # Identify repeating headers and footers based on frequency
            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

            # Pre-compile regex patterns for cleaning
            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            )

            # Step 2: Process each page to extract text and tables
            clean_pages_content = []
            for page in doc:
                # Find tables and their bounding boxes on the page
                tables = page.find_tables()
                table_bboxes = [fitz.Rect(t.bbox) for t in tables]
                table_markdowns = {i: to_markdown_table(t.extract()) for i, t in enumerate(tables)}
                
                # Get all text blocks, sorted by vertical position
                blocks = page.get_text("blocks", sort=True)
                
                page_content_parts = []
                tables_added_to_page = set()

                for block in blocks:
                    block_bbox = fitz.Rect(block[:4])
                    block_text = block[4]
                    
                    is_part_of_table = False
                    for i, table_bbox in enumerate(table_bboxes):
                        # Check if the text block is substantially inside a table's area
                        if block_bbox.intersects(table_bbox) and block_bbox.intersect(table_bbox).get_area() / block_bbox.get_area() > 0.8:
                            if i not in tables_added_to_page:
                                page_content_parts.append(table_markdowns[i])
                                tables_added_to_page.add(i)
                            is_part_of_table = True
                            break
                    
                    if not is_part_of_table:
                        page_content_parts.append(block_text)

                # Reconstruct the page text, joining blocks with newlines to preserve structure
                reconstructed_page_text = "\n".join(page_content_parts)

                # Apply cleaning logic to the reconstructed page text
                lines = reconstructed_page_text.split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Remove headers, footers, and page numbers
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if base64_pattern.search(line.strip()):
                        continue

                    # Remove bullets but preserve lines with emails
                    if not email_pattern.search(line):
                        line = bullet_pattern.sub("", line)

                    clean_lines.append(line.strip())

                clean_pages_content.append("\n".join([l for l in clean_lines if l.strip()]))

            doc.close()

            # Step 3: Remove Table of Contents pages
            toc_keywords = ["table of contents", "contents", "index"]
            toc_line_pattern = re.compile(r"\.{4,}\s*\d+\s*$")
            toc_page_indices = []
            for i, page_text in enumerate(clean_pages_content):
                lines = page_text.strip().split("\n")
                if not lines or len(lines) < 3: continue
                first_lines_lower = [l.lower() for l in lines[:3]]
                is_keyword_present = any(keyword in l for keyword in toc_keywords for l in first_lines_lower)
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if is_keyword_present or toc_like_lines_count > 5:
                    toc_page_indices.append(i)

            final_pages = [p for i, p in enumerate(clean_pages_content) if i not in toc_page_indices]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing {file}: {e}")
            return []

# ---------------------------
# Section extraction
# ---------------------------

def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings.
    Falls back to semantic splitting if no headings found.
    """
    sections = []
    # Pattern for numbered headings (e.g., "1.1 Section Title")
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-ZÁÉÍÓÚÑ].{1,120})$", re.MULTILINE)
    
    # Pattern for generic, non-numbered headings (e.g., "INTRODUCTION")
    generic_pattern = re.compile(
        r"^(?P<title>(?!^\s*\d)([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ0-9\s-]{3,}|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,5}))\s*$",
        re.MULTILINE
    )
    # Patterns to identify and ignore dates as potential headings
    date_patterns = [
        re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"),
        re.compile(r"\b\d{1,2}\s+(?:de\s+)?[a-zA-Z]+\s+(?:de\s+)?\d{4}\b", re.IGNORECASE)
    ]

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    
    for m in generic_pattern.finditer(text):
        potential_title = m.group("title").strip()
        # Check if the potential heading is a date; if so, skip it
        if any(p.fullmatch(potential_title) for p in date_patterns):
            continue
        matches.append(("generic", m.start(), m.end(), (None, potential_title)))

    matches.sort(key=lambda x: x[1])

    # Fallback to semantic splitting if no headings are found
    if not matches:
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        splitter = SemanticSplitterNodeParser(embed_model=embed_model, breakpoint_percentile_threshold=95)
        docs = [Document(text=text)]
        for i, node in enumerate(splitter.get_nodes_from_documents(docs)):
            sections.append({
                "heading": f"Section {i+1}", "content": node.get_content(),
                "section_id": str(i+1), "level": 1, "parent_section": None
            })
        return sections

    # Create sections based on the detected headings
    for i, (type_, start, end, groups) in enumerate(matches):
        content_start = end
        content_end = matches[i + 1][1] if i + 1 < len(matches) else len(text)
        content_block = text[content_start:content_end].strip()

        if type_ == "numbered":
            section_id, title = groups[0], groups[1].strip()
        else: # generic
            section_id, title = "", groups[1].strip()

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content_block).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": ".".join(section_id.split(".")[:-1]) if section_id else None
        })
    return sections