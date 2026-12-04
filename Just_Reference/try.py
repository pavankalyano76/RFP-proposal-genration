

#working one
'''
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    dates, and base64-like data while preserving emails.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            # Step 1: Collect possible headers and footers
            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

            # Patterns
            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            date_pattern = re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b")
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

            # Step 2: Clean each page
            clean_pages = []
            for page in doc:
                lines = page.get_text("text").split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Remove headers/footers/page numbers
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if date_pattern.search(line.strip()):
                        continue
                    if base64_pattern.search(line.strip()):
                        continue

                    # Remove bullets but keep emails
                    if not email_pattern.search(line):
                        line = bullet_pattern.sub("", line)

                    clean_lines.append(line.strip())

                clean_pages.append("\n".join([l for l in clean_lines if l.strip()]))

            doc.close()

            # Step 3: Remove TOC pages
            toc_keywords = ["table of contents", "contents", "index"]
            toc_line_pattern = re.compile(r"\.{4,}\s*\d+\s*$")
            toc_page_indices = []
            for i, page_text in enumerate(clean_pages):
                lines = page_text.strip().split("\n")
                if not lines or len(lines) < 3:
                    continue
                is_keyword_present = any(
                    keyword in line.lower() for keyword in toc_keywords for line in lines[:3]
                )
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if is_keyword_present or toc_like_lines_count > 5:
                    toc_page_indices.append(i)

            final_pages = [p for i, p in enumerate(clean_pages) if i not in toc_page_indices]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing {file}: {e}")
            return []


# ---------------------------
# Heading merge utilities
# ---------------------------

def is_heading_candidate(line: str) -> bool:
    """
    Determine if a line looks like a heading.
    Works for uppercase and mixed-case headings.
    """
    if not line:
        return False
    words = line.split()
    if len(words) > 8:  # too long for a heading
        return False
    if re.search(r"[.!?]$", line):  # ends like a sentence
        return False
    return True


def merge_wrapped_headings(text: str) -> str:
    """
    Merge consecutive heading-like lines into a single heading.
    """
    lines = text.split("\n")
    merged_lines = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if is_heading_candidate(line):
            heading_parts = [line]
            j = i + 1
            while j < len(lines) and is_heading_candidate(lines[j].strip()):
                heading_parts.append(lines[j].strip())
                j += 1
            merged_lines.append(" ".join(heading_parts))
            i = j
        else:
            merged_lines.append(line)
            i += 1

    return "\n".join(merged_lines)


# ---------------------------
# Section extraction
# ---------------------------

def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings. Falls back to semantic splitting.
    Handles wrapped headings so they don't split into separate chunks.
    """
    # Merge multi-line headings first
    text = merge_wrapped_headings(text)

    sections = []
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s*(.*)", re.MULTILINE)
    generic_pattern = re.compile(
        r"^(?P<title>([A-Z][A-Z\s]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}))\s*$",
        re.MULTILINE
    )

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    for m in generic_pattern.finditer(text):
        matches.append(("generic", m.start(), m.end(), (None, m.group("title"))))
    matches.sort(key=lambda x: x[1])

    # If no headings, fallback to semantic splitting
    if not matches:
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        splitter = SemanticSplitterNodeParser(embed_model=embed_model, breakpoint_percentile_threshold=95)
        docs = [Document(text=text)]
        for i, node in enumerate(splitter.get_nodes_from_documents(docs)):
            sections.append({
                "heading": f"Section {i+1}",
                "content": node.get_content(),
                "section_id": str(i+1),
                "level": 1,
                "parent_section": None
            })
        return sections

    # Otherwise, split based on headings
    for i, (type_, start, end, groups) in enumerate(matches):
        if type_ == "numbered":
            section_id = groups[0]
            rest_of_line = groups[1].strip()
            title = rest_of_line
            content_block = (rest_of_line + " " + text[end:matches[i + 1][1] if i + 1 < len(matches) else len(text)]).strip()
        else:
            section_id = ""
            title = groups[1].strip()
            content_block = text[end:matches[i + 1][1] if i + 1 < len(matches) else len(text)].strip()

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content_block).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": None if not section_id else ".".join(section_id.split(".")[:-1]) or None
        })
    return sections


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(sec["content"])
            }
            chunks.append(Document(text=sec["content"], metadata=metadata))
    return chunks


if __name__ == "__main__":
    pdf_parser = PDFHeaderTextCleaner()
    reader = SimpleDirectoryReader(
        input_dir="/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/VF_ENG",
        file_extractor={".pdf": pdf_parser},
        recursive=True
    )
    documents = reader.load_data()
    print(f"Loaded {len(documents)} documents")

    # Save cleaned text
    with open("cleaned_text.txt", "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(doc.text + "\n\n")

    # Create and save chunks
    chunks = create_hierarchical_chunks(documents)
    with open("output.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, 1):
            f.write(f"{'='*20} Chunk {i} {'='*20}\n")
            for k, v in chunk.metadata.items():
                f.write(f"{k}: {v}\n")
            f.write("\n" + chunk.text + "\n\n")
    print(f"✅ Created {len(chunks)} chunks, saved to output.txt")

'''
'''

import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    dates, and base64-like data while preserving emails.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            # Step 1: Collect possible headers and footers
            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

            # Patterns
            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            date_pattern = re.compile(
                r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"
            )
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            )

            # Step 2: Clean each page
            clean_pages = []
            for page in doc:
                lines = page.get_text("text").split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Remove headers/footers/page numbers
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if date_pattern.search(line.strip()):
                        continue
                    if base64_pattern.search(line.strip()):
                        continue

                    # Remove bullets but keep emails
                    if not email_pattern.search(line):
                        line = bullet_pattern.sub("", line)

                    clean_lines.append(line.strip())

                clean_pages.append("\n".join([l for l in clean_lines if l.strip()]))

            doc.close()

            # Step 3: Remove TOC pages
            toc_keywords = ["table of contents", "contents", "index"]
            toc_line_pattern = re.compile(r"\.{4,}\s*\d+\s*$")
            toc_page_indices = []
            for i, page_text in enumerate(clean_pages):
                lines = page_text.strip().split("\n")
                if not lines or len(lines) < 3:
                    continue
                first_lines_lower = [l.lower() for l in lines[:3]]
                is_keyword_present = any(
                    keyword in l for keyword in toc_keywords for l in first_lines_lower
                )
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if is_keyword_present or toc_like_lines_count > 5:
                    toc_page_indices.append(i)

            final_pages = [
                p for i, p in enumerate(clean_pages) if i not in toc_page_indices
            ]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing {file}: {e}")
            return []


# ---------------------------
# Heading merge utilities
# ---------------------------

def merge_wrapped_headings(text: str) -> str:
    """
    Merge only continuations that come *after a numbered heading*.
    Prevents unrelated short lines from merging with numbered headings,
    but still joins multi-line numbered headings.
    """
    lines = text.split("\n")
    merged_lines = []
    i = 0

    num_only_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*$")
    numbered_with_text_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+\S.*$")

    def looks_like_continuation(l: str) -> bool:
        l = l.strip()
        if not l:
            return False
        if num_only_re.match(l) or numbered_with_text_re.match(l):
            return False
        if len(l.split()) <= 12 and not re.search(r"[.!?]$", l):
            return True
        if re.fullmatch(r"[A-Z0-9\s:/&\-]{2,}", l) and len(l.split()) <= 12:
            return True
        return False

    while i < len(lines):
        cur = lines[i].strip()

        if num_only_re.match(cur) or numbered_with_text_re.match(cur):
            parts = [cur]
            j = i + 1
            while j < len(lines) and looks_like_continuation(lines[j]):
                parts.append(lines[j].strip())
                j += 1
            merged_lines.append(" ".join(parts))
            i = j
        else:
            merged_lines.append(cur)
            i += 1

    return "\n".join(merged_lines)


# ---------------------------
# Section extraction
# ---------------------------

def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings.
    Falls back to semantic splitting if no headings found.
    """
    text = merge_wrapped_headings(text)

    sections = []
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s*(.*)", re.MULTILINE)
    generic_pattern = re.compile(
        r"^(?P<title>([A-Z][A-Z\s]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}))\s*$",
        re.MULTILINE
    )

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    for m in generic_pattern.finditer(text):
        matches.append(("generic", m.start(), m.end(), (None, m.group("title"))))
    matches.sort(key=lambda x: x[1])

    if not matches:
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        splitter = SemanticSplitterNodeParser(
            embed_model=embed_model, breakpoint_percentile_threshold=95
        )
        docs = [Document(text=text)]
        for i, node in enumerate(splitter.get_nodes_from_documents(docs)):
            sections.append({
                "heading": f"Section {i+1}",
                "content": node.get_content(),
                "section_id": str(i+1),
                "level": 1,
                "parent_section": None
            })
        return sections

    for i, (type_, start, end, groups) in enumerate(matches):
        if type_ == "numbered":
            section_id = groups[0]
            rest_of_line = groups[1].strip()
            title = rest_of_line
            content_block = (
                rest_of_line + " " +
                text[end:matches[i + 1][1] if i + 1 < len(matches) else len(text)]
            ).strip()
        else:
            section_id = ""
            title = groups[1].strip()
            content_block = text[end:matches[i + 1][1] if i + 1 < len(matches) else len(text)].strip()

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content_block).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": None if not section_id else ".".join(section_id.split(".")[:-1]) or None
        })
    return sections


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(sec["content"])
            }
            chunks.append(Document(text=sec["content"], metadata=metadata))
    return chunks


if __name__ == "__main__":
    pdf_parser = PDFHeaderTextCleaner()
    reader = SimpleDirectoryReader(
        input_dir="/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's_ENG",
        file_extractor={".pdf": pdf_parser},
        recursive=True
    )
    documents = reader.load_data()
    print(f"Loaded {len(documents)} documents")

    with open("cleaned_text.txt", "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(doc.text + "\n\n")

    chunks = create_hierarchical_chunks(documents)
    with open("output123.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, 1):
            f.write(f"{'='*20} Chunk {i} {'='*20}\n")
            for k, v in chunk.metadata.items():
                f.write(f"{k}: {v}\n")
            f.write("\n" + chunk.text + "\n\n")
    print(f"✅ Created {len(chunks)} chunks, saved to output.txt")

'''
######Current Working Version########
'''
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    dates, and base64-like data while preserving emails.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            # Step 1: Collect possible headers and footers
            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

            # Patterns
            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            date_pattern = re.compile(
                r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"
            )
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            )

            # Step 2: Clean each page
            clean_pages = []
            for page in doc:
                lines = page.get_text("text").split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Remove headers/footers/page numbers
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if date_pattern.search(line.strip()):
                        continue
                    if base64_pattern.search(line.strip()):
                        continue

                    # Remove bullets but keep emails
                    if not email_pattern.search(line):
                        line = bullet_pattern.sub("", line)

                    clean_lines.append(line.strip())

                clean_pages.append("\n".join([l for l in clean_lines if l.strip()]))

            doc.close()

            # Step 3: Remove TOC pages
            toc_keywords = ["table of contents", "contents", "index"]
            toc_line_pattern = re.compile(r"\.{4,}\s*\d+\s*$")
            toc_page_indices = []
            for i, page_text in enumerate(clean_pages):
                lines = page_text.strip().split("\n")
                if not lines or len(lines) < 3:
                    continue
                first_lines_lower = [l.lower() for l in lines[:3]]
                is_keyword_present = any(
                    keyword in l for keyword in toc_keywords for l in first_lines_lower
                )
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if is_keyword_present or toc_like_lines_count > 5:
                    toc_page_indices.append(i)

            final_pages = [
                p for i, p in enumerate(clean_pages) if i not in toc_page_indices
            ]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing {file}: {e}")
            return []


# ---------------------------
# Heading merge utilities
# ---------------------------

def merge_wrapped_headings(text: str) -> str:
    """
    Merge only continuations that come *after a numbered heading*.
    Prevents unrelated short lines from merging with numbered headings,
    but still joins multi-line numbered headings.
    """
    lines = text.split("\n")
    merged_lines = []
    i = 0

    num_only_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*$")
    numbered_with_text_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+\S.*$")

    def looks_like_continuation(l: str) -> bool:
        l = l.strip()
        if not l:
            return False
        if num_only_re.match(l) or numbered_with_text_re.match(l):
            return False
        if len(l.split()) <= 12 and not re.search(r"[.!?]$", l):
            return True
        if re.fullmatch(r"[A-Z0-9\s:/&\-]{2,}", l) and len(l.split()) <= 12:
            return True
        return False

    while i < len(lines):
        cur = lines[i].strip()

        if num_only_re.match(cur) or numbered_with_text_re.match(cur):
            parts = [cur]
            j = i + 1
            while j < len(lines) and looks_like_continuation(lines[j]):
                parts.append(lines[j].strip())
                j += 1
            merged_lines.append(" ".join(parts))
            i = j
        else:
            merged_lines.append(cur)
            i += 1

    return "\n".join(merged_lines)


# ---------------------------
# Section extraction
# ---------------------------

def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings.
    Falls back to semantic splitting if no headings found.
    """
    text = merge_wrapped_headings(text)

    sections = []
    # --- FIX ---
    # The original numbered_pattern was too broad (r"^\s*(\d+(?:\.\d+)*)\.?\s*(.*)").
    # This new pattern is more restrictive to avoid matching long sentences that are
    # likely list items rather than section headings.
    # Key changes:
    #   \s+         : Requires at least one space after the number/dot.
    #   [A-Z]       : Requires the heading text to start with a capital letter.
    #   .{1,120}    : Limits the heading length to a reasonable title length (e.g., 120 chars).
    #   $           : Anchors the match to the end of the line, ensuring it's a standalone heading.
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z].{1,120})$", re.MULTILINE)
    
    generic_pattern = re.compile(
        r"^(?P<title>([A-Z][A-Z\s]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}))\s*$",
        re.MULTILINE
    )

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    for m in generic_pattern.finditer(text):
        matches.append(("generic", m.start(), m.end(), (None, m.group("title"))))
    matches.sort(key=lambda x: x[1])

    if not matches:
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        splitter = SemanticSplitterNodeParser(
            embed_model=embed_model, breakpoint_percentile_threshold=95
        )
        docs = [Document(text=text)]
        for i, node in enumerate(splitter.get_nodes_from_documents(docs)):
            sections.append({
                "heading": f"Section {i+1}",
                "content": node.get_content(),
                "section_id": str(i+1),
                "level": 1,
                "parent_section": None
            })
        return sections

    for i, (type_, start, end, groups) in enumerate(matches):
        content_start = end
        content_end = matches[i + 1][1] if i + 1 < len(matches) else len(text)
        content_block = text[content_start:content_end].strip()

        if type_ == "numbered":
            section_id = groups[0]
            title = groups[1].strip()
            # The heading itself is not part of the content
            content = content_block
        else: # generic
            section_id = ""
            title = groups[1].strip()
            # The heading itself is not part of the content
            content = content_block

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": None if not section_id else ".".join(section_id.split(".")[:-1]) or None
        })
    return sections


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            # Combine heading with content for the final chunk text
            chunk_text = f"{sec['heading']}\n\n{sec['content']}".strip()
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(chunk_text)
            }
            chunks.append(Document(text=chunk_text, metadata=metadata))
    return chunks


if __name__ == "__main__":
    # Example Usage: Replace with your actual directory
    input_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's"
    output_file = "output.txt"
    
    # Ensure the directory exists before running
    if not Path(input_directory).is_dir():
        print(f"Error: Input directory not found at '{input_directory}'")
        print("Please update the 'input_directory' variable in the script.")
    else:
        pdf_parser = PDFHeaderTextCleaner()
        reader = SimpleDirectoryReader(
            input_dir=input_directory,
            file_extractor={".pdf": pdf_parser},
            recursive=True
        )
        documents = reader.load_data()
        print(f"Loaded {len(documents)} documents")

        if documents:
            chunks = create_hierarchical_chunks(documents)
            with open(output_file, "w", encoding="utf-8") as f:
                for i, chunk in enumerate(chunks, 1):
                    f.write(f"{'='*20} Chunk {i} {'='*20}\n")
                    for k, v in chunk.metadata.items():
                        f.write(f"{k}: {v}\n")
                    f.write("\n" + chunk.text + "\n\n")
            print(f"✅ Created {len(chunks)} chunks, saved to {output_file}")

'''

#####Reading tables ####
'''
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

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
    
    # Return the table in Markdown format, surrounded by newlines
    return f"\n\n{header}\n{separator}\n{body}\n\n"


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    dates, and base64-like data while preserving emails and table structures.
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
            date_pattern = re.compile(
                r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"
            )
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
            )

            # Step 2: Process each page to extract text and tables
            clean_pages_content = []
            for page_num, page in enumerate(doc):
                # --- NEW TABLE HANDLING LOGIC ---
                # Find tables on the page using PyMuPDF's built-in functionality
                tables = page.find_tables()
                
                # Get bounding boxes of tables to identify and replace their text
                table_bboxes = [fitz.Rect(t.bbox) for t in tables]
                
                # Create Markdown representations for each found table
                table_markdowns = {
                    i: to_markdown_table(t.extract()) for i, t in enumerate(tables)
                }
                
                # Get all text blocks, sorted by vertical position
                blocks = page.get_text("blocks", sort=True)
                
                page_content_parts = []
                tables_added_to_page = set()

                for block in blocks:
                    block_bbox = fitz.Rect(block[:4])
                    block_text = block[4]
                    
                    is_part_of_table = False
                    for i, table_bbox in enumerate(table_bboxes):
                        # Check if the block is largely within a table's bounding box
                        if block_bbox.intersects(table_bbox) and block_bbox.intersect(table_bbox).get_area() / block_bbox.get_area() > 0.8:
                            if i not in tables_added_to_page:
                                page_content_parts.append(table_markdowns[i])
                                tables_added_to_page.add(i)
                            is_part_of_table = True
                            break
                    
                    if not is_part_of_table:
                        page_content_parts.append(block_text)

                reconstructed_page_text = "".join(page_content_parts)
                # --- END OF NEW TABLE LOGIC ---

                # Now, apply the original cleaning logic to the reconstructed page text
                lines = reconstructed_page_text.split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Remove headers, footers, and page numbers
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if date_pattern.search(line.strip()):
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
                if not lines or len(lines) < 3:
                    continue
                first_lines_lower = [l.lower() for l in lines[:3]]
                is_keyword_present = any(
                    keyword in l for keyword in toc_keywords for l in first_lines_lower
                )
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if is_keyword_present or toc_like_lines_count > 5:
                    toc_page_indices.append(i)

            final_pages = [
                p for i, p in enumerate(clean_pages_content) if i not in toc_page_indices
            ]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing {file}: {e}")
            return []


# ---------------------------
# Heading merge utilities
# ---------------------------

def merge_wrapped_headings(text: str) -> str:
    """
    Merge only continuations that come *after a numbered heading*.
    Prevents unrelated short lines from merging with numbered headings,
    but still joins multi-line numbered headings.
    """
    lines = text.split("\n")
    merged_lines = []
    i = 0

    num_only_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*$")
    numbered_with_text_re = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+\S.*$")

    def looks_like_continuation(l: str) -> bool:
        l = l.strip()
        if not l:
            return False
        if num_only_re.match(l) or numbered_with_text_re.match(l):
            return False
        if len(l.split()) <= 12 and not re.search(r"[.!?]$", l):
            return True
        if re.fullmatch(r"[A-Z0-9\s:/&\-]{2,}", l) and len(l.split()) <= 12:
            return True
        return False

    while i < len(lines):
        cur = lines[i].strip()

        if num_only_re.match(cur) or numbered_with_text_re.match(cur):
            parts = [cur]
            j = i + 1
            while j < len(lines) and looks_like_continuation(lines[j]):
                parts.append(lines[j].strip())
                j += 1
            merged_lines.append(" ".join(parts))
            i = j
        else:
            merged_lines.append(cur)
            i += 1

    return "\n".join(merged_lines)


# ---------------------------
# Section extraction
# ---------------------------

def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings.
    Falls back to semantic splitting if no headings found.
    """
    text = merge_wrapped_headings(text)

    sections = []
    # This pattern is more restrictive to avoid matching list items as headings.
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z].{1,120})$", re.MULTILINE)
    
    generic_pattern = re.compile(
        r"^(?P<title>([A-Z][A-Z\s]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}))\s*$",
        re.MULTILINE
    )

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    for m in generic_pattern.finditer(text):
        matches.append(("generic", m.start(), m.end(), (None, m.group("title"))))
    matches.sort(key=lambda x: x[1])

    if not matches:
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        splitter = SemanticSplitterNodeParser(
            embed_model=embed_model, breakpoint_percentile_threshold=95
        )
        docs = [Document(text=text)]
        for i, node in enumerate(splitter.get_nodes_from_documents(docs)):
            sections.append({
                "heading": f"Section {i+1}",
                "content": node.get_content(),
                "section_id": str(i+1),
                "level": 1,
                "parent_section": None
            })
        return sections

    for i, (type_, start, end, groups) in enumerate(matches):
        content_start = end
        content_end = matches[i + 1][1] if i + 1 < len(matches) else len(text)
        content_block = text[content_start:content_end].strip()

        if type_ == "numbered":
            section_id = groups[0]
            title = groups[1].strip()
            content = content_block
        else: # generic
            section_id = ""
            title = groups[1].strip()
            content = content_block

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": None if not section_id else ".".join(section_id.split(".")[:-1]) or None
        })
    return sections


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            # Combine heading with content for the final chunk text
            chunk_text = f"{sec['heading']}\n\n{sec['content']}".strip()
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(chunk_text)
            }
            chunks.append(Document(text=chunk_text, metadata=metadata))
    return chunks


if __name__ == "__main__":
    # Example Usage: Replace with your actual directory
    input_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's/Vision_Fund/RFP"
    output_file = "output.txt"
    
    # Ensure the directory exists before running
    if not Path(input_directory).is_dir():
        print(f"Error: Input directory not found at '{input_directory}'")
        print("Please update the 'input_directory' variable in the script.")
    else:
        pdf_parser = PDFHeaderTextCleaner()
        reader = SimpleDirectoryReader(
            input_dir=input_directory,
            file_extractor={".pdf": pdf_parser},
            recursive=True
        )
        documents = reader.load_data()
        print(f"Loaded {len(documents)} documents")

        if documents:
            chunks = create_hierarchical_chunks(documents)
            with open(output_file, "w", encoding="utf-8") as f:
                for i, chunk in enumerate(chunks, 1):
                    f.write(f"{'='*20} Chunk {i} {'='*20}\n")
                    for k, v in chunk.metadata.items():
                        f.write(f"{k}: {v}\n")
                    f.write("\n" + chunk.text + "\n\n")
            print(f"✅ Created {len(chunks)} chunks, saved to {output_file}")

'''
##Working for objecto seperation###
'''
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ---------------------------
# Table Conversion Utility
# ---------------------------
def to_markdown_table(table_data: List[List[str]]) -> str:
    """Converts a list of lists from a table into a Markdown formatted string."""
    if not table_data or not table_data[0]:
        return ""
    
    cleaned_data = [[str(cell).replace('\n', ' ').strip() if cell is not None else '' for cell in row] for row in table_data]
        
    header = " | ".join(cleaned_data[0])
    separator = " | ".join(["---"] * len(cleaned_data[0]))
    body = "\n".join([" | ".join(row) for row in cleaned_data[1:]])
    
    return f"\n\n{header}\n{separator}\n{body}\n\n"


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    and base64-like data while preserving emails and table structures.
    Dates are now preserved in the text.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            repeating_headers = {line for line, count in header_counts.items() if count > num_pages * 0.6 and line.strip()}
            repeating_footers = {line for line, count in footer_counts.items() if count > num_pages * 0.6 and line.strip()}

            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            base64_pattern = re.compile(r"\b[A-Za-z0-9+/]{30,}={0,2}\b")
            bullet_pattern = re.compile(r"[•·▪▫◦‣⁃⁌⁍⁎⁏⁐⁑⁒⁓⁔]+")
            email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

            clean_pages_content = []
            for page in doc:
                tables = page.find_tables()
                table_bboxes = [fitz.Rect(t.bbox) for t in tables]
                table_markdowns = {i: to_markdown_table(t.extract()) for i, t in enumerate(tables)}
                
                blocks = page.get_text("blocks", sort=True)
                page_content_parts = []
                tables_added_to_page = set()

                for block in blocks:
                    block_bbox = fitz.Rect(block[:4])
                    block_text = block[4]
                    
                    is_part_of_table = False
                    for i, table_bbox in enumerate(table_bboxes):
                        if block_bbox.intersects(table_bbox) and block_bbox.intersect(table_bbox).get_area() / block_bbox.get_area() > 0.8:
                            if i not in tables_added_to_page:
                                page_content_parts.append(table_markdowns[i])
                                tables_added_to_page.add(i)
                            is_part_of_table = True
                            break
                    
                    if not is_part_of_table:
                        page_content_parts.append(block_text)

                reconstructed_page_text = "\n".join(page_content_parts)

                lines = reconstructed_page_text.split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue
                    if base64_pattern.search(line.strip()):
                        continue

                    if not email_pattern.search(line):
                        line = bullet_pattern.sub("", line)

                    clean_lines.append(line.strip())

                clean_pages_content.append("\n".join([l for l in clean_lines if l.strip()]))

            doc.close()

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
    # --- FIX ---
    # Removed the call to merge_wrapped_headings(text) as it was incorrectly
    # merging distinct paragraphs and headings.
    
    sections = []
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z].{1,120})$", re.MULTILINE)
    generic_pattern = re.compile(
        r"^(?P<title>([A-Z][A-Z\s]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}))\s*$",
        re.MULTILINE
    )
    # --- FIX ---
    # Date patterns to prevent dates from being treated as generic headings.
    date_patterns = [
        re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"),
        re.compile(r"\b\d{1,2}\s+(?:de\s+)?[a-zA-Z]+\s+(?:de\s+)?\d{4}\b", re.IGNORECASE)
    ]

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    
    for m in generic_pattern.finditer(text):
        # --- FIX ---
        # Check if the potential generic heading is actually a date.
        # If it is, we skip it, so it remains as content.
        potential_title = m.group("title").strip()
        if any(p.search(potential_title) for p in date_patterns):
            continue
        matches.append(("generic", m.start(), m.end(), (None, potential_title)))

    matches.sort(key=lambda x: x[1])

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


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            chunk_text = f"{sec['heading']}\n\n{sec['content']}".strip()
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(chunk_text)
            }
            chunks.append(Document(text=chunk_text, metadata=metadata))
    return chunks


if __name__ == "__main__":
    input_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's/Sukarne/RFP"
    output_file = "output.txt"
    
    if not Path(input_directory).is_dir():
        print(f"Error: Input directory not found at '{input_directory}'")
        print("Please update the 'input_directory' variable in the script.")
    else:
        pdf_parser = PDFHeaderTextCleaner()
        reader = SimpleDirectoryReader(
            input_dir=input_directory,
            file_extractor={".pdf": pdf_parser},
            recursive=True
        )
        documents = reader.load_data()
        print(f"Loaded {len(documents)} documents")

        if documents:
            chunks = create_hierarchical_chunks(documents)
            with open(output_file, "w", encoding="utf-8") as f:
                for i, chunk in enumerate(chunks, 1):
                    f.write(f"{'='*20} Chunk {i} {'='*20}\n")
                    for k, v in chunk.metadata.items():
                        f.write(f"{k}: {v}\n")
                    f.write("\n" + chunk.text + "\n\n")
            print(f"✅ Created {len(chunks)} chunks, saved to {output_file}")
'''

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
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z].{1,120})$", re.MULTILINE)
    
    # Pattern for generic, non-numbered headings (e.g., "INTRODUCTION")
    # This is more restrictive to avoid matching regular paragraph lines.
    generic_pattern = re.compile(
        r"^(?P<title>(?!^\s*\d)([A-Z][A-Z0-9\s-]{3,}|[A-Z][a-z]+(\s+[A-Z][a-z]+){0,5}))\s*$",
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


# ---------------------------
# Chunk creation
# ---------------------------

def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    """Creates document chunks based on the extracted hierarchical sections."""
    chunks = []
    for doc in documents:
        sections = extract_sections_with_hierarchy(doc.text)
        for sec in sections:
            # Combine the heading with its content for the final chunk text
            chunk_text = f"{sec['heading']}\n\n{sec['content']}".strip()
            metadata = {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(chunk_text)
            }
            chunks.append(Document(text=chunk_text, metadata=metadata))
    return chunks


if __name__ == "__main__":
    # --- IMPORTANT ---
    # Replace this with the actual path to your directory containing PDF files.
    input_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's"
    db_directory = "./chroma_db" # Directory to store the vector database
    
    # Ensure the input directory exists before running
    if not Path(input_directory).is_dir():
        print(f"Error: Input directory not found at '{input_directory}'")
        print("Please update the 'input_directory' variable in the script.")
    else:
        # 1. Load and Chunk Documents (Your existing code)
        pdf_parser = PDFHeaderTextCleaner()
        reader = SimpleDirectoryReader(
            input_dir=input_directory,
            file_extractor={".pdf": pdf_parser},
            recursive=True
        )
        documents = reader.load_data()
        print(f"Loaded {len(documents)} documents")

        chunks = create_hierarchical_chunks(documents)
        print(f"Created {len(chunks)} chunks from the documents.")

        # 2. Initialize the Embedding Model
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        print("Embedding model initialized.")

        # 3. Set up the Vector Store (ChromaDB)
        # This creates a persistent database in the specified directory
        db = chromadb.PersistentClient(path=db_directory)
        chroma_collection = db.get_or_create_collection("knowledge_base")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # 4. Create the Index and Store Embeddings
        # The StorageContext tells LlamaIndex to use your ChromaDB vector store
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # This line does the heavy lifting:
        # - It generates embeddings for each chunk using the embed_model.
        # - It stores the chunks and their embeddings in the ChromaDB vector store.
        index = VectorStoreIndex.from_documents(
            chunks,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True
        )
        
        print(f"✅ Successfully created and stored the index in '{db_directory}'.")
        print("Your knowledge base is ready to be queried.")
