from ast import Break
import re
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from typing import List, Dict, Any
from pathlib import Path
from collections import Counter
import fitz  # PyMuPDF
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document
import os


class PDFHeaderTextCleaner(BaseReader):
    """
    A PDF parser that removes common repeating headers, footers, and Table of Contents
    (TOC) sections, including page numbers, for cleaner downstream parsing.
    """

    def load_data(self, file: Path, extra_info: Dict = None) -> List[Document]:
        try:
            doc = fitz.open(file)
            num_pages = len(doc)
            header_candidates, footer_candidates = [], []

            HEADER_LINES = 3
            FOOTER_LINES = 8

            # Collect header/footer candidates
            for page in doc:
                lines = page.get_text("text").strip().split("\n")
                norm_lines = [re.sub(r"\s+", " ", l.strip()).lower() for l in lines]
                if norm_lines:
                    header_candidates.extend(norm_lines[:HEADER_LINES])
                    footer_candidates.extend(norm_lines[-FOOTER_LINES:])

            # Count line frequencies
            header_counts = Counter(header_candidates)
            footer_counts = Counter(footer_candidates)

            # Determine repeating headers/footers
            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

            # Regex for page numbers
            page_number_patterns = [
                re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
                re.compile(r"^\s*\d+\s*$")
            ]
            
            # Clean each page from headers and footers
            full_clean_pages = []
            for page in doc:
                lines = page.get_text("text").split("\n")
                clean_lines = []
                for line in lines:
                    norm_line = re.sub(r"\s+", " ", line.strip()).lower()

                    # Apply filters
                    if norm_line in repeating_headers or norm_line in repeating_footers:
                        continue
                    if any(p.search(line.strip()) for p in page_number_patterns):
                        continue

                    clean_lines.append(line)
                full_clean_pages.append("\n".join(clean_lines))

            doc.close()

            # --- TOC Removal Logic (remains the same) ---
            toc_page_indices = []
            toc_line_pattern = re.compile(r'\.{4,}\s*\d+\s*$')
            toc_keywords = ['table of contents', 'contents', 'index']

            for i, page_text in enumerate(full_clean_pages):
                lines = page_text.strip().split('\n')
                if not lines or len(lines) < 3:
                    continue
                is_keyword_present = any(
                    keyword in line.lower() for keyword in toc_keywords for line in lines[:3]
                )
                toc_like_lines_count = sum(1 for line in lines if toc_line_pattern.search(line))
                if (is_keyword_present and toc_like_lines_count > 2) or \
                   (len(lines) > 0 and (toc_like_lines_count / len(lines)) > 0.4):
                    toc_page_indices.append(i)

            final_pages = [page for i, page in enumerate(full_clean_pages) if i not in toc_page_indices]
            full_text = "\n\n".join(final_pages)

            return [Document(text=full_text.strip(), metadata=extra_info or {})]

        except Exception as e:
            print(f"Error processing file {file}: {e}")
            return []


def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Extracts sections with hierarchy, using a colon ':' as a definitive separator
    between a heading and its content on the same line.
    """
    sections = []
    # This pattern finds lines that start with a number like 1. or 1.2.3
    heading_pattern = re.compile(r'^\s*(\d+(?:\.\d+)*)\.?\s*(.*)', re.MULTILINE)
    
    # Find all potential headings and their start positions
    matches = list(heading_pattern.finditer(text))
    
    if not matches:
        return []

    # Create sections from the text between the matches
    for i, current_match in enumerate(matches):
        section_id = current_match.group(1)
        rest_of_line = current_match.group(2).strip()
        
        start_pos = current_match.end()
        end_pos = matches[i + 1].start() if (i + 1) < len(matches) else len(text)
        
        content_block = text[start_pos:end_pos].strip()
        
        title = ""
        content = ""

        # Case 1: Heading and content are on the same line, separated by a colon.
        if ':' in rest_of_line:
            parts = rest_of_line.split(':', 1)
            title = parts[0].strip()
            # The content is what's after the colon plus the rest of the block
            content = (parts[1].strip() + '\n' + content_block).strip()
        else:
            # Case 2: No colon, so the entire line is the title, and the block is content.
            title = rest_of_line
            content = content_block

        # A final check to prevent long sentences from becoming titles
        if len(title.split()) > 10 or (title and title.endswith('.')):
            content = (title + '\n' + content).strip()
            title = ""
        
        # 👇 **NEW: Replace multiple newlines and spaces with a single space** 👇
        cleaned_content = re.sub(r'\s+', ' ', content).strip()

        sections.append({
            'heading': f"{section_id} {title}".strip(),
            'content': cleaned_content,
            'section_id': section_id,
            'level': len(section_id.split('.')),
            'parent_section': '.'.join(section_id.split('.')[:-1]) or None
        })
        
    return sections


def get_sort_key(chunk):
    """
    Creates a sort key for chunks based on file name and a numerical
    representation of the section_id.
    """
    file_name = chunk.metadata.get('file_name', '')
    section_id = chunk.metadata.get('section_id', '0')
    
    try:
        # Converts "10.1" into a tuple of integers (10, 1) for correct sorting
        parts = tuple(map(int, section_id.split('.')))
    except (ValueError, AttributeError):
        parts = (0,) # Fallback for any non-numeric section_id
        
    return (file_name, parts)


def create_hierarchical_chunks(documents: List[Document]) -> List[Document]:
    """
    Create hierarchical chunks by extracting all sections, then merging them
    to handle sections that span across pages or documents.
    """
    all_sections = []
    
    # Step 1: Extract all section pieces from all documents
    for doc in documents:
        cleaned_text = doc.text
        sections = extract_sections_with_hierarchy(cleaned_text)
        
        # Add metadata to each piece right away
        for section in sections:
            file_path = doc.metadata.get('file_path', '')
            file_name = doc.metadata.get('file_name', '')
            folder_name = 'Unknown'
            if file_path:
                # Use os.sep for cross-platform compatibility
                path_parts = str(file_path).split(os.sep)
                if len(path_parts) >= 2:
                    folder_name = path_parts[-2]
            section['source_file_path'] = file_path
            section['source_file_name'] = file_name
            section['source_folder_name'] = folder_name
        
        all_sections.extend(sections)

    # Step 2: Merge the content of sections with the same ID and file name
    merged_sections = {}
    for section in all_sections:
        # A unique key is the combination of the file and the section number
        unique_key = (section.get('source_file_name', 'Unknown'), section.get('section_id', ''))
        
        if unique_key in merged_sections:
            # If we've seen this section before, append the new content
            merged_sections[unique_key]['content'] += ' ' + section['content']
        else:
            # Otherwise, add it as a new entry
            merged_sections[unique_key] = section

    # Step 3: Create the final LlamaIndex Document objects from the merged sections
    hierarchical_chunks = []
    for key, section in merged_sections.items():
        # Filter out very short or empty sections that might be artifacts
        if len(section['content']) > 20:
            metadata = {
                'file_name': section.get('source_file_name', 'Unknown'),
                'file_path': section.get('source_file_path', 'Unknown'),
                'folder_name': section.get('source_folder_name', 'Unknown'),
                'section_heading': section['heading'],
                'section_id': section['section_id'],
                'chunk_type': 'hierarchical_section',
                'level': section['level'],
                'parent_section': section['parent_section'],
                'is_parent': section['level'] == 1,
                'chunk_size': len(section['content'])
            }
            hierarchical_chunk = Document(
                text=section['content'],
                metadata=metadata
            )
            hierarchical_chunks.append(hierarchical_chunk)
    
    return hierarchical_chunks

if __name__ == '__main__':
    """Main function to create hierarchical chunks with semantic splitting"""
    pdf_parser = PDFHeaderTextCleaner()
    reader = SimpleDirectoryReader(
        input_dir="/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data/RFP's & Proposal's/Vision_Fund/RFP/",
        file_extractor={".pdf": pdf_parser}, recursive=True)
    documents = reader.load_data()
        
    print(f"Loaded {len(documents)} documents\n")
    
    output_file = "all_extracted_documents.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for i, doc in enumerate(documents, start=1):
            f.write(f"{'='*80}\n")
            f.write(f"--- Document {i} ---\n")
            f.write(f"File name: {doc.metadata.get('file_name', 'Unknown')}\n")
            f.write(f"{'='*80}\n\n")
            f.write(doc.text.strip())
            f.write("\n\n")
    print(f"\n✅ All cleaned documents saved into: {output_file}")

    # Create hierarchical chunks
    print("\nCreating hierarchical chunks...")
    hierarchical_chunks = create_hierarchical_chunks(documents)
    print(f"Created {len(hierarchical_chunks)} hierarchical chunks")

    # --- Save hierarchical chunks to a file ---
    output_chunks_file = "output.txt"
    print(f"\n💾 Saving hierarchical chunks to {output_chunks_file}...")

    with open(output_chunks_file, "w", encoding="utf-8") as f:
        sorted_chunks = sorted(hierarchical_chunks, key=get_sort_key)
        
        for i, chunk in enumerate(sorted_chunks, start=1):
            f.write(f"{'='*40} Chunk {i} {'='*40}\n\n")
            f.write("--- Metadata ---\n")
            for key, value in chunk.metadata.items():
                f.write(f"{key}: {value}\n")
            f.write("\n")
            f.write("--- Content ---\n")
            f.write(chunk.text.strip())
            f.write("\n\n\n")

    print(f"✅ All {len(hierarchical_chunks)} chunks have been saved to: {output_chunks_file}")
