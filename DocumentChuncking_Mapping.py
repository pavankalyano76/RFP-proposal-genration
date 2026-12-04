import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any
import fitz  # PyMuPDF
from llama_index.core import SimpleDirectoryReader, Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import hashlib
import shutil

# --- (Your to_markdown_table, PDFHeaderTextCleaner, and extract_sections_with_hierarchy functions remain the same) ---

def to_markdown_table(table_data: List[List[str]]) -> str:
    """Converts a list of lists from a table into a Markdown formatted string."""
    if not table_data or not table_data[0]:
        return ""
    
    cleaned_data = []
    for row in table_data:
        cleaned_row = [str(cell).replace('\n', ' ').strip() if cell is not None else '' for cell in row]
        cleaned_data.append(cleaned_row)
        
    header = " | ".join(cleaned_data[0])
    separator = " | ".join(["---"] * len(cleaned_data[0]))
    body = "\n".join([" | ".join(row) for row in cleaned_data[1:]])
    
    return f"\n\n{header}\n{separator}\n{body}\n\n"


class PDFHeaderTextCleaner:
    """
    Cleans PDF text by removing headers, footers, page numbers, TOC, bullets,
    and base64-like data while preserving emails and table structures.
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

            repeating_headers = {
                line for line, count in header_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }
            repeating_footers = {
                line for line, count in footer_counts.items()
                if count > num_pages * 0.6 and line.strip()
            }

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
            
def extract_sections_with_hierarchy(text: str) -> List[Dict[str, Any]]:
    """
    Detects numbered & non-numbered headings.
    Falls back to semantic splitting if no headings found.
    """
    sections = []
    numbered_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-ZÁÉÍÓÚÑ].{1,120})$", re.MULTILINE)
    generic_pattern = re.compile(
        r"^(?P<title>(?!^\s*\d)([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ0-9\s-]{3,}|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,5}))\s*$",
        re.MULTILINE
    )
    date_patterns = [
        re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"),
        re.compile(r"\b\d{1,2}\s+(?:de\s+)?[a-zA-Z]+\s+(?:de\s+)?\d{4}\b", re.IGNORECASE)
    ]

    matches = []
    for m in numbered_pattern.finditer(text):
        matches.append(("numbered", m.start(), m.end(), m.groups()))
    
    for m in generic_pattern.finditer(text):
        potential_title = m.group("title").strip()
        if any(p.fullmatch(potential_title) for p in date_patterns):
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
        else:
            section_id, title = "", groups[1].strip()

        sections.append({
            "heading": f"{section_id} {title}".strip(),
            "content": re.sub(r"\s+", " ", content_block).strip(),
            "section_id": section_id or title,
            "level": len(section_id.split(".")) if section_id else 1,
            "parent_section": ".".join(section_id.split(".")[:-1]) if section_id else None
        })
    return sections


def create_hierarchical_chunks(documents: List[Document], doc_type_override: str) -> List[Document]:
    """
    Creates document chunks and enriches metadata.
    Includes a unique chunk_id for linking.
    """
    chunks = []
    for doc in documents:
        file_path = Path(doc.metadata.get("file_path", ""))
        project_name = file_path.parent.name
        
        sections = extract_sections_with_hierarchy(doc.text)
        for i, sec in enumerate(sections):
            chunk_text = f"{sec['heading']}\n\n{sec['content']}".strip()
            
            # Create a stable, unique ID for each chunk
            unique_id_str = f"{file_path.name}-{i}-{sec['heading']}"
            chunk_id = hashlib.md5(unique_id_str.encode()).hexdigest()
            
            metadata = doc.metadata.copy()
            metadata.update({
                "project_name": project_name,
                "doc_type": doc_type_override,
                "section_heading": sec["heading"],
                "section_id": sec["section_id"],
                "chunk_id": chunk_id, # Add the unique ID here
                "level": sec["level"],
                "parent_section": sec["parent_section"],
                "chunk_size": len(chunk_text)
            })
            chunks.append(Document(text=chunk_text, metadata=metadata))
    return chunks

# --- NEW: Function to find the best PROPOSAL match ---
def find_best_proposal_match(proposal_index: VectorStoreIndex, rfp_chunk_text: str) -> Dict[str, Any]:
    """
    Queries the proposal index to find the best matching answer for an RFP chunk.
    """
    retriever = proposal_index.as_retriever(similarity_top_k=1)
    results = retriever.retrieve(rfp_chunk_text)
    
    if results:
        best_match = results[0].node
        return {
            "matched_proposal_answer_id": best_match.metadata.get("chunk_id"),
            #"matched_proposal_answer_text": best_match.get_content()
        }
    return {}

def main():
    # --- Configuration ---
    # CHOOSE MODE: 'ingest_proposals' or 'ingest_rfps'
    mode = "ingest_rfps" # <-- CHANGE THIS TO CONTROL THE SCRIPT'S BEHAVIOR

    '''
    # --- Configuration ---
    # (Your configuration variables remain the same)
    mode = "ingest_proposals" 
    db_directory = "./chroma_db_linked_v2"
    # ... etc.

    # --- NEW: Clean up the old database directory for a completely fresh start ---
    if Path(db_directory).exists():
        print(f"🧹 Removing old database directory: '{db_directory}'...")
        shutil.rmtree(db_directory)
        print("✅ Old database removed.")
    # --- END OF NEW CODE ---
'''

    rfp_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data2/RFP"
    proposal_directory = "/Users/pavankalyannatukula/Documents/DYCSI/ProjectArchitect/Data2/Proposal"
    
    db_directory = "./chroma_db_linked_v2"
    rfp_collection_name = "rfp_documents"
    proposal_collection_name = "proposal_documents"
    RFP_output_file = "output_chunks_enriched_rfps.txt"
    proposal_output_file = "output_proposals_chunks.txt"

    # --- Initialization ---
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db_client = chromadb.PersistentClient(path=db_directory)

    # =================================================================================
    # --- MODE 1: Ingest Proposals (RUN THIS FIRST) ---
    # =================================================================================
    if mode == "ingest_proposals":
        print("--- Running in 'ingest_proposals' mode ---")
        
        # 1. Clean old proposal collection if it exists
        if proposal_collection_name in [c.name for c in db_client.list_collections()]:
            print(f"Removing old proposal collection: '{proposal_collection_name}'")
            db_client.delete_collection(name=proposal_collection_name)

        # 2. Load and chunk proposal documents
        reader = SimpleDirectoryReader(input_dir=proposal_directory, file_extractor={".pdf": PDFHeaderTextCleaner()}, recursive=True)
        documents = reader.load_data()
        print(f"Loaded {len(documents)} proposal documents.")
        
        proposal_chunks = create_hierarchical_chunks(documents, doc_type_override="Proposal")
        print(f"Created {len(proposal_chunks)} proposal chunks.")

        # 3. Store proposal chunks in their dedicated collection
        proposal_collection = db_client.get_or_create_collection(proposal_collection_name)
        vector_store = ChromaVectorStore(chroma_collection=proposal_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        VectorStoreIndex.from_documents(
            proposal_chunks,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True
        )
        print(f"✅ Successfully stored proposal chunks in '{proposal_collection_name}'.")

        with open(proposal_output_file, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(proposal_chunks, 1):
                f.write(f"{'='*20} Proposal Chunk {i} {'='*20}\n")
                for k, v in chunk.metadata.items():
                    f.write(f"{k}: {v}\n")
                f.write("\n" + chunk.text + "\n\n")
        print(f"✅ Proposal chunks and metadata saved to '{proposal_output_file}'.")

    # =================================================================================
    # --- MODE 2: Ingest RFPs and Link to Proposals (RUN THIS SECOND) ---
    # =================================================================================
    elif mode == "ingest_rfps":
        print("--- Running in 'ingest_rfps' mode ---")
        
        # 1. Verify the proposal collection exists
        try:
            proposal_collection = db_client.get_collection(name=proposal_collection_name)
            proposal_vector_store = ChromaVectorStore(chroma_collection=proposal_collection)
            proposal_index = VectorStoreIndex.from_vector_store(proposal_vector_store, embed_model=embed_model)
            print("Successfully loaded the existing proposal index.")
        except ValueError:
            print(f"❌ Error: Proposal collection '{proposal_collection_name}' not found.")
            print("Please run the script in 'ingest_proposals' mode first.")
            return

        # 2. Clean old RFP collection if it exists
        if rfp_collection_name in [c.name for c in db_client.list_collections()]:
            print(f"Removing old RFP collection: '{rfp_collection_name}'")
            db_client.delete_collection(name=rfp_collection_name)

        # 3. Load and chunk RFP documents
        reader = SimpleDirectoryReader(input_dir=rfp_directory, file_extractor={".pdf": PDFHeaderTextCleaner()}, recursive=True)
        documents = reader.load_data()
        print(f"Loaded {len(documents)} RFP documents.")
        
        rfp_chunks = create_hierarchical_chunks(documents, doc_type_override="RFP")
        print(f"Created {len(rfp_chunks)} RFP chunks.")
        
        # 4. Enrich RFP chunks with proposal matches
        enriched_rfp_chunks = []
        print("🔗 Linking RFPs to proposal answers...")
        for chunk in rfp_chunks:
            match_metadata = find_best_proposal_match(proposal_index, chunk.text)
            if match_metadata:
                chunk.metadata.update(match_metadata)
            enriched_rfp_chunks.append(chunk)

        # 5. Store enriched RFP chunks
        rfp_collection = db_client.get_or_create_collection(rfp_collection_name)
        vector_store = ChromaVectorStore(chroma_collection=rfp_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        VectorStoreIndex.from_documents(
            enriched_rfp_chunks,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True
        )
        print(f"✅ Successfully stored enriched RFP chunks in '{rfp_collection_name}'.")

        # 6. Save enriched chunks to a file for inspection
        with open(RFP_output_file, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(enriched_rfp_chunks, 1):
                f.write(f"{'='*20} Enriched RFP Chunk {i} {'='*20}\n")
                for k, v in chunk.metadata.items():
                    f.write(f"{k}: {v}\n")
                f.write("\n" + chunk.text + "\n\n")
        print(f"Enriched RFP chunks and metadata saved to '{RFP_output_file}'.")

    else:
        print(f"Error: Invalid mode '{mode}'. Choose 'ingest_proposals' or 'ingest_rfps'.")

if __name__ == "__main__":
    main()