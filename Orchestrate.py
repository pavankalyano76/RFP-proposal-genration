# --- Core Libraries ---
import os
import re
import chromadb
import numpy as np
from fpdf import FPDF
import json
import time

# Make sure to install these: pip install langchain langchain-community langchain-core langchain-huggingface langchain-ollama chromadb scikit-learn hdbscan numpy
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_similarity

# --- LangChain Imports ---
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML, CSS

# --- Local Imports ---
# Assumes you have a file named RFP_Parser.py with these functions
from RFP_Parser import PDFHeaderTextCleaner, extract_sections_with_hierarchy

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# 0. RFP PARSING (Input Stage)
# ==============================================================================
def parse_rfp_document(rfp_path: str) -> list[dict]:
    """
    Loads an RFP, cleans it, and extracts its hierarchical sections.
    """
    print(f"\n📄 Parsing RFP document: {rfp_path}...")
    try:
        pdf_parser = PDFHeaderTextCleaner()
        documents = pdf_parser.load_data(file=rfp_path)
        if not documents:
            print("Could not extract text from the RFP.")
            return []
        cleaned_text = documents[0].text
        sections = extract_sections_with_hierarchy(cleaned_text)
        print(f"✅ RFP parsed successfully. Found {len(sections)} sections.")
        return sections
    except Exception as e:
        print(f"An error occurred during RFP parsing: {e}")
        return []


from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import re

def extract_requirements(llm: OllamaLLM, rfp_sections: list[dict], status_file_path: str, start_progress: int) -> list[str]:
    """
    Uses an LLM to deconstruct RFP sections into a flat list of atomic requirements,
    while providing granular progress updates.
    """
    extraction_prompt = ChatPromptTemplate.from_template(
        """
        You are an expert procurement analyst. Your task is to deconstruct the following RFP section into a clear, numbered list of individual requirements. Each item in the list should represent a single, distinct question, constraint, or deliverable.

        Ignore the original section titles and focus only on the specific requirements within the text. If a section contains no clear requirements, output "None".

        RFP Section Content:
        ---
        {section_content}
        ---

        Extract the requirements as a numbered list:
        """
    )

    requirement_extractor = extraction_prompt | llm | StrOutputParser()
    
    all_requirements = []
    total_sections = len(rfp_sections)
    
    # Ensure total_sections is not zero to avoid division errors
    if total_sections == 0:
        logging.info("✅ No sections to process.")
        return []

    for i, section in enumerate(rfp_sections):
        # --- NEW: Update status inside the loop ---
        # This assumes the requirement extraction phase accounts for 20% of the total progress bar.
        progress = start_progress + int((i / total_sections) * 20)
        _update_status(status_file_path, progress, f"Extracting requirements... (Section {i+1} of {total_sections})")
        
        content = section.get('content', '')
        if len(content) > 50: # Process reasonably sized sections
            extracted_text = requirement_extractor.invoke({"section_content": content})
            # Use regex to find all numbered list items
            reqs = re.findall(r'^\s*\d+\.\s*(.*)', extracted_text, re.MULTILINE)
            if reqs:
                all_requirements.extend(reqs)

    try:
        with open('requirements.txt', 'w', encoding='utf-8') as f:
            f.write("--- EXTRACTED REQUIREMENTS ---\n")
            # First, join the list of requirements into one string
            requirements_as_string = "\n".join(f"{i}. {req}" for i, req in enumerate(all_requirements, 1))
            # Now, write the correctly formatted string to the file
            f.write(requirements_as_string)
    except Exception as e:
        logging.info(f"Could not write requirements.txt file: {e}")

    logging.info(f"✅ Extracted {len(all_requirements)} total requirements.")
    return all_requirements

# Add status_file_path and start_progress as arguments



def generate_proposal_outline(llm: OllamaLLM, requirements: list[str]) -> str:
    """
    Uses an LLM to generate a persuasive proposal outline based on RFP requirements.
    """
    logging.info("Phase 2: 🏛️  Architecting a new, persuasive proposal outline...")

    outline_prompt = ChatPromptTemplate.from_template(
        """
        You are a master proposal strategist. Based on the following comprehensive list of client requirements extracted from an RFP, design the optimal outline for a persuasive proposal.

        The outline should follow a standard, client-centric structure. 

        Do NOT use the original RFP section titles. Create a structure that tells a compelling story and logically groups the client's needs. Output the outline using Markdown headings (e.g., ## 1.0 Executive Summary).

        CRITICAL INSTRUCTIONS:
        1.  You MUST format the output using Markdown headings, starting with '##'. For example: '## 1.0 Executive Summary'.
        2.  DO NOT include any introductory or concluding sentences like "Here's the outline:" or "Good luck!". Your response must begin directly with the first heading.
        --Eample Output Format--
        ## 1.0 Executive Summary
        ## 2.0 Understanding VisionFund's Goals
        ## 3.0 Our Proposed Core Banking Solution
        ## 4.0 Implementation Timeline
        ## 5.0 Why DYCSI is the Right Partner
        ## 6.0 Detailed Pricing

        List of RFP Requirements:
        ---
        {requirement_list}
        ---

        Generate the proposal outline now:
        """
    )

    outline_generator = outline_prompt | llm | StrOutputParser()
    
    # Join the list of requirements into a single string
    requirement_list_str = "\n".join(f"- {req}" for req in requirements)
    
    proposal_outline = outline_generator.invoke({"requirement_list": requirement_list_str})

    try:
        with open('proposal_outline.txt', 'w', encoding='utf-8') as f:
            f.write("--- GENERATED PROPOSAL OUTLINE ---\n\n")
            f.write(proposal_outline)
        logging.info("✅ Proposal outline saved to proposal_outline.txt")
    except Exception as e:
        logging.info(f"❌ Could not save proposal outline to file: {e}")
    # --- END OF NEW CODE ---

   
    return proposal_outline


import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_similarity

def map_requirements_to_outline(
    requirements: list[str], 
    outline: str, 
    embed_model: HuggingFaceEmbeddings
) -> dict[str, list[str]]:
    """
    Embeds, clusters, and maps requirements to the new proposal outline.
    """
    logging.info("Phase 3: 🗺️  Mapping requirements to the new outline via clustering...")
    
    # 1. Parse the new outline headings from the markdown string
    outline_headings = re.findall(r'^##\s*(.*)', outline, re.MULTILINE)
    
    if not outline_headings:
        print("Error: Could not parse headings from the generated outline.")
        return {}

    # 2. Embed all requirements
    requirement_embeddings = np.array(embed_model.embed_documents(requirements))
    
    # 3. Cluster the requirements using HDBSCAN
    # HDBSCAN is great because it doesn't require you to pick the number of clusters
    clusterer = HDBSCAN(min_cluster_size=2, metric='euclidean')
    cluster_labels = clusterer.fit_predict(requirement_embeddings)
    
    # Group requirements by their cluster label
    clustered_requirements = {}
    for i, label in enumerate(cluster_labels):
        if label != -1: # -1 are outliers
            if label not in clustered_requirements:
                clustered_requirements[label] = {'reqs': [], 'embeddings': []}
            clustered_requirements[label]['reqs'].append(requirements[i])
            clustered_requirements[label]['embeddings'].append(requirement_embeddings[i])

    # 4. Map clusters to the most relevant outline heading
    outline_embeddings = np.array(embed_model.embed_documents(outline_headings))
    
    # Calculate centroids for each cluster
    cluster_centroids = {
        label: np.mean(data['embeddings'], axis=0)
        for label, data in clustered_requirements.items()
    }
    
    # Create the final mapping
    final_mapping = {heading: [] for heading in outline_headings}
    
    if not cluster_centroids:
        logging.info("Warning: Could not form any requirement clusters. Mapping will be empty.")
        return final_mapping
        
    cluster_ids = list(cluster_centroids.keys())
    centroid_vectors = np.array(list(cluster_centroids.values()))

    # Find the best cluster for each outline heading
    similarity_matrix = cosine_similarity(outline_embeddings, centroid_vectors)
    
    for i, heading in enumerate(outline_headings):
        if similarity_matrix.shape[1] > 0:
            best_cluster_idx = np.argmax(similarity_matrix[i])
            best_cluster_id = cluster_ids[best_cluster_idx]
            final_mapping[heading].extend(clustered_requirements[best_cluster_id]['reqs'])
    
    logging.info("✅ Requirements successfully mapped to new sections.")
    return final_mapping


'''
def write_proposal_content(
    llm: OllamaLLM,
    vector_store: Chroma,
    mapped_content: dict[str, list[str]]
) -> dict[str, str]:
    """
    Writes the proposal content section by section based on the new outline and mapped requirements.
    """
    logging.info("Phase 4: ✍️  Writing proposal content using enhanced RAG...")
    
    final_proposal = {}
    
    # This is the updated, more comprehensive prompt for the writer
    writer_prompt = ChatPromptTemplate.from_template(
    """
    You are an expert proposal writer for the organization DYCSI. Your response should be professional, confident, and reflect the voice and expertise of DYCSI.

    Your task is to write a cohesive and persuasive proposal section titled "{section_title}".

    This section must fully address these key client requirements:
    ---
    {aggregated_requirements}
    ---

    Synthesize information from the following examples from our DYCSI knowledge base to write your response. Create a comprehensive and compelling response that directly addresses the client's needs.

    Knowledge Base Context:
    ---
    {context}
    ---

    Draft the complete proposal section for "{section_title}" now, writing as a representative of DYCSI:
    """
)
   
    
    writer_chain = writer_prompt | llm | StrOutputParser()

    for heading, requirements in mapped_content.items():
        if not requirements:
            print(f"⏭️  Skipping section '{heading}' as it has no mapped requirements.")
            continue
            
        #print(f"\n✍️  Generating response for section: '{heading}'...")
        logging.info(f"\n✍️  Generating response for section: '{heading}'...")
        
        # Aggregate requirements for this section into a single query
        aggregated_query = f"Address the following points for the section '{heading}':\n" + "\n".join(f"- {r}" for r in requirements)

        rfp_retriever = vector_store.as_retriever(
        search_kwargs={"k": 1, "filter": {"doc_type": "RFP"}}
         )

        # Your two-hop retrieval logic can be adapted here.
        # Hop 1: Find similar past RFP questions based on the aggregated query
        retrieved_rfp_nodes = rfp_retriever.invoke(aggregated_query)
        if not retrieved_rfp_nodes:
            logging.info("   -> No similar past RFP questions found. Skipping.")
            continue
        
        matched_project = retrieved_rfp_nodes[0].metadata['project_name']
        logging.info(f"   -> Found context match in Project: '{matched_project}'")

        # Hop 2: Retrieve the corresponding proposal content, maybe get more context (k=3)
        specific_proposal_retriever = vector_store.as_retriever(
            search_kwargs={
                "k": 3,
                "filter": {
                    "$and": [
                        {"doc_type": "Proposal"},
                        {"project_name": matched_project}
                    ]
                }
            }
        )
        retrieved_proposal_nodes = specific_proposal_retriever.invoke(aggregated_query)
        
        if not retrieved_proposal_nodes:
            logging.info("   -> Could not find corresponding proposal content. Skipping.")
            continue
            
        # Format the context from multiple retrieved documents
        final_context = "\n\n---\n\n".join([doc.page_content for doc in retrieved_proposal_nodes])

        # Generate the section content
        generated_section = writer_chain.invoke({
            "section_title": heading,
            "aggregated_requirements": "\n".join(f"- {r}" for r in requirements),
            "context": final_context
        })
        
        final_proposal[heading] = generated_section
        logging.info(f"✓ Response for '{heading}' generated.")
        
    return final_proposal

'''

def write_proposal_content(
    llm: OllamaLLM,
    rfp_collection: chromadb.Collection,
    proposal_collection: chromadb.Collection,
    embed_model: HuggingFaceEmbeddings,
    mapped_content: dict[str, list[str]]
) -> dict[str, str]:
    """
    Writes proposal content using a precise, single-hop RAG process by leveraging
    pre-linked metadata between RFP questions and proposal answers.
    """
    logging.info("Phase 4: ✍️  Writing proposal content using enhanced RAG...")
    
    final_proposal = {}
    
    # Set up LlamaIndex vector store and retriever for RFPs on the fly
    rfp_vector_store = ChromaVectorStore(chroma_collection=rfp_collection)
    rfp_index = VectorStoreIndex.from_vector_store(rfp_vector_store, embed_model=embed_model)
    rfp_retriever = rfp_index.as_retriever(similarity_top_k=1)
    
    writer_prompt = ChatPromptTemplate.from_template(
    """
    You are an expert proposal writer for the organization DYCSI. Your response should be professional, confident, and reflect the voice and expertise of DYCSI.
    Your task is to write a cohesive and persuasive proposal section titled "{section_title}".
    This section must fully address these key client requirements:
    ---
    {aggregated_requirements}
    ---
    Synthesize information from the following examples from our DYCSI knowledge base to write your response. Create a comprehensive and compelling response that directly addresses the client's needs.
    Knowledge Base Context:
    ---
    {context}
    ---
    Draft the complete proposal section for "{section_title}" now, writing as a representative of DYCSI:
    """
    )
    writer_chain = writer_prompt | llm | StrOutputParser()

    for heading, requirements in mapped_content.items():
        if not requirements:
            logging.info(f"⏭️  Skipping section '{heading}' as it has no mapped requirements.")
            continue
            
        logging.info(f"\n✍️  Generating response for section: '{heading}'...")
        aggregated_query = f"Address the following points for the section '{heading}':\n" + "\n".join(f"- {r}" for r in requirements)

        # --- NEW RETRIEVAL LOGIC ---
        # 1. Find the most similar past RFP question
        retrieved_rfp_nodes = rfp_retriever.retrieve(aggregated_query)
        
        if not retrieved_rfp_nodes:
            logging.warning("   -> No similar past RFP questions found. Skipping.")
            continue

        best_past_rfp_chunk = retrieved_rfp_nodes[0].node
        logging.info(f"   -> Found similar past question in project: '{best_past_rfp_chunk.metadata.get('project_name')}'")

        # 2. Extract the pre-linked proposal answer ID from the metadata
        linked_answer_id = best_past_rfp_chunk.metadata.get("matched_proposal_answer_id")
        
        if not linked_answer_id:
            logging.warning("   -> Past question found, but it has no linked answer. Skipping.")
            continue
            
        # 3. Perform a direct, precise lookup in the proposal collection using the ID
        retrieved_answer = proposal_collection.get(ids=[linked_answer_id])
        
        if not retrieved_answer or not retrieved_answer.get('documents'):
            logging.warning(f"   -> Could not retrieve answer with ID: {linked_answer_id}. Skipping.")
            continue
            
        final_context = retrieved_answer['documents'][0]
        # --- END OF NEW LOGIC ---

        # Generate the section content with the high-quality context
        generated_section = writer_chain.invoke({
            "section_title": heading,
            "aggregated_requirements": "\n".join(f"- {r}" for r in requirements),
            "context": final_context
        })
        
        final_proposal[heading] = generated_section
        logging.info(f"✓ Response for '{heading}' generated.")
        
    return final_proposal


def clean_and_format_outline(raw_outline: str) -> str:
    """
    Cleans raw LLM output and enforces the correct Markdown heading format.
    """
    cleaned_lines = []
    # Find all potential headings (Markdown '##' or bolded '**')
    # This regex captures both formats
    heading_pattern = r"^(?:##\s*|\*\*\s*)(.*?)(?:\*\*|$)"

    for line in raw_outline.strip().split('\n'):
        line = line.strip()
        # Find potential headings in the line
        match = re.search(heading_pattern, line)
        if match:
            # Re-format the captured heading text into the desired '##' format
            heading_text = match.group(1).strip()
            cleaned_lines.append(f"## {heading_text}")

    return "\n".join(cleaned_lines)



'''
def save_proposal_to_pdf(proposal_data: dict, filename: str):
    """
    Saves a proposal dictionary to a PDF file.

    Args:
        proposal_data: A dictionary with section titles as keys and content as values.
        filename: The name of the output PDF file (e.g., 'proposal.pdf').
    """
    print(f"\n📄 Exporting proposal to {filename}...")
    pdf = FPDF()
    pdf.add_page()
    
    # Set a title for the document
    pdf.set_font("Arial", "B", 24)
    pdf.cell(0, 20, "Proposal Document", ln=True, align="C")
    
    # Iterate through the proposal sections
    for title, content in proposal_data.items():
        # Add section title
        pdf.set_font("Arial", "B", 16)
        pdf.multi_cell(0, 10, title, ln=True)
        
        # Add section content
        pdf.set_font("Arial", size=12)
        # We must encode the text to latin-1 for FPDF's default fonts
        # Any unsupported characters will be replaced with a '?'
        cleaned_content = content.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 8, cleaned_content)
        
        # Add a little space between sections
        pdf.ln(10)
        
    pdf.output(filename)
    print(f"✅ Proposal successfully saved to '{filename}'")

'''

# --- Replace your old save_proposal_to_pdf function with this one ---
def save_proposal_to_pdf(proposal_data: dict, filename: str):
    """
    Saves a proposal dictionary to a beautifully formatted PDF using a Jinja2
    HTML template and WeasyPrint.
    """
    logging.info(f"\n📄 Formatting and exporting proposal to {filename}...")
    try:
        # Set up the Jinja2 environment to load templates from the current directory
        env = Environment(loader=FileSystemLoader('.'))
        template = env.get_template("template.html")

        # --- THIS BLOCK IS CORRECTED ---
        # Prepare the content for the template
        # Manually replace newlines with <br> tags in the Python code
        formatted_content = {
            title.replace("##", "").strip(): content.replace('\n', '<br>')
            for title, content in proposal_data.items()
        }
        # --- END OF CORRECTION ---
        
        # Render the HTML with the proposal data
        html_out = template.render(proposal=formatted_content)
        
        # Use WeasyPrint to render the HTML and CSS into a PDF
        HTML(string=html_out, base_url='.').write_pdf(filename, stylesheets=[CSS("style.css")])
        
        logging.info(f"✅ Professional proposal successfully saved to '{filename}'")

    except Exception as e:
        logging.info(f"❌ An error occurred during PDF generation: {e}")


def _update_status(status_file_path, progress, message):
    """A helper function to write the current status to a file."""
    with open(status_file_path, 'w') as f:
        json.dump({"progress": progress, "message": message}, f)

'''
def generate_full_proposal(rfp_path: str, output_path: str, status_file_path: str):
    """
    The main pipeline, now with progress reporting.
    This function combines all the steps from your notebook.
    """
    try:
        _update_status(status_file_path, 5, "Initializing models...")
        # --- Code from your notebook's initial setup cell ---
        embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        llm = OllamaLLM(model="llama3:8b", timeout=300)
        persistent_client = chromadb.PersistentClient(path="./chroma_db")
        vector_store = Chroma(client=persistent_client, collection_name="knowledge_base", embedding_function=embed_model)
        
        _update_status(status_file_path, 20, "Parsing RFP document...")
        rfp_sections = parse_rfp_document(rfp_path)

        _update_status(status_file_path, 40, "Extracting atomic requirements...")
        all_reqs = extract_requirements(llm, rfp_sections,status_file_path, 40)

        _update_status(status_file_path, 60, "Architecting proposal outline...")
        raw_outline = generate_proposal_outline(llm, all_reqs)
        new_outline = clean_and_format_outline(raw_outline)

        _update_status(status_file_path, 70, "Mapping requirements to outline...")
        mapped_content = map_requirements_to_outline(all_reqs, new_outline, embed_model)
        
        _update_status(status_file_path, 80, "Writing proposal content with RAG...")
        generated_proposal = write_proposal_content(llm, vector_store, mapped_content)

        _update_status(status_file_path, 95, "Saving final PDF document...")
        save_proposal_to_pdf(generated_proposal, output_path)

        _update_status(status_file_path, 100, "complete")

    except Exception as e:
        _update_status(status_file_path, -1, f"{str(e)}")


#DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix)/lib uvicorn main:app --reload --no-access-log
#http://localhost:3000
'''

def generate_full_proposal(rfp_path: str, output_path: str, status_file_path: str):
    """
    The main pipeline, updated to use the new two-collection RAG architecture.
    """
    try:
        _update_status(status_file_path, 5, "Initializing models and DB connections...")
        # --- Initial setup ---
        embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        llm = OllamaLLM(model="llama3:8b", timeout=300)
        
        # --- NEW: Connect to your persistent ChromaDB client and get both collections ---
        db_client = chromadb.PersistentClient(path="./chroma_db_linked_v2") # Use the correct path
        
        rfp_collection = db_client.get_collection("rfp_documents")
        proposal_collection = db_client.get_collection("proposal_documents")
        logging.info("✅ Successfully connected to RFP and Proposal vector collections.")
        
        _update_status(status_file_path, 20, "Parsing RFP document...")
        rfp_sections = parse_rfp_document(rfp_path)

        _update_status(status_file_path, 40, "Extracting atomic requirements...")
        all_reqs = extract_requirements(llm, rfp_sections, status_file_path, 40)

        _update_status(status_file_path, 60, "Architecting proposal outline...")
        raw_outline = generate_proposal_outline(llm, all_reqs)
        new_outline = clean_and_format_outline(raw_outline)

        _update_status(status_file_path, 70, "Mapping requirements to outline...")
        mapped_content = map_requirements_to_outline(all_reqs, new_outline, embed_model)
        
        _update_status(status_file_path, 80, "Writing proposal content with enhanced RAG...")
        # --- NEW: Call the updated function with the correct arguments ---
        generated_proposal = write_proposal_content(
            llm, 
            rfp_collection, 
            proposal_collection, 
            embed_model, 
            mapped_content
        )

        _update_status(status_file_path, 95, "Saving final PDF document...")
        save_proposal_to_pdf(generated_proposal, output_path)

        _update_status(status_file_path, 100, "Complete")

    except Exception as e:
        logging.error(f"An error occurred in the pipeline: {e}", exc_info=True)
        _update_status(status_file_path, -1, f"Error: {str(e)}")

