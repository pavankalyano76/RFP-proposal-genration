

import sys
from pathlib import Path
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.storage.storage_context import StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import chromadb
import pprint
import textwrap
from llama_index.core.query_engine import RetrieverQueryEngine

# --- Configuration ---
DB_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama3:latest"
# Set a higher timeout for the LLM response (in seconds)
LLM_REQUEST_TIMEOUT = 120.0 

def main():
    """
    Main function to load the knowledge base and start a query session.
    """
    # Check if the database directory exists
    if not Path(DB_DIRECTORY).is_dir():
        print(f"Error: Database directory not found at '{DB_DIRECTORY}'")
        print("Please run the data ingestion script first to create the knowledge base.")
        sys.exit(1)

    print("--- Loading Knowledge Base ---")
    
    # 1. Initialize the embedding model (must be the same as used for ingestion)
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    print(f"Embedding model '{EMBED_MODEL_NAME}' loaded.")

    # 2. Initialize the LLM (Llama 3 via Ollama)
    Settings.llm = Ollama(model=LLM_MODEL_NAME, request_timeout=LLM_REQUEST_TIMEOUT)
    print(f"LLM '{LLM_MODEL_NAME}' loaded via Ollama.")

    # 3. Load the existing vector store
    db = chromadb.PersistentClient(path=DB_DIRECTORY)
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 3. Get the total number of items in the collection
    count = chroma_collection.count()
    print(f"The collection '{COLLECTION_NAME}' contains {count} items.")
    
    # 4. Retrieve a sample of the stored items
    # You can retrieve everything, but for inspection, a small sample is better.
    retrieved_items = chroma_collection.get(
        limit=5,  # Get the first 5 items
        include=["metadatas", "documents"]  # Specify what data you want back
    )

    print("\n--- Displaying the first 5 stored chunks ---")

    pprint.pprint(retrieved_items)
    print("------------------------------------------")

    
    # 4. Load the index from the vector store
    index = VectorStoreIndex.from_vector_store(
        vector_store,
    )
    print("Vector index loaded from ChromaDB.")

    # 5. Create a retriever to fetch relevant chunks
    retriever = index.as_retriever(similarity_top_k=5)
    
    # 6. Create a RetrieverQueryEngine
    # This gives us more control by separating the retrieval and synthesis steps.
    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=Settings.llm,
        streaming=True
    )
    
    print("Query engine created. You can now ask questions about your documents.")
    print("Type 'exit' to quit.")

    # 7. Start interactive query loop
    while True:
        try:
            query = input("\nAsk a question: ")
            if query.lower().strip() == 'exit':
                print("Exiting...")
                break

            print("\nThinking...")
            
            # Step A: Retrieve the relevant nodes (chunks) first for inspection
            retrieved_nodes = retriever.retrieve(query)

            print("\n--- Retrieved Chunks for Context ---")
            if not retrieved_nodes:
                print("No relevant chunks found.")
            else:
                for i, node in enumerate(retrieved_nodes):
                    print(f"--- Chunk {i+1} (Score: {node.score:.4f}) ---")
                    print(f"  File: {node.metadata.get('file_name', 'N/A')}")
                    print(f"  Section: {node.metadata.get('section_heading', 'N/A')}")
                    content_snippet = textwrap.shorten(node.get_content(), width=200, placeholder="...")
                    print(f"  Content: {content_snippet}")
            print("------------------------------------")
            
            # --- FIX ---
            # Step B: Use the query engine's .query() method to get the final answer.
            # This method handles both retrieval and synthesis internally.
            # We are not passing the nodes manually anymore.
            streaming_response = query_engine.query(query)
            
            print("\n--- Answer ---")
            # Print the streamed response using the built-in helper function
            streaming_response.print_response_stream()
            print("\n--------------")


        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()




'''
“What are the key functional and technical requirements mentioned in the DLC Website RFP?”
→ This tests if the query engine can extract and summarize the requirements listed in the RFP.
“What is the project timeline or major milestones for the DLC website redesign project?”
→ This checks whether the engine can identify deadlines and schedule information.
“What deliverables are expected from the vendor as outlined in the DLC Website RFP?”
→ This verifies if the engine can retrieve and synthesize the scope of work and deliverables section.
'''
