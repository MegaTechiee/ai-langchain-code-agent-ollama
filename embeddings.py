from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from loaders import load_code_files


def build_vectorstore(root_dir="src", persist_directory="vectorstore"):
    """
    Loads code files, creates embeddings using Ollama, and stores in Chroma DB.
    Returns a retriever for RetrievalQA.
    """
    # Load all supported files
    documents = load_code_files(root_dir)
    print(f"Loaded {len(documents)} documents from {root_dir}")

    # Create embeddings using local Ollama model
    embeddings = OllamaEmbeddings(model="llama3")

    # Store in Chroma vector DB
    db = Chroma.from_documents(
        documents, embeddings, persist_directory=persist_directory)

    # Return retriever for semantic search
    return db.as_retriever()
