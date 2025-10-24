from langchain_community.document_loaders import TextLoader
from pathlib import Path


def load_code_files(root_dir="src", extensions=None):
    """
    Load all code files in the project as LangChain Documents
    Supports multiple programming languages.
    """
    if extensions is None:
        extensions = [".go", ".js", ".py", ".ts", ".jsx", ".tsx", ".java",
                      ".c", ".cpp", ".h", ".hpp", ".php", ".sql"]

    documents = []
    for ext in extensions:
        for file_path in Path(root_dir).rglob(f"*{ext}"):
            loader = TextLoader(str(file_path))
            docs = loader.load()
            documents.extend(docs)
    return documents
