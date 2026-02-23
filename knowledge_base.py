# knowledge_base.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import json

class KnowledgeBaseHandler:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = None
        self.retriever = None

    def process_json(self, file_content: bytes) -> bool:
        """Load JSON, chunk it, embed it, and build FAISS index."""
        try:
            data = json.loads(file_content)
            chunks = self.create_chunks(data)
            self.create_vectorstore(chunks)
            return True
        except Exception as e:
            print(f"[KnowledgeBaseHandler] Error: {e}")
            return False

    def create_chunks(self, data) -> list:
        """Convert JSON to text chunks."""
        # Flatten JSON to text
        if isinstance(data, list):
            raw_text = "\n\n".join([json.dumps(item, indent=2) for item in data])
        elif isinstance(data, dict):
            raw_text = json.dumps(data, indent=2)
        else:
            raw_text = str(data)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ",", " "]
        )
        texts = splitter.split_text(raw_text)
        return [Document(page_content=t) for t in texts]

    def create_vectorstore(self, chunks: list):
        """Build FAISS vector store from document chunks."""
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

    def get_retriever(self):
        return self.retriever

    def query(self, query_text: str) -> tuple:
        """Query the knowledge base and return (concatenated context string, was_found)."""
        if not self.retriever:
            return "", False
        try:
            docs = self.retriever.invoke(query_text)
            if not docs:
                return "", False
            return "\n\n".join([doc.page_content for doc in docs]), True
        except Exception as e:
            print(f"[KnowledgeBaseHandler] Query error: {e}")
            return "", False

    def save_vectorstore(self, path: str):
        """Save the FAISS vector store to disk."""
        if self.vectorstore:
            self.vectorstore.save_local("D:\demo_langraph_agents\vectorstore")

