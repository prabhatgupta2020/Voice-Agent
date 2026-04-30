import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class RAGEngine:
    def __init__(self, doc_list):
        # Using a free, local embedding model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.documents = doc_list
        
        # Create the FAISS Vector index
        embeddings = self.model.encode(doc_list)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings))

    def retrieve(self, query_text):
        # Semantic search for the most relevant document
        query_vec = self.model.encode([query_text])
        distances, indices = self.index.search(np.array(query_vec), k=1)
        return self.documents[indices[0][0]]