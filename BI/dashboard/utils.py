import os
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from django.conf import settings
from dotenv import load_dotenv

# Load env vars (ensure they are loaded even if not in Django settings yet)
load_dotenv()

# Singleton for the model to avoid reloading
_model = None

def get_model():
    global _model
    if _model is None:
        print("📥 Loading SentenceTransformer model...")
        # Using CPU by default for stability in web server context, 
        # unless CUDA is explicitly desired and available.
        device = "cpu" 
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
        print("✅ SentenceTransformer model loaded.")
    return _model

def search_associations_semantic(query, top_k=5):
    """
    Encodes the query and searches Pinecone for the top_k similar associations.
    """
    try:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            print("⚠ PINECONE_API_KEY not found in environment.")
            return []

        # Initialize Pinecone
        pc = Pinecone(api_key=api_key)
        index_name = "associations-semantic"
        index = pc.Index(index_name)

        # Encode query
        model = get_model()
        query_embedding = model.encode(query).tolist()

        # Query Pinecone
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        matches = []
        for match in results["matches"]:
            matches.append({
                "score": match["score"],
                "metadata": match["metadata"],
                "id": match["id"]
            })
        
        return matches

    except Exception as e:
        print(f"❌ Error in semantic search: {e}")
        return []
