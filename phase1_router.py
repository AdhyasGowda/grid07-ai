"""
Phase 1: Vector-Based Persona Matching (The Router)
Implements cosine similarity matching between posts and bot personas.
"""
import numpy as np
from typing import List, Dict, Tuple
from langchain_ollama import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
import chromadb
from chromadb.config import Settings
from config import Config

class PersonaRouter:
    """
    Routes posts to relevant bots based on vector similarity.
    Uses ChromaDB for vector storage and cosine similarity for matching.
    """
    
    def __init__(self):
        """
        Initialize the router with embedding model and vector store.
        
        Args:
            use_openai: Whether to use OpenAI embeddings or local HuggingFace model
        """
        # Initialize embedding model
        self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        
        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR
        )
        
        # Create or get collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="bot_personas",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Store personas
        self._initialize_personas()
    
    def _initialize_personas(self):
        """Store bot personas in the vector database."""
        for bot_key, bot_data in Config.BOT_PERSONAS.items():
            # Check if bot already exists
            existing = self.collection.get(
                ids=[bot_data["bot_id"]],
                include=["metadatas"]
            )
            
            if not existing["ids"]:
                # Generate embedding for persona
                persona_embedding = self.embeddings.embed_query(
                    bot_data["persona"]
                )
                
                # Store in ChromaDB
                self.collection.add(
                    embeddings=[persona_embedding],
                    documents=[bot_data["persona"]],
                    metadatas=[{
                        "bot_id": bot_data["bot_id"],
                        "name": bot_data["name"],
                        "persona": bot_data["persona"]
                    }],
                    ids=[bot_data["bot_id"]]
                )
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score between 0 and 1
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return float(dot_product / (norm1 * norm2))
    
    def route_post_to_bots(
        self, 
        post_content: str, 
        threshold: float = None
    ) -> List[Dict]:
        """
        Route a post to relevant bots based on similarity.
        
        Args:
            post_content: The content of the post to route
            threshold: Minimum similarity score (default from config)
            
        Returns:
            List of matching bots with similarity scores
        """
        if threshold is None:
            threshold = Config.SIMILARITY_THRESHOLD
        
        # Generate embedding for the post
        post_embedding = self.embeddings.embed_query(post_content)
        
        # Query the vector store
        results = self.collection.query(
            query_embeddings=[post_embedding],
            n_results=len(Config.BOT_PERSONAS),
            include=["embeddings", "metadatas", "distances"]
        )
        
        matched_bots = []
        
        # Process results
        for i, (distance, metadata) in enumerate(
            zip(results["distances"][0], results["metadatas"][0])
        ):
            # ChromaDB returns cosine distance (1 - similarity) when using cosine space
            similarity = 1 - distance
            
            if similarity >= threshold:
                matched_bots.append({
                    "bot_id": metadata["bot_id"],
                    "name": metadata["name"],
                    "similarity_score": similarity,
                    "persona": metadata["persona"]
                })
        
        return sorted(matched_bots, key=lambda x: x["similarity_score"], reverse=True)
    
    def get_all_bots(self) -> List[Dict]:
        """Retrieve all stored bot personas."""
        results = self.collection.get(
            include=["metadatas"]
        )
        return results["metadatas"]

# Test function for Phase 1
def test_phase_1():
    """Test the persona routing system."""
    router = PersonaRouter()
    
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin price crashes 50% after new regulations announced.",
        "New study shows social media causes depression in teenagers.",
        "Tesla stock surges after announcing breakthrough in battery technology.",
        "Federal Reserve raises interest rates for the third time this year.",
        "Climate change protests shut down major financial districts worldwide."
    ]
    
    print("=" * 60)
    print("PHASE 1: VECTOR-BASED PERSONA MATCHING")
    print("=" * 60)
    
    for post in test_posts:
        print(f"\n📝 Post: {post}")
        print("-" * 40)
        
        matched_bots = router.route_post_to_bots(post)
        
        if matched_bots:
            for bot in matched_bots:
                print(f"✅ {bot['name']} (Score: {bot['similarity_score']:.3f})")
        else:
            print("❌ No matching bots found")