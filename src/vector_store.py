"""
Vector store module using ChromaDB for semantic search.
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from pathlib import Path
import uuid
import os

# Disable ChromaDB telemetry to suppress warnings
os.environ['ANONYMIZED_TELEMETRY'] = 'False'


class VectorStore:
    """Manage vector database for semantic search."""
    
    def __init__(self, persist_directory: str = "data/chroma_db"):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Directory to store the database
        """
        self.persist_directory = persist_directory
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create collection
        self.collection_name = "website_knowledge"
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Created new collection: {self.collection_name}")
    
    def add_chunks(self, chunks: List[Dict]):
        """
        Add chunks with embeddings to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with 'text', 'embedding', and metadata
        """
        if not chunks:
            print("No chunks to add")
            return
        
        print(f"Adding {len(chunks)} chunks to vector store...")
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Generate unique ID
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            
            # Add embedding
            embeddings.append(chunk['embedding'])
            
            # Add document text
            documents.append(chunk['text'])
            
            # Add metadata (exclude embedding and text from metadata)
            metadata = {
                'url': chunk.get('url', ''),
                'title': chunk.get('title', ''),
                'description': chunk.get('description', ''),
                'chunk_index': chunk.get('chunk_index', i),
                'source': chunk.get('source', 'unknown')
            }
            metadatas.append(metadata)
        
        # Add to collection in batches
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_end = min(i + batch_size, len(ids))
            
            self.collection.add(
                ids=ids[i:batch_end],
                embeddings=embeddings[i:batch_end],
                documents=documents[i:batch_end],
                metadatas=metadatas[i:batch_end]
            )
            
            print(f"Added batch {i // batch_size + 1}/{(len(ids) - 1) // batch_size + 1}")
        
        print(f"Successfully added {len(chunks)} chunks to vector store")
    
    def search(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar chunks using vector similarity.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            List of search results with text, metadata, and similarity scores
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i] if 'distances' in results else None
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Error during search: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        count = self.collection.count()
        return {
            'name': self.collection_name,
            'count': count,
            'persist_directory': self.persist_directory
        }
    
    def delete_collection(self):
        """Delete the entire collection."""
        self.client.delete_collection(name=self.collection_name)
        print(f"Deleted collection: {self.collection_name}")
    
    def reset_collection(self):
        """Reset the collection by deleting and recreating it."""
        try:
            self.delete_collection()
        except:
            pass
        
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Reset collection: {self.collection_name}")


if __name__ == "__main__":
    # Test the vector store
    import json
    from src.embeddings import EmbeddingGenerator
    
    # Load chunks with embeddings
    with open('data/processed/chunks_with_embeddings.json', 'r') as f:
        chunks = json.load(f)
    
    # Initialize vector store
    vector_store = VectorStore()
    
    # Reset and add chunks
    vector_store.reset_collection()
    vector_store.add_chunks(chunks)
    
    # Test search
    embedder = EmbeddingGenerator()
    query = "What services does Tundra Technical provide?"
    query_embedding = embedder.embed_query(query).tolist()
    
    results = vector_store.search(query_embedding, n_results=3)
    
    print("\n--- Search Results ---")
    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"URL: {result['metadata']['url']}")
        print(f"Title: {result['metadata']['title']}")
        print(f"Text: {result['text'][:200]}...")
        print(f"Distance: {result['distance']}")
    
    # Print stats
    print("\n--- Collection Stats ---")
    stats = vector_store.get_collection_stats()
    print(f"Collection: {stats['name']}")
    print(f"Total chunks: {stats['count']}")