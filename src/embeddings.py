"""
Module for creating and managing text embeddings.
"""

from typing import List, Dict
from sentence_transformers import SentenceTransformer
import numpy as np
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


class TextChunker:
    """Split text into manageable chunks for embedding."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            metadata: Additional metadata to include with each chunk
            
        Returns:
            List of chunk dictionaries
        """
        if not text or len(text) == 0:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If not the last chunk, try to break at sentence or word boundary
            if end < len(text):
                # Look for sentence boundary
                for delimiter in ['. ', '.\n', '! ', '? ', '\n\n']:
                    last_delimiter = text.rfind(delimiter, start, end)
                    if last_delimiter != -1:
                        end = last_delimiter + len(delimiter)
                        break
                else:
                    # If no sentence boundary, look for word boundary
                    last_space = text.rfind(' ', start, end)
                    if last_space != -1:
                        end = last_space
            
            # Extract chunk
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk_data = {
                    'text': chunk_text,
                    'start_pos': start,
                    'end_pos': end,
                    'chunk_index': len(chunks)
                }
                
                # Add metadata if provided
                if metadata:
                    chunk_data.update(metadata)
                
                chunks.append(chunk_data)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Ensure we make progress
            if start <= chunks[-1]['start_pos'] if chunks else False:
                start = end
        
        return chunks
    
    def chunk_pages(self, pages: List[Dict[str, str]]) -> List[Dict]:
        """
        Chunk multiple pages.
        
        Args:
            pages: List of page dictionaries with 'content', 'url', 'title'
            
        Returns:
            List of all chunks with metadata
        """
        all_chunks = []
        
        for page in pages:
            content = page.get('content', '')
            
            if not content:
                continue
            
            metadata = {
                'url': page.get('url', ''),
                'title': page.get('title', ''),
                'description': page.get('description', ''),
                'source': 'website'
            }
            
            chunks = self.chunk_text(content, metadata)
            all_chunks.extend(chunks)
        
        print(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
        return all_chunks


class EmbeddingGenerator:
    """Generate embeddings for text chunks."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence transformer model
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully")
    
    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for all chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Chunks with added 'embedding' field
        """
        if not chunks:
            return []
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        # Extract texts
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings in batches
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            all_embeddings.extend(batch_embeddings)
        
        # Add embeddings to chunks
        for chunk, embedding in zip(chunks, all_embeddings):
            chunk['embedding'] = embedding.tolist()
        
        print("Embeddings generated successfully")
        return chunks
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a search query.
        
        Args:
            query: Query text
            
        Returns:
            Query embedding
        """
        return self.model.encode(query, convert_to_numpy=True)


if __name__ == "__main__":
    # Test the modules
    import json
    
    # Load scraped data
    with open('data/raw/scraped_pages.json', 'r') as f:
        pages = json.load(f)
    
    # Chunk the pages
    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk_pages(pages)
    
    # Generate embeddings
    embedder = EmbeddingGenerator()
    chunks_with_embeddings = embedder.generate_embeddings(chunks)
    
    # Save processed chunks
    with open('data/processed/chunks_with_embeddings.json', 'w') as f:
        json.dump(chunks_with_embeddings, f, indent=2)
    
    print(f"\nProcessed {len(chunks_with_embeddings)} chunks with embeddings")