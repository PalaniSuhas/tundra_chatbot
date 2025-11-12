"""
Main chatbot module that orchestrates all components.
Updated with improved response logic and better context handling.
"""

from typing import Dict, List, Optional
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.gemini_client import GeminiClient
import os


class WebsiteAIChatbot:
    """
    AI Chatbot that answers questions about a website using:
    1. Vector database for knowledge base
    2. Gemini API for complex reasoning
    """
    
    def __init__(
        self,
        vector_store_path: str = "data/chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
        gemini_api_key: Optional[str] = None
    ):
        """
        Initialize the chatbot.
        
        Args:
            vector_store_path: Path to vector database
            embedding_model: Embedding model name
            gemini_api_key: Gemini API key
        """
        print("🤖 Initializing Website AI Chatbot...")
        
        # Initialize components
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        self.vector_store = VectorStore(persist_directory=vector_store_path)
        self.gemini_client = GeminiClient(api_key=gemini_api_key)
        
        # Configuration
        self.top_k_results = 8  # Increased for better context
        self.min_results_for_answer = 1
        
        print("✓ Chatbot initialized successfully!\n")
    
    def search_knowledge_base(self, query: str, n_results: int = None) -> List[Dict]:
        """
        Search the vector database for relevant information.
        
        Args:
            query: User's question
            n_results: Number of results to retrieve
            
        Returns:
            List of relevant chunks with similarity scores
        """
        n_results = n_results or self.top_k_results
        
        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding.tolist(),
            n_results=n_results
        )
        
        return results
    
    def format_context(self, search_results: List[Dict]) -> List[str]:
        """
        Format search results into context strings.
        
        Args:
            search_results: Results from vector search
            
        Returns:
            List of formatted context strings
        """
        context = []
        
        for i, result in enumerate(search_results, 1):
            metadata = result.get('metadata', {})
            title = metadata.get('title', 'Unknown')
            url = metadata.get('url', 'Unknown')
            text = result.get('text', '')
            distance = result.get('distance', 1.0)
            
            # Include relevance score in context
            similarity = 1 - distance if distance is not None else 0
            
            formatted = f"""--- Source {i} (Relevance: {similarity:.2%}) ---
Title: {title}
URL: {url}

Content:
{text}
"""
            context.append(formatted)
        
        return context
    
    def classify_query(self, query: str) -> Dict[str, any]:
        """
        Classify the query type to determine best response strategy.
        
        Args:
            query: User's question
            
        Returns:
            Dictionary with query classification
        """
        query_lower = query.lower()
        
        # Comparison queries
        comparison_keywords = ['compare', 'difference', 'versus', 'vs', 'vs.', 'better than', 
                              'differ', 'contrast', 'which is better']
        is_comparison = any(keyword in query_lower for keyword in comparison_keywords)
        
        # List queries
        list_keywords = ['list', 'what are', 'tell me about all', 'show me', 'enumerate']
        is_list = any(keyword in query_lower for keyword in list_keywords)
        
        # Factual queries
        factual_keywords = ['what is', 'who is', 'when', 'where', 'how many', 'does']
        is_factual = any(keyword in query_lower for keyword in factual_keywords)
        
        # Explanation queries
        explanation_keywords = ['why', 'how does', 'explain', 'describe', 'tell me about']
        is_explanation = any(keyword in query_lower for keyword in explanation_keywords)
        
        return {
            'is_comparison': is_comparison,
            'is_list': is_list,
            'is_factual': is_factual,
            'is_explanation': is_explanation,
            'needs_reasoning': is_comparison or is_explanation
        }
    
    def answer_query(self, query: str, query_type: Dict = None) -> Dict:
        """
        Answer query using appropriate strategy.
        
        Args:
            query: User's question
            query_type: Query classification (optional)
            
        Returns:
            Response dictionary
        """
        # Classify query if not provided
        if query_type is None:
            query_type = self.classify_query(query)
        
        # Get relevant context (more results for complex queries)
        n_results = 12 if query_type['is_comparison'] else self.top_k_results
        search_results = self.search_knowledge_base(query, n_results=n_results)
        
        # Check if we have any results
        if not search_results or len(search_results) < self.min_results_for_answer:
            return {
                'answer': "I apologize, but I don't have enough information in the knowledge base to answer your question. Please try rephrasing your question or ask about a different topic.",
                'sources': [],
                'method': 'no_results',
                'confidence': 'none'
            }
        
        # Format context for Gemini
        context = self.format_context(search_results)
        
        # Generate response based on query type
        if query_type['is_comparison']:
            answer = self.gemini_client.compare_and_analyze(
                query,
                context,
                comparison_type="general"
            )
            method = 'comparison_analysis'
        elif query_type['needs_reasoning']:
            answer = self.gemini_client.answer_with_reasoning(
                query,
                context,
                require_explanation=True
            )
            method = 'reasoning_analysis'
        else:
            answer = self.gemini_client.generate_response(query, context)
            method = 'standard_analysis'
        
        # Extract sources
        sources = [result['metadata'] for result in search_results[:5]]  # Top 5 sources
        
        # Calculate confidence based on top result similarity
        top_distance = search_results[0].get('distance', 1.0)
        confidence = 'high' if top_distance < 0.3 else 'medium' if top_distance < 0.6 else 'low'
        
        return {
            'answer': answer,
            'sources': sources,
            'method': method,
            'confidence': confidence,
            'context_chunks': len(search_results)
        }
    
    def ask(self, query: str) -> Dict:
        """
        Main method to answer any question.
        
        Args:
            query: User's question
            
        Returns:
            Response dictionary with answer, sources, and metadata
        """
        print(f"\n🔍 Processing query: {query}")
        
        # Classify the query
        query_type = self.classify_query(query)
        print(f"📊 Query type: {', '.join([k for k, v in query_type.items() if v and k != 'needs_reasoning'])}")
        
        # Get answer
        response = self.answer_query(query, query_type)
        
        return response
    
    def get_stats(self) -> Dict:
        """Get chatbot statistics."""
        stats = self.vector_store.get_collection_stats()
        stats['model'] = 'gemini-2.5-flash'
        stats['embedding_model'] = 'all-MiniLM-L6-v2'
        return stats


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Initialize chatbot
    chatbot = WebsiteAIChatbot()
    
    # Print stats
    print("=" * 60)
    print("📊 CHATBOT STATISTICS")
    print("=" * 60)
    stats = chatbot.get_stats()
    print(f"Knowledge base: {stats['count']} chunks")
    print(f"LLM Model: {stats['model']}")
    print(f"Embedding Model: {stats['embedding_model']}")
    
    # Test queries
    test_queries = [
        "What services does Tundra Technical provide?",
        "Tell me about their experience in the industry",
        "What sectors do they serve?",
        "Compare their HVAC and plumbing services"
    ]
    
    for query in test_queries:
        print("\n" + "="*60)
        response = chatbot.ask(query)
        
        print(f"\n❓ Query: {query}")
        print(f"\n💡 Answer:\n{response['answer']}")
        print(f"\n📈 Confidence: {response['confidence']}")
        print(f"🔧 Method: {response['method']}")
        print(f"📚 Sources used: {len(response['sources'])}")
        
        if response['sources']:
            print("\n📎 Top sources:")
            for i, source in enumerate(response['sources'][:3], 1):
                print(f"  {i}. {source.get('title', 'N/A')}")