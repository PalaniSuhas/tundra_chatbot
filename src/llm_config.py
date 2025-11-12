"""
Main chatbot module with flexible LLM backend support.
Updated to use LLM factory for easy model switching.
"""

from typing import Dict, List, Optional
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.llm_config import get_llm_client, LLMConfig
import os


class WebsiteAIChatbot:
    """
    AI Chatbot that answers questions about a website using:
    1. Vector database for knowledge base
    2. Configurable LLM (Gemini or Unsloth) for reasoning
    """
    
    def __init__(
        self,
        vector_store_path: str = "data/chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_provider: Optional[str] = None
    ):
        """
        Initialize the chatbot.
        
        Args:
            vector_store_path: Path to vector database
            embedding_model: Embedding model name
            llm_provider: LLM provider ('gemini' or 'unsloth')
                         If None, reads from CHATBOT_LLM_PROVIDER env variable
        """
        print("🤖 Initializing Website AI Chatbot...")
        
        # Initialize components
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        self.vector_store = VectorStore(persist_directory=vector_store_path)
        
        # Initialize LLM client using factory
        self.llm_client = get_llm_client(provider=llm_provider)
        self.llm_provider = llm_provider or os.getenv('CHATBOT_LLM_PROVIDER', 'gemini')
        
        # Configuration
        self.top_k_results = 8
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
    
    def format_context(self, search_results: List[Dict], include_scores: bool = True) -> List[str]:
        """
        Format search results into context strings.
        
        Args:
            search_results: Results from vector search
            include_scores: Whether to include relevance scores
            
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
            
            if include_scores:
                similarity = 1 - distance if distance is not None else 0
                formatted = f"""--- Source {i} (Relevance: {similarity:.1%}) ---
Title: {title}
URL: {url}

Content:
{text}
"""
            else:
                formatted = f"""--- Source {i} ---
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
                              'differ', 'contrast', 'which is better', 'similarities']
        is_comparison = any(keyword in query_lower for keyword in comparison_keywords)
        
        # List queries
        list_keywords = ['list', 'what are', 'tell me about all', 'show me', 'enumerate',
                        'name all', 'what types']
        is_list = any(keyword in query_lower for keyword in list_keywords)
        
        # Factual queries
        factual_keywords = ['what is', 'who is', 'when', 'where', 'how many', 'does',
                           'do they', 'is there']
        is_factual = any(keyword in query_lower for keyword in factual_keywords)
        
        # Explanation queries
        explanation_keywords = ['why', 'how does', 'explain', 'describe', 'tell me about',
                               'what makes', 'how do']
        is_explanation = any(keyword in query_lower for keyword in explanation_keywords)
        
        # Process queries
        process_keywords = ['steps', 'process', 'procedure', 'how to', 'workflow']
        is_process = any(keyword in query_lower for keyword in process_keywords)
        
        return {
            'is_comparison': is_comparison,
            'is_list': is_list,
            'is_factual': is_factual,
            'is_explanation': is_explanation,
            'is_process': is_process,
            'needs_reasoning': is_comparison or is_explanation or is_process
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
        if query_type['is_comparison'] or query_type['is_list']:
            n_results = 12
        else:
            n_results = self.top_k_results
            
        search_results = self.search_knowledge_base(query, n_results=n_results)
        
        # Check if we have any results
        if not search_results or len(search_results) < self.min_results_for_answer:
            return {
                'answer': "I apologize, but I don't have enough information in my knowledge base to answer your question. The website content may not cover this topic, or your question might need to be rephrased. Please try asking about a different aspect or provide more context.",
                'sources': [],
                'method': 'no_results',
                'confidence': 'none',
                'query_type': query_type
            }
        
        # Check relevance of top result
        top_distance = search_results[0].get('distance', 1.0)
        if top_distance > 0.7:  # Very low relevance
            return {
                'answer': "I found some information, but it doesn't seem very relevant to your specific question. Could you rephrase your question or ask about something more specific to the website's content?",
                'sources': [search_results[0]['metadata']],
                'method': 'low_relevance',
                'confidence': 'very_low',
                'query_type': query_type
            }
        
        # Format context for LLM
        context = self.format_context(search_results)
        
        # Generate response based on query type
        try:
            if query_type['is_comparison']:
                answer = self.llm_client.compare_and_analyze(
                    query,
                    context,
                    comparison_type="general"
                )
                method = 'comparison_analysis'
            elif query_type['needs_reasoning']:
                answer = self.llm_client.answer_with_reasoning(
                    query,
                    context,
                    require_explanation=True
                )
                method = 'reasoning_analysis'
            else:
                answer = self.llm_client.generate_response(query, context)
                method = 'standard_analysis'
        except Exception as e:
            print(f"❌ Error generating LLM response: {e}")
            return {
                'answer': f"I encountered an error while generating the response. Please try again or rephrase your question.",
                'sources': [result['metadata'] for result in search_results[:3]],
                'method': 'error',
                'confidence': 'error',
                'query_type': query_type
            }
        
        # Extract sources
        sources = [result['metadata'] for result in search_results[:5]]
        
        # Calculate confidence based on top result similarity
        if top_distance < 0.25:
            confidence = 'high'
        elif top_distance < 0.5:
            confidence = 'medium'
        else:
            confidence = 'low'
        
        return {
            'answer': answer,
            'sources': sources,
            'method': method,
            'confidence': confidence,
            'context_chunks': len(search_results),
            'query_type': query_type
        }
    
    def ask(self, query: str) -> Dict:
        """
        Main method to answer any question.
        
        Args:
            query: User's question
            
        Returns:
            Response dictionary with answer, sources, and metadata
        """
        if not query or len(query.strip()) == 0:
            return {
                'answer': "Please provide a question to answer.",
                'sources': [],
                'method': 'empty_query',
                'confidence': 'none'
            }
        
        print(f"\n🔍 Processing query: {query}")
        
        # Classify the query
        query_type = self.classify_query(query)
        query_type_str = ', '.join([k.replace('is_', '').replace('_', ' ') 
                                    for k, v in query_type.items() 
                                    if v and k.startswith('is_')])
        if query_type_str:
            print(f"📊 Query type: {query_type_str}")
        
        # Get answer
        response = self.answer_query(query, query_type)
        
        return response
    
    def get_stats(self) -> Dict:
        """Get chatbot statistics."""
        stats = self.vector_store.get_collection_stats()
        stats['llm_provider'] = self.llm_provider
        stats['embedding_model'] = 'all-MiniLM-L6-v2'
        return stats


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Initialize chatbot
    # Use environment variable or specify here
    # chatbot = WebsiteAIChatbot(llm_provider='unsloth')  # For local model
    chatbot = WebsiteAIChatbot()  # Uses default from env
    
    # Print stats
    print("=" * 60)
    print("📊 CHATBOT STATISTICS")
    print("=" * 60)
    stats = chatbot.get_stats()
    print(f"Knowledge base: {stats['count']} chunks")
    print(f"LLM Provider: {stats['llm_provider']}")
    print(f"Embedding Model: {stats['embedding_model']}")
    print(f"Location: {stats['persist_directory']}")
    
    # Test queries with different types
    test_queries = [
        "What services does Tundra Technical provide?",  # Factual
        "Compare their HVAC and plumbing services",      # Comparison
        "Why should I choose this company?",             # Explanation
        "List all the sectors they serve",               # List
    ]
    
    for query in test_queries:
        print("\n" + "="*60)
        response = chatbot.ask(query)
        
        print(f"\n❓ Query: {query}")
        print(f"\n💡 Answer:\n{response['answer']}")
        print(f"\n📈 Confidence: {response.get('confidence', 'N/A')}")
        print(f"🔧 Method: {response.get('method', 'N/A')}")
        print(f"📚 Sources: {len(response.get('sources', []))}")
        
        if response.get('sources'):
            print("\n📎 Top sources:")
            for i, source in enumerate(response['sources'][:2], 1):
                print(f"  {i}. {source.get('title', 'N/A')}")