"""
Gemini API client for complex reasoning and AI responses.
Updated with better model and improved prompting.
"""

import google.generativeai as genai
from typing import List, Dict, Optional
import os


class GeminiClient:
    """Client for interacting with Google's Gemini API."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Gemini client.
        
        Args:
            api_key: Gemini API key (if not provided, reads from env)
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        
        if not self.api_key:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable.")
        
        genai.configure(api_key=self.api_key)
        
        # Initialize model - using gemini-2.5-flash for better reasoning
        try:
            self.model = genai.GenerativeModel('gemini-2.5-flash')
            print("✓ Gemini client initialized with gemini-2.5-flash")
        except Exception as e:
            print(f"Warning: Could not initialize gemini-2.5-flash, trying gemini-1.5-flash...")
            try:
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                print("✓ Gemini client initialized with gemini-1.5-flash")
            except Exception as e2:
                raise ValueError(f"Could not initialize any Gemini model. Error: {e2}")
        
        # Configure generation settings for better outputs
        self.generation_config = {
            'temperature': 0.7,
            'top_p': 0.95,
            'top_k': 40,
            'max_output_tokens': 2048,
        }
    
    def generate_response(
        self,
        query: str,
        context: List[str] = None,
        system_prompt: str = None
    ) -> str:
        """
        Generate a response using Gemini.
        
        Args:
            query: User's question
            context: List of context strings from knowledge base
            system_prompt: Optional system prompt for context
            
        Returns:
            Generated response
        """
        try:
            # Build the prompt
            prompt_parts = []
            
            # Add system prompt or default
            if system_prompt:
                prompt_parts.append(system_prompt)
            else:
                prompt_parts.append("""You are a knowledgeable AI assistant that answers questions based on website content.

Your guidelines:
- Provide clear, accurate, and helpful responses
- Base your answers strictly on the provided context
- If the context doesn't contain enough information, acknowledge this clearly
- Use natural, conversational language
- Structure longer answers with clear sections
- Be specific and cite relevant details from the context
- If asked about something not in the context, say so honestly""")
            
            # Add context if provided
            if context:
                prompt_parts.append("\n\n=== RELEVANT INFORMATION FROM WEBSITE ===\n")
                for i, ctx in enumerate(context, 1):
                    prompt_parts.append(f"\n[Context {i}]\n{ctx}\n")
                prompt_parts.append("\n=== END OF CONTEXT ===\n")
            
            # Add the user's question
            prompt_parts.append(f"\n\nUSER QUESTION: {query}\n")
            prompt_parts.append("\nYour answer (based on the context provided):")
            
            full_prompt = "\n".join(prompt_parts)
            
            # Generate response with configured settings
            response = self.model.generate_content(
                full_prompt,
                generation_config=self.generation_config
            )
            
            return response.text
            
        except Exception as e:
            print(f"Error generating Gemini response: {e}")
            return f"I encountered an error while processing your request. Please try rephrasing your question or contact support if the issue persists."
    
    def compare_and_analyze(
        self,
        query: str,
        context: List[str],
        comparison_type: str = "general"
    ) -> str:
        """
        Generate comparative analysis using Gemini.
        
        Args:
            query: User's comparison question
            context: Context for comparison
            comparison_type: Type of comparison (product, service, feature, etc.)
            
        Returns:
            Comparative analysis
        """
        system_prompt = f"""You are an expert analyst specializing in comparative analysis.

Your task for this {comparison_type} comparison:
1. Carefully analyze all provided information
2. Create a structured comparison highlighting:
   - Key similarities between options
   - Important differences
   - Strengths and weaknesses of each
   - Practical implications for users
3. Provide clear, objective analysis
4. Make recommendations based on different scenarios or needs
5. Use bullet points and clear sections for readability

Be thorough yet concise. Focus on actionable insights."""

        return self.generate_response(query, context, system_prompt)
    
    def summarize_content(self, content: List[str], focus: str = None) -> str:
        """
        Summarize content using Gemini.
        
        Args:
            content: List of content strings to summarize
            focus: Optional focus area for the summary
            
        Returns:
            Summary
        """
        focus_text = f" Focus particularly on: {focus}." if focus else ""
        system_prompt = f"""You are a skilled summarizer that creates clear, comprehensive summaries.

Your task:
- Extract and synthesize the key information from the provided content
- Create a well-organized summary that captures essential points{focus_text}
- Use clear headings and bullet points where appropriate
- Maintain accuracy while being concise
- Highlight the most important takeaways"""

        query = "Please provide a comprehensive summary of the content above."
        return self.generate_response(query, content, system_prompt)
    
    def answer_with_reasoning(
        self,
        query: str,
        context: List[str],
        require_explanation: bool = True
    ) -> str:
        """
        Generate answer with step-by-step reasoning.
        
        Args:
            query: User's question
            context: Context information
            require_explanation: Whether to include reasoning steps
            
        Returns:
            Answer with reasoning
        """
        reasoning_instruction = ""
        if require_explanation:
            reasoning_instruction = """

Before providing your final answer:
1. Break down the question into key components
2. Identify relevant information in the context
3. Explain your reasoning step-by-step
4. Then provide a clear, final answer"""
        
        system_prompt = f"""You are a thoughtful AI assistant that provides well-reasoned, accurate answers.

Guidelines:
- Base all answers strictly on the provided context
- Be specific and cite relevant details
- If information is insufficient or missing, state this clearly
- Provide practical, actionable insights when relevant
- Use clear, professional language{reasoning_instruction}"""

        return self.generate_response(query, context, system_prompt)


if __name__ == "__main__":
    # Test the Gemini client
    from dotenv import load_dotenv
    load_dotenv()
    
    # Initialize client
    client = GeminiClient()
    
    # Test basic response
    context = [
        "Tundra Technical provides mechanical contracting services including HVAC, plumbing, and fire protection.",
        "They serve commercial, industrial, and institutional sectors across Western Canada.",
        "The company has over 20 years of experience in the industry."
    ]
    
    query = "What services does Tundra Technical provide?"
    
    print("\n--- Testing Basic Response ---")
    response = client.generate_response(query, context)
    print(response)
    
    # Test comparison
    print("\n--- Testing Comparison ---")
    comparison_query = "How do their services differ across sectors?"
    comparison_response = client.compare_and_analyze(
        comparison_query,
        context,
        comparison_type="service"
    )
    print(comparison_response)