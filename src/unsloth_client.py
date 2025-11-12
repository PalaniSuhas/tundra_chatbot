"""
Unsloth client for local LLM inference.
Alternative to Gemini API for running models locally.
"""

from typing import List, Optional
import torch
from unsloth import FastLanguageModel

class UnslothClient:
    """Client for local LLM inference using Unsloth."""
    
    def __init__(
        self,
        model_name: str = "unsloth/Meta-Llama-3.1-8B-Instruct",
        max_seq_length: int = 4096,
        load_in_4bit: bool = True
    ):
        """
        Initialize the Unsloth client.
        
        Args:
            model_name: Hugging Face model name (options below)
            max_seq_length: Maximum sequence length
            load_in_4bit: Whether to use 4-bit quantization (saves memory)
        
        Recommended models:
        - "unsloth/Meta-Llama-3.1-8B-Instruct" (Best quality, requires 6GB+ GPU)
        - "unsloth/Mistral-7B-Instruct-v0.3" (Good quality, 5GB+ GPU)
        - "unsloth/Phi-3.5-mini-instruct" (Fast, 3GB+ GPU)
        - "unsloth/Qwen2.5-7B-Instruct" (Excellent for reasoning)
        """
        print(f"🚀 Loading Unsloth model: {model_name}")
        
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        
        # Load model using Unsloth
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=load_in_4bit,
        )
        
        # Enable faster inference
        FastLanguageModel.for_inference(self.model)
        
        print("✓ Unsloth model loaded successfully\n")
        
        # Generation config
        self.generation_config = {
            'max_new_tokens': 1024,
            'temperature': 0.7,
            'top_p': 0.95,
            'top_k': 50,
            'repetition_penalty': 1.1,
            'do_sample': True,
        }
    
    def _format_prompt(
        self,
        query: str,
        context: List[str] = None,
        system_prompt: str = None
    ) -> str:
        """
        Format prompt for the model.
        
        Args:
            query: User's question
            context: Context information
            system_prompt: System instructions
            
        Returns:
            Formatted prompt string
        """
        # Default system prompt
        if system_prompt is None:
            system_prompt = """You are a knowledgeable AI assistant that answers questions based on website content.

Your guidelines:
- Provide clear, accurate, and helpful responses
- Base your answers strictly on the provided context
- If the context doesn't contain enough information, acknowledge this clearly
- Use natural, conversational language
- Be specific and cite relevant details from the context"""
        
        # Build messages for chat template
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add context if provided
        if context:
            context_text = "\n\n=== RELEVANT INFORMATION ===\n\n"
            for i, ctx in enumerate(context, 1):
                context_text += f"[Context {i}]\n{ctx}\n\n"
            context_text += "=== END OF CONTEXT ===\n\n"
            
            messages.append({
                "role": "user",
                "content": context_text + f"Question: {query}"
            })
        else:
            messages.append({
                "role": "user",
                "content": query
            })
        
        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        return prompt
    
    def generate_response(
        self,
        query: str,
        context: List[str] = None,
        system_prompt: str = None
    ) -> str:
        """
        Generate a response using the local model.
        
        Args:
            query: User's question
            context: List of context strings from knowledge base
            system_prompt: Optional system prompt
            
        Returns:
            Generated response
        """
        try:
            # Format the prompt
            prompt = self._format_prompt(query, context, system_prompt)
            
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_seq_length - self.generation_config['max_new_tokens']
            ).to(self.model.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **self.generation_config,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            return generated_text.strip()
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"I encountered an error while processing your request. Please try again."
    
    def compare_and_analyze(
        self,
        query: str,
        context: List[str],
        comparison_type: str = "general"
    ) -> str:
        """
        Generate comparative analysis.
        
        Args:
            query: User's comparison question
            context: Context for comparison
            comparison_type: Type of comparison
            
        Returns:
            Comparative analysis
        """
        system_prompt = f"""You are an expert analyst specializing in comparative analysis.

For this {comparison_type} comparison:
1. Analyze all provided information carefully
2. Highlight key similarities and differences
3. Present strengths and weaknesses objectively
4. Provide practical recommendations
5. Use clear structure with bullet points

Be thorough yet concise."""

        return self.generate_response(query, context, system_prompt)
    
    def summarize_content(self, content: List[str], focus: str = None) -> str:
        """
        Summarize content.
        
        Args:
            content: List of content strings to summarize
            focus: Optional focus area
            
        Returns:
            Summary
        """
        focus_text = f" Focus on: {focus}." if focus else ""
        system_prompt = f"""You are a skilled summarizer.

Create a clear, comprehensive summary that:
- Captures key information and essential points{focus_text}
- Uses organized structure with headings
- Maintains accuracy while being concise"""

        query = "Please provide a comprehensive summary of the content."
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

Before your final answer:
1. Break down the question
2. Identify relevant information
3. Explain your reasoning step-by-step
4. Provide a clear conclusion"""
        
        system_prompt = f"""You are a thoughtful AI assistant that provides well-reasoned answers.

Guidelines:
- Base answers on provided context
- Be specific with relevant details
- State clearly if information is insufficient
- Provide actionable insights{reasoning_instruction}"""

        return self.generate_response(query, context, system_prompt)


if __name__ == "__main__":
    # Test the Unsloth client
    print("Testing Unsloth Client\n")
    
    # Initialize client (will download model on first run)
    client = UnslothClient(
        model_name="unsloth/Phi-3.5-mini-instruct",  # Small model for testing
        load_in_4bit=True
    )
    
    # Test basic response
    context = [
        "Tundra Technical provides mechanical contracting services including HVAC, plumbing, and fire protection.",
        "They serve commercial, industrial, and institutional sectors across Western Canada."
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