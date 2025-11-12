"""
Main entry point for the Website AI Chatbot.
Interactive command-line interface.
"""
import os
import sys
from pathlib import Path

# Suppress warnings and set environment variables BEFORE importing other modules
# --- Recommended Placement for Fixes ---
os.environ['ANONYMIZED_TELEMETRY'] = 'False' # For ChromaDB
os.environ['TOKENIZERS_PARALLELISM'] = 'false' # For Sentence Transformers
# ---------------------------------------

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

from dotenv import load_dotenv
from src.scraper import WebsiteScraper
from src.embeddings import TextChunker, EmbeddingGenerator
from src.vector_store import VectorStore
from src.chatbot import WebsiteAIChatbot
import json


def setup_project():
    """Create necessary directories."""
    directories = [
        'data/raw',
        'data/processed',
        'data/chroma_db'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✓ Project directories created")


def scrape_and_process(url: str, max_pages: int = 50):
    """
    Scrape website and process content.
    
    Args:
        url: Website URL to scrape
        max_pages: Maximum pages to scrape
    """
    print(f"\n{'='*60}")
    print("STEP 1: Scraping Website")
    print(f"{'='*60}\n")
    
    # Scrape website
    scraper = WebsiteScraper(url, max_pages=max_pages)
    pages = scraper.scrape_website()
    
    # Save raw data
    raw_file = 'data/raw/scraped_pages.json'
    scraper.save_to_file(pages, raw_file)
    
    print(f"\n{'='*60}")
    print("STEP 2: Creating Text Chunks")
    print(f"{'='*60}\n")
    
    # Chunk the text
    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk_pages(pages)
    
    print(f"\n{'='*60}")
    print("STEP 3: Generating Embeddings")
    print(f"{'='*60}\n")
    
    # Generate embeddings
    embedder = EmbeddingGenerator(model_name='all-MiniLM-L6-v2')
    chunks_with_embeddings = embedder.generate_embeddings(chunks)
    
    # Save processed chunks
    processed_file = 'data/processed/chunks_with_embeddings.json'
    with open(processed_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_with_embeddings, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved processed chunks to {processed_file}")
    
    print(f"\n{'='*60}")
    print("STEP 4: Building Vector Database")
    print(f"{'='*60}\n")
    
    # Add to vector store
    vector_store = VectorStore(persist_directory='data/chroma_db')
    vector_store.reset_collection()
    vector_store.add_chunks(chunks_with_embeddings)
    
    stats = vector_store.get_collection_stats()
    print(f"\n✓ Vector database built with {stats['count']} chunks")
    
    print(f"\n{'='*60}")
    print("✓ Setup Complete! Ready to chat.")
    print(f"{'='*60}\n")


def interactive_chat():
    """Run interactive chat session."""
    print("\n" + "="*60)
    print("Website AI Chatbot - Interactive Mode")
    print("="*60)
    print("\nCommands:")
    print("  - Type your question to get an answer")
    print("  - Type 'stats' to see knowledge base statistics")
    print("  - Type 'quit' or 'exit' to stop")
    print("="*60 + "\n")
    
    # Initialize chatbot
    try:
        chatbot = WebsiteAIChatbot(
            vector_store_path='data/chroma_db',
            embedding_model='all-MiniLM-L6-v2'
        )
    except Exception as e:
        print(f"Error initializing chatbot: {e}")
        print("\nMake sure you have:")
        print("1. Set GEMINI_API_KEY in .env file")
        print("2. Run the setup process first")
        return
    
    # Chat loop
    while True:
        try:
            # Get user input
            user_input = input("\n🤔 You: ").strip()
            
            if not user_input:
                continue
            
            # Check for commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'stats':
                stats = chatbot.get_stats()
                print(f"\n📊 Knowledge Base Stats:")
                print(f"   Collection: {stats['name']}")
                print(f"   Total chunks: {stats['count']}")
                print(f"   Location: {stats['persist_directory']}")
                continue
            
            # Get response
            print("\n🤖 Assistant: ", end="", flush=True)
            response = chatbot.ask(user_input)
            
            # Print answer
            print(response['answer'])
            
            # Print sources if available
            if response.get('sources'):
                print(f"\n📚 Sources ({len(response['sources'])} found):")
                for i, source in enumerate(response['sources'][:3], 1):
                    title = source.get('title', 'Unknown')
                    url = source.get('url', 'N/A')
                    print(f"   {i}. {title}")
                    print(f"      {url}")
            
            print(f"\n💡 Method: {response['method']}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    """Main function."""
    # Load environment variables
    load_dotenv()
    
    # Setup directories
    setup_project()
    
    print("\n" + "="*60)
    print("Website AI Chatbot Setup")
    print("="*60)
    
    # Check if data exists
    vector_db_exists = Path('data/chroma_db').exists() and any(Path('data/chroma_db').iterdir())
    
    if not vector_db_exists:
        print("\n⚠️  No existing knowledge base found.")
        print("\nOptions:")
        print("1. Scrape and setup a new website")
        print("2. Exit and setup manually")
        
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == '1':
            url = input("\nEnter website URL (default: https://www.tundratechnical.ca/): ").strip()
            if not url:
                url = "https://www.tundratechnical.ca/"
            
            max_pages = input("Maximum pages to scrape (default: 50): ").strip()
            max_pages = int(max_pages) if max_pages else 50
            
            # Check for API key
            if not os.getenv('GEMINI_API_KEY'):
                print("\n❌ Error: GEMINI_API_KEY not found in .env file")
                print("Please add your Gemini API key to the .env file")
                return
            
            # Scrape and process
            scrape_and_process(url, max_pages)
        else:
            print("\n📝 To setup manually:")
            print("1. Add GEMINI_API_KEY to .env file")
            print("2. Run the scraper: python -m src.scraper")
            print("3. Process chunks: python -m src.embeddings")
            print("4. Build vector DB: python -m src.vector_store")
            return
    else:
        print("\n✓ Knowledge base found!")
    
    # Check API key
    if not os.getenv('GEMINI_API_KEY'):
        print("\n❌ Error: GEMINI_API_KEY not found in .env file")
        print("Please add your Gemini API key to continue")
        return
    
    # Start interactive chat
    interactive_chat()


if __name__ == "__main__":
    main()