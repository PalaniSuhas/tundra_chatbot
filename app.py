"""
Streamlit UI for Website AI Chatbot
Beautiful, modern interface with support for custom URLs
"""

import streamlit as st
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import json
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.scraper import WebsiteScraper
from src.embeddings import TextChunker, EmbeddingGenerator
from src.vector_store import VectorStore
from src.chatbot import WebsiteAIChatbot

# Suppress warnings
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Website AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    /* Chat container */
    .chat-container {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    
    /* Message bubbles */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 1rem 0;
        max-width: 80%;
        float: right;
        clear: both;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .bot-message {
        background: #f7f7f8;
        color: #2d3748;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 1rem 0;
        max-width: 80%;
        float: left;
        clear: both;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    /* Source cards */
    .source-card {
        background: white;
        border-left: 4px solid #667eea;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    /* Confidence badges */
    .confidence-high {
        background: #48bb78;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .confidence-medium {
        background: #ed8936;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .confidence-low {
        background: #f56565;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: white;
    }
    
    /* Stats cards */
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin: 1rem 0;
        text-align: center;
    }
    
    .stat-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #667eea;
        margin: 0.5rem 0;
    }
    
    .stat-label {
        color: #718096;
        font-size: 0.9rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #2d3748;
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        padding: 0.75rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'chatbot' not in st.session_state:
    st.session_state.chatbot = None
if 'knowledge_base_loaded' not in st.session_state:
    st.session_state.knowledge_base_loaded = False
if 'current_url' not in st.session_state:
    st.session_state.current_url = None

def create_directories():
    """Create necessary project directories"""
    directories = ['data/raw', 'data/processed', 'data/chroma_db']
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

def scrape_and_setup(url: str, max_pages: int = 50):
    """Scrape website and build knowledge base"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Scraping
        status_text.text("🌐 Scraping website...")
        progress_bar.progress(20)
        
        scraper = WebsiteScraper(url, max_pages=max_pages)
        pages = scraper.scrape_website()
        scraper.save_to_file(pages, 'data/raw/scraped_pages.json')
        
        # Step 2: Chunking
        status_text.text("✂️ Creating text chunks...")
        progress_bar.progress(40)
        
        chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
        chunks = chunker.chunk_pages(pages)
        
        # Step 3: Embeddings
        status_text.text("🧠 Generating embeddings...")
        progress_bar.progress(60)
        
        embedder = EmbeddingGenerator(model_name='all-MiniLM-L6-v2')
        chunks_with_embeddings = embedder.generate_embeddings(chunks)
        
        with open('data/processed/chunks_with_embeddings.json', 'w', encoding='utf-8') as f:
            json.dump(chunks_with_embeddings, f, indent=2, ensure_ascii=False)
        
        # Step 4: Vector DB
        status_text.text("💾 Building vector database...")
        progress_bar.progress(80)
        
        vector_store = VectorStore(persist_directory='data/chroma_db')
        vector_store.reset_collection()
        vector_store.add_chunks(chunks_with_embeddings)
        
        progress_bar.progress(100)
        status_text.text("✅ Knowledge base ready!")
        
        return True, len(pages), len(chunks)
        
    except Exception as e:
        status_text.text(f"❌ Error: {str(e)}")
        return False, 0, 0

def initialize_chatbot():
    """Initialize the chatbot"""
    try:
        if not os.getenv('GEMINI_API_KEY'):
            st.error("⚠️ GEMINI_API_KEY not found in environment variables!")
            return None
        
        chatbot = WebsiteAIChatbot(
            vector_store_path='data/chroma_db',
            embedding_model='all-MiniLM-L6-v2'
        )
        return chatbot
    except Exception as e:
        st.error(f"Error initializing chatbot: {e}")
        return None

def display_message(role: str, content: str, metadata: dict = None):
    """Display a chat message with styling"""
    if role == "user":
        st.markdown(f'<div class="user-message">👤 {content}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-message">🤖 {content}</div>', unsafe_allow_html=True)
        
        if metadata:
            # Display confidence
            confidence = metadata.get('confidence', 'unknown')
            if confidence == 'high':
                badge_class = 'confidence-high'
                badge_icon = '🎯'
            elif confidence == 'medium':
                badge_class = 'confidence-medium'
                badge_icon = '📊'
            else:
                badge_class = 'confidence-low'
                badge_icon = '⚠️'
            
            st.markdown(f"""
                <div style="margin-top: 0.5rem;">
                    <span class="{badge_class}">{badge_icon} {confidence.upper()} CONFIDENCE</span>
                </div>
            """, unsafe_allow_html=True)
            
            # Display sources
            sources = metadata.get('sources', [])
            if sources:
                with st.expander(f"📚 View {len(sources)} Sources"):
                    for i, source in enumerate(sources[:3], 1):
                        st.markdown(f"""
                            <div class="source-card">
                                <strong>{i}. {source.get('title', 'Unknown')}</strong><br>
                                <small>🔗 <a href="{source.get('url', '#')}" target="_blank">{source.get('url', 'N/A')}</a></small>
                            </div>
                        """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("# ⚙️ Configuration")
    
    # API Key status
    api_key = os.getenv('GEMINI_API_KEY')
    if api_key:
        st.success("✅ API Key Loaded")
    else:
        st.error("❌ No API Key Found")
        st.info("Add GEMINI_API_KEY to your .env file")
    
    st.markdown("---")
    
    # Website setup section
    st.markdown("### 🌐 Knowledge Base")
    
    # Check if knowledge base exists
    vector_db_exists = Path('data/chroma_db').exists() and any(Path('data/chroma_db').iterdir())
    
    if vector_db_exists and st.session_state.knowledge_base_loaded:
        st.success("✅ Knowledge Base Ready")
        
        # Display stats
        if st.session_state.chatbot:
            stats = st.session_state.chatbot.get_stats()
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Chunks</div>
                    <div class="stat-value">{stats['count']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            if st.session_state.current_url:
                st.info(f"📍 Source: {st.session_state.current_url}")
        
        # Reset button
        if st.button("🔄 Setup New Website"):
            st.session_state.knowledge_base_loaded = False
            st.session_state.chatbot = None
            st.session_state.messages = []
            st.rerun()
    else:
        # Setup new website
        url = st.text_input(
            "Website URL",
            value="https://www.tundratechnical.ca/",
            help="Enter the website URL to create knowledge base from"
        )
        
        max_pages = st.slider(
            "Max Pages to Scrape",
            min_value=5,
            max_value=100,
            value=50,
            help="Maximum number of pages to scrape from the website"
        )
        
        if st.button("🚀 Build Knowledge Base", type="primary"):
            if not api_key:
                st.error("Please add GEMINI_API_KEY to .env file first!")
            else:
                create_directories()
                
                with st.spinner("Building knowledge base..."):
                    success, num_pages, num_chunks = scrape_and_setup(url, max_pages)
                
                if success:
                    st.success(f"✅ Successfully processed {num_pages} pages into {num_chunks} chunks!")
                    st.session_state.knowledge_base_loaded = True
                    st.session_state.current_url = url
                    st.session_state.chatbot = initialize_chatbot()
                    st.rerun()
                else:
                    st.error("Failed to build knowledge base. Check the logs for details.")
    
    st.markdown("---")
    
    # Sample questions
    if st.session_state.knowledge_base_loaded:
        st.markdown("### 💡 Try asking:")
        sample_questions = [
            "What services are offered?",
            "Tell me about the company",
            "What industries do they serve?",
            "Compare different services"
        ]
        for question in sample_questions:
            if st.button(question, key=f"sample_{question}"):
                st.session_state.messages.append({"role": "user", "content": question})
                st.rerun()
    
    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
        **Website AI Chatbot**
        
        A powerful RAG-based chatbot that can answer questions about any website.
        
        Built with:
        - 🧠 Gemini AI
        - 🔍 Semantic Search
        - 📚 Vector Database
    """)

# Main content
st.markdown("# 🤖 Website AI Chatbot")
st.markdown("### Ask questions about the website content")

# Initialize chatbot if knowledge base is loaded but chatbot isn't
if st.session_state.knowledge_base_loaded and not st.session_state.chatbot:
    st.session_state.chatbot = initialize_chatbot()

# Display chat interface only if ready
if st.session_state.knowledge_base_loaded and st.session_state.chatbot:
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            display_message(
                message["role"],
                message["content"],
                message.get("metadata")
            )
    
    # Chat input
    st.markdown("---")
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Your question:",
            key="user_input",
            placeholder="Type your question here...",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send 📨", type="primary", use_container_width=True)
    
    # Process user input
    if send_button and user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get bot response
        with st.spinner("🤔 Thinking..."):
            response = st.session_state.chatbot.ask(user_input)
        
        # Add bot message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response['answer'],
            "metadata": {
                "confidence": response.get('confidence'),
                "sources": response.get('sources', []),
                "method": response.get('method')
            }
        })
        
        st.rerun()
    
    # Clear chat button
    if st.session_state.messages and st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

else:
    # Welcome screen
    st.markdown("""
        <div style="text-align: center; padding: 3rem;">
            <h2>👋 Welcome to Website AI Chatbot!</h2>
            <p style="font-size: 1.2rem; color: #718096; margin: 2rem 0;">
                Get started by setting up a knowledge base from any website.
            </p>
            <p style="font-size: 1rem; color: #a0aec0;">
                👈 Use the sidebar to configure and build your knowledge base
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Feature cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="stat-card">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🧠</div>
                <h3>Smart AI</h3>
                <p>Powered by Gemini for intelligent responses</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="stat-card">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🔍</div>
                <h3>Semantic Search</h3>
                <p>Find relevant information instantly</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="stat-card">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🌐</div>
                <h3>Any Website</h3>
                <p>Works with any public website</p>
            </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #a0aec0; padding: 1rem;">
        Made with ❤️ using Streamlit | Powered by Gemini AI
    </div>
""", unsafe_allow_html=True)