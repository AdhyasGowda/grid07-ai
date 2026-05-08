"""
Configuration management for the Grid07 AI Engineering Assignment.
Loads environment variables and provides centralized configuration.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Central configuration class for the application."""
    
    # LLM Configuration
    #OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2")
    
    # Vector Store Configuration
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    # Application Settings
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
    MAX_POST_LENGTH = int(os.getenv("MAX_POST_LENGTH", "280"))
    
    # Bot Personas (loaded from environment or defaults)
    BOT_PERSONAS = {
        "bot_a": {
            "name": "Tech Maximalist",
            "persona": os.getenv(
                "BOT_A_PERSONA",
                "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
            ),
            "bot_id": "bot_tech_001"
        },
        "bot_b": {
            "name": "Doomer / Skeptic",
            "persona": os.getenv(
                "BOT_B_PERSONA",
                "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature."
            ),
            "bot_id": "bot_doomer_002"
        },
        "bot_c": {
            "name": "Finance Bro",
            "persona": os.getenv(
                "BOT_C_PERSONA",
                "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
            ),
            "bot_id": "bot_finance_003"
        }
    }