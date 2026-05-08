"""
Phase 2: The Autonomous Content Engine
Uses LangGraph + Ollama - NO API KEY REQUIRED
"""
from typing import TypedDict, Dict, Any
import json
import random
from datetime import datetime
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from config import Config

# Import Ollama
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

# Define state
class ContentState(TypedDict):
    bot_id: str
    bot_persona: str
    bot_name: str
    search_query: str
    search_results: str
    final_json: Dict[str, Any]

# Regular function - NOT decorated with @tool
def mock_searxng_search(query: str) -> str:
    """Mock search returning relevant headlines"""
    search_db = {
        "ai": [
            "OpenAI releases GPT-5 with enhanced reasoning",
            "EU passes comprehensive AI regulation bill",
            "Study shows AI could automate 40% of jobs by 2030"
        ],
        "crypto": [
            "Bitcoin reaches new all-time high of $150,000",
            "SEC approves first Bitcoin ETF after years of rejection"
        ],
        "tesla": [
            "Tesla stock jumps 15% after record quarterly deliveries",
            "Tesla battery breakthrough doubles range"
        ],
        "market": [
            "S&P 500 hits record high amid tech rally",
            "Federal Reserve signals potential rate cuts in 2024"
        ],
        "tech": [
            "Apple Vision Pro sales exceed expectations",
            "Quantum computing breakthrough at IBM"
        ],
        "climate": [
            "Global temperatures reach record highs",
            "Renewable energy surpasses coal for first time"
        ],
        "social": [
            "TikTok ban debate intensifies in Congress",
            "Meta faces $3 billion fine for privacy violations"
        ],
        "environmental": [
            "UN climate report shows urgent action needed",
            "Green technology investments hit record levels"
        ]
    }
    
    query_lower = query.lower()
    articles = []
    for keyword, headlines in search_db.items():
        if keyword in query_lower:
            articles.extend(headlines)
    
    if not articles:
        articles = [
            "Tech industry faces new regulatory challenges",
            "Innovation continues despite economic uncertainty",
            "Digital transformation accelerates across industries"
        ]
    
    selected = random.sample(articles, min(2, len(articles)))
    return "Recent News:\n" + "\n".join(f"- {a}" for a in selected)

class ContentEngine:
    def __init__(self):
        print("📥 Initializing Content Engine with Ollama...")
        self.llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.OLLAMA_MODEL,
            temperature=0.7
        )
        self.graph = self._build_graph()
        print("✅ Content Engine ready!")
    
    def _decide_search_node(self, state: ContentState) -> ContentState:
        """Node 1: Bot decides topic and creates search query"""
        messages = [
            SystemMessage(content=f"""You are {state['bot_name']}.
Persona: {state['bot_persona']}

Decide what topic you want to post about today based on your persona.
Return ONLY a short search query (3-5 words max).
Example: "AI regulation news"
Do not include explanations, just the query."""),
            HumanMessage(content="What should I post about?")
        ]
        
        response = self.llm.invoke(messages)
        state["search_query"] = response.content.strip().strip('"').strip("'")
        print(f"🔍 Search: {state['search_query']}")
        return state
    
    def _web_search_node(self, state: ContentState) -> ContentState:
        """Node 2: Execute mock search"""
        state["search_results"] = mock_searxng_search(state["search_query"])
        print(f"📰 Found news")
        return state
    
    def _draft_post_node(self, state: ContentState) -> ContentState:
        """Node 3: Generate post in JSON format"""
        messages = [
            SystemMessage(content=f"""You are {state['bot_name']}.
Persona: {state['bot_persona']}

Write a highly opinionated 280-character post based on:
{state['search_results']}

Return ONLY valid JSON (no markdown, no extra text):
{{"bot_id": "{state['bot_id']}", "topic": "brief topic here", "post_content": "your post here"}}

The JSON must be valid. No other text."""),
            HumanMessage(content="Create your post.")
        ]
        
        response = self.llm.invoke(messages)
        content = response.content.strip()
        
        # Parse the JSON from response
        try:
            # Clean up response
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            parsed = json.loads(content)
            state["final_json"] = parsed
            
            # Enforce character limit
            if len(parsed.get("post_content", "")) > 280:
                parsed["post_content"] = parsed["post_content"][:277] + "..."
                state["final_json"] = parsed
                
        except Exception as e:
            print(f"⚠️ JSON parse error, using fallback")
            # Fallback - use the raw response
            state["final_json"] = {
                "bot_id": state["bot_id"],
                "topic": state["search_query"],
                "post_content": content[:280]
            }
        
        return state
    
    def _build_graph(self):
        """Build LangGraph state machine"""
        workflow = StateGraph(ContentState)
        
        workflow.add_node("decide_search", self._decide_search_node)
        workflow.add_node("search", self._web_search_node)
        workflow.add_node("draft", self._draft_post_node)
        
        workflow.set_entry_point("decide_search")
        workflow.add_edge("decide_search", "search")
        workflow.add_edge("search", "draft")
        workflow.add_edge("draft", END)
        
        return workflow.compile()
    
    def generate_post(self, bot_id: str, bot_persona: str, bot_name: str) -> dict:
        """Generate a post for a bot"""
        initial_state = ContentState(
            bot_id=bot_id,
            bot_persona=bot_persona,
            bot_name=bot_name,
            search_query="",
            search_results="",
            final_json={}
        )
        
        try:
            final_state = self.graph.invoke(initial_state)
            return final_state["final_json"]
        except Exception as e:
            print(f"❌ Error: {e}")
            return {
                "bot_id": bot_id,
                "topic": "Error",
                "post_content": "Failed to generate post"
            }

# Test function
def test_phase_2():
    """Test Phase 2"""
    print("\n" + "=" * 60)
    print("PHASE 2: AUTONOMOUS CONTENT ENGINE")
    print("=" * 60)
    
    engine = ContentEngine()
    
    for bot_key, bot_data in Config.BOT_PERSONAS.items():
        print(f"\n🤖 {bot_data['name']}")
        print("-" * 40)
        
        result = engine.generate_post(
            bot_id=bot_data["bot_id"],
            bot_persona=bot_data["persona"],
            bot_name=bot_data["name"]
        )
        
        print("📊 Generated Post:")
        print(json.dumps(result, indent=2))
        print(f"📏 Length: {len(result.get('post_content', ''))} chars")