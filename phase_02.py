from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph
from typing import TypedDict

# LLM - Using Ollama for local inference
llm = ChatOllama(model="llama3", temperature=0.7)

# Bot personas
bot_personas = {
    "A": "Tech maximalist. Loves AI, crypto.",
    "B": "Skeptic. Hates tech and capitalism.",
    "C": "Finance bro. Talks about money and ROI."
}

# Mock search tool
@tool(description="Search for information about a query")
def mock_searxng_search(query: str) -> str:
    """Search for information about a query."""
    if "crypto" in query:
        return "Bitcoin hits all-time high"
    elif "AI" in query:
        return "New AI model released"
    else:
        return "Stock market fluctuates"

# Graph state
class State(TypedDict):
    bot_id: str
    topic: str
    search_result: str
    post_content: str

# Node 1: Decide topic
def decide_topic(state):
    persona = bot_personas[state["bot_id"]]
    prompt = f"Persona: {persona}\nWhat topic should you post about?"
    topic = llm.invoke(prompt).content
    return {"topic": topic}

# Node 2: Search
def search(state):
    result = mock_searxng_search(state["topic"])
    return {"search_result": result}

# Node 3: Draft post
def draft_post(state):
    persona = bot_personas[state["bot_id"]]
    prompt = f"""
    Persona: {persona}
    Topic: {state['topic']}
    Context: {state['search_result']}

    Write a 280 character opinionated post.
    Return JSON:
    {{
        "bot_id": "{state['bot_id']}",
        "topic": "...",
        "post_content": "..."
    }}
    """
    response = llm.invoke(prompt).content
    return {"post_content": response}

# Build graph
builder = StateGraph(State)
builder.add_node("decide", decide_topic)
builder.add_node("search", search)
builder.add_node("draft", draft_post)

builder.set_entry_point("decide")
builder.add_edge("decide", "search")
builder.add_edge("search", "draft")

graph = builder.compile()

# Run
def web_search(state):
    result = mock_searxng_search.invoke(state["query"])
    return {"search_result": result}
