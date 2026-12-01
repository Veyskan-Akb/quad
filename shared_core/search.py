# Web search capability using Tavily API.
# Designed for LLM integration — returns clean summarized
# results rather than raw HTML.
# ─────────────────────────────────────────────────────────────

from tavily import TavilyClient
from shared_core.config import TAVILY_API_KEY

class SearchSystem:
    """
    Handles web search for the robot brain.
    
    Tavily is specifically designed for LLM use —
    it returns concise, relevant text rather than
    raw web pages full of ads and navigation clutter.
    """

    def __init__(self):
        if not TAVILY_API_KEY:
            raise RuntimeError(
                "[SEARCH] TAVILY_API_KEY not found in .env file."
            )
        
        self.client = TavilyClient(api_key=TAVILY_API_KEY)
        print("[SEARCH] Initialized. Ready.")

    def search(self, query: str, max_results: int = 3) -> str:
        """
        Search the web for current information.

        Parameters:
            query       — what to search for
            max_results — how many results to include (default 3)

        Returns a formatted string of results for the LLM to read.
        
        Tavily's search_depth options:
        - "basic"    — faster, cheaper, good for simple factual queries
        - "advanced" — slower, more thorough, better for complex topics
        We use "basic" by default since most queries are straightforward.
        """

        try:
            print(f"[SEARCH] Searching: '{query}'")

            response = self.client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=True
            )

            # include_answer=True asks Tavily to generate a short
            # direct answer alongside the raw results — very useful
            # for simple factual questions like "what is X" or
            # "who won Y" where one sentence is enough

            parts = []

            # Add Tavily's direct answer if available
            if response.get("answer"):
                parts.append(f"Direct answer: {response['answer']}")

            # Add individual search results
            results = response.get("results", [])

            if results:
                parts.append(f"\nTop {len(results)} sources:")
                for i, result in enumerate(results, 1):
                    title = result.get("title", "No title")
                    content = result.get("content", "No content")
                    url = result.get("url", "")

                    # Truncate content to keep token usage reasonable
                    # 300 characters is enough context without bloating
                    if len(content) > 300:
                        content = content[:300] + "..."
                    
                    parts.append(
                        f"{i}. {title}\n"
                        f"   {content}\n"
                        f"   Source: {url}"
                    )
            
            if not parts:
                return "No results found for that query."
            
            return "\n".join(parts)
        
        except Exception as e:
            print(f"[SEARCH] Error: {e}")
            return f"Search failed: {str(e)}"