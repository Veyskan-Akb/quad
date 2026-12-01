# shared_core/memory.py
# ─────────────────────────────────────────────────────────────
# Long-term memory using ChromaDB (vector database).
#
# A vector database stores text as mathematical coordinates
# (vectors) so you can search by meaning rather than exact words.
# "I was tired" and "I felt exhausted" are close in vector space
# even though they share no words.
# ─────────────────────────────────────────────────────────────

import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime
from shared_core.config import MEMORY_DB_PATH, MEMORY_RETRIEVAL_COUNT

class MemorySystem:
    """
    Handles storing and retrieving the robot's long-term memories.

    ChromaDB organizes data into "collections" — think of a collection
    like a table in a regular database.
    """

    def __init__(self):
        # PersistentClient saves data to disk so memories survive
        # between sessions. The data goes into MEMORY_DB_PATH folder.
        self.client = chromadb.PersistentClient(path=MEMORY_DB_PATH)

        # SentenceTransformerEmbeddingFunction converts text into
        # vectors locally on your machine — no API call needed.
        # "all-MiniLM-L6-v2" is a small, fast, good-quality model.
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        # get_or_create_collection: if "memories" collection already
        # exists (from a previous session), use it. Otherwise create it.
        self.collection = self.client.get_or_create_collection(
            name="memories",
            embedding_function=embedding_fn
        )

        print(f"[MEMORY] Loaded. {self.collection.count()} memories stored.")

    def store(self, text: str, category: str = "general") -> str:
        """
        Save a piece of information permanently.

        Parameters: 
        text     — the content to remember
        category — tag for organizing memories (e.g. "observation", "user_preference")

        Returns a confirmation string.
        """
        # We need a unique ID for each memory.
        # Using timestamp ensures uniqueness — no two memories
        # are stored at the exact same microsecond.
        timestamp = datetime.now().isoformat()
        memory_id = f"mem_{timestamp}"

        # collection.add() stores the text.
        # ChromaDB automatically converts text → vector using
        # the embedding function we set up in __init__.
        self.collection.add(
        documents=[text],           # the actual text content
        ids=[memory_id],            # unique identifier
        metadatas=[{                # extra data stored alongside
            "timestamp": timestamp,
            "category": category
            }]
        )

        print(f"[MEMORY] Stored: '{text[:50]}...' " if len(text) > 50 else f"[MEMORY] Stored: '{text}'")
        return f"Memory stored: {text}"
        
    def retrieve(self, query: str) -> list:
        """
        Search memories by meaning and return the most relevant ones.

        Parameters:
        query — what you're looking for, in plain language

        Returns a formatted string of the most relevant memories.
        """
        # Nothing to search if memory is empty
        if self.collection.count() == 0:
            return "No memories stored yet."
            
        # collection.query() converts the query text → vector,
        # then finds the stored memories whose vectors are closest.
        # n_results caps how many we retrieve.
        results = self.collection.query(
            query_texts=[query],
            n_results= min(MEMORY_RETRIEVAL_COUNT, self.collection.count())
        )

        # results["documents"] is a list of lists because you can
        # query multiple queries at once. We only sent one query
        # so we take index [0] to get our results.

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        if not documents:
            return "No relevant memories found."
            
        # Format results into a readable string for the LLM
        formatted = []
        for doc,meta in zip(documents, metadatas):
            timestamp = meta.get("timestamp", "unknown time")
            formatted.append(f"[{timestamp[:10]}] {doc}")
                
        return "\n".join(formatted)
    
    def delete(self, query: str) -> str:
        """
        Find the memory most semantically similar to the query
        and delete it permanently.

        We search first rather than requiring an exact ID because
        the user will say things like "forget that I drink coffee"
        not "delete memory ID mem_2026-06-29T14:23:11".
        """
        
        if self.collection.count() == 0:
            return "No memories to delete."
    
        # Find the single closest matching memory
        results = self.collection.query(
            query_texts=[query],
            n_results=1
        )

        if not results["documents"][0]:
            return "No matching memory found to delete."
        
        # Extract the ID and content of the match
        memory_id = results["ids"][0][0]
        memory_content = results["documents"][0][0]

        # Delete by ID — ChromaDB's delete() takes a list of IDs
        self.collection.delete(ids=[memory_id])

        print(f"[MEMORY] Deleted: '{memory_content[:50]}'")
        return f"Deleted memory: '{memory_content}'"

    def edit(self, query: str, new_content: str) -> str:
        """
        Find the memory most similar to the query and replace
        its content with new_content.

        ChromaDB doesn't have a direct update method — the standard
        approach is delete the old entry then store a new one.
        We preserve the original timestamp in metadata so you can
        see when the memory was first created.
        """
        if self.collection.count() == 0:
            return "No memories to edit."
        
        # Find the closest matching memory
        results = self.collection.query(
            query_texts=[query],
            n_results=1
        )

        if not results["documents"][0]:
            return "No matching memory found to edit."
        
        memory_id = results["ids"][0][0]
        old_content = results["documents"][0][0]
        old_metadata = results["metadatas"][0][0]

        # Delete the old entry
        self.collection.delete(ids=[memory_id])

        # Store the new content with the same ID so history is traceable
        # Add an "edited_at" field to metadata so we know it was modified
        updated_metadata = {
            "timestamp": old_metadata.get("timestamp", datetime.now().isoformat()),
            "category": old_metadata.get("category", "general"),
            "edited_at": datetime.now().isoformat()
        }

        self.collection.add(
            documents=[new_content],
            ids=[memory_id],
            metadatas=[updated_metadata]
        )

        print(f"[MEMORY] Edited: '{old_content[:40]}' → '{new_content[:40]}'")
        return f"Updated memory from '{old_content}' to '{new_content}'"
    
    def summarize(self, category: str = "general", llm_client=None) -> str:
        """
        Find all memories in a category, use the LLM to condense them
        into a single comprehensive summary, then replace them all
        with that one summary memory.

        This reduces ChromaDB size and token usage over time —
        instead of 20 individual "user preference" memories,
        you have one well-organized summary.

        Parameters:
            category   — which category of memories to summarize
            llm_client — the Anthropic client from brain.py, needed
                         to make the summarization API call
        """
        if self.collection.count() == 0:
            return "No memories to summarize."

        if llm_client is None:
            return "Summarization requires LLM access — not available."
        
        # Retrieve ALL memories in this category
        # We can't filter by metadata in ChromaDB's basic query,
        # so we get all memories and filter in Python
        all_results = self.collection.get()

        # Filter to just the requested category
        category_memories = []
        category_ids = []

        for doc, meta, mem_id in zip(
            all_results["documents"],
            all_results["metadatas"],
            all_results["ids"]
        ):
            if meta.get("category") == category:
                category_memories.append(doc)
                category_ids.append(mem_id)

        if len(category_memories) == 0:
            existing_categories = list(set(
                meta.get("category", "general")
                for meta in all_results["metadatas"]))
            
            return (
                f"No memories found in category '{category}'. "
                f"Existing categories: {existing_categories}"
            )

        # Need at least 3 memories to summarize; otherwise the summary
        # would be too vague and unhelpful.
        if len(category_memories) < 3:
            return (
                f"Only {len(category_memories)} memories in category "
                f"'{category}' — not enough to summarize (need at least 3)."
            )
        
        # Build a prompt asking the LLM to summarize these memories
        memories_text = "\n".join(
            f"- {mem}" for mem in category_memories
        )

        prompt = (
            f"Here are {len(category_memories)} stored memories "
            f"in the category '{category}':\n\n"
            f"{memories_text}\n\n"
            f"Please write a single concise paragraph that captures "
            f"all the important information from these memories, "
            f"eliminating redundancy. Be specific and factual."
        )

        # Call the LLM for summarization
        response = llm_client.messages.create(
            model="claude-opus-4-5",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )

        summary = response.content[0].text.strip()

        # Safety guard before deleting
        if not category_ids:
            return "No memories found to summarize."
        
        # This is a defensive programming pattern — a safety net that catches a theoretically impossible situation. By the time code 
        # reaches this line, Block 1 already confirmed category_memories has 3+ items, so category_ids should never be empty here. 
        # But we add the guard anyway for two reasons: First, software can behave unexpectedly in edge cases we haven't thought of 
        # — maybe a memory gets deleted between the filter loop and the delete call (unlikely but theoretically possible in a 
        # multi-threaded future version of the code). The guard costs nothing and prevents a crash if something unexpected happens.
        # Second, ChromaDB specifically raises an error if you call delete(ids=[]) with an empty list — unlike many operations that 
        # simply do nothing when given empty input, ChromaDB treats it as a mistake and crashes. The guard prevents us from ever 
        # making that call.

        # Delete all the individual memories we just summarized
        self.collection.delete(ids=category_ids)

        # Store the summary as a single new memory
        self.store(
            text=f"[Summary of {len(category_memories)} memories] {summary}",
            category=category
        )

        print(f"[MEMORY] Summarized {len(category_memories)} '{category}' memories into 1.")
        return (
            f"Summarized {len(category_memories)} memories into one. "
            f"Summary: {summary}"
        )
    
    def list_all(self) -> str:
        """
        Return all stored memories grouped by category.
        Useful for debugging and the dashboard later.
        """

        if self.collection.count() == 0:
            return "No memories stored."
        
        all_results = self.collection.get()

        # Group by category
        grouped = {}
        for doc, meta in zip(all_results["documents"], all_results["metadatas"]):
            category = meta.get("category", "general")
            timestamp = meta.get("timestamp", "")[:10] # just the date part

            if category not in grouped:
                grouped[category] = []
            grouped[category].append(f"  [{timestamp}] {doc}")

        # Format into readable output
        lines = []
        for category, memories in grouped.items():
            lines.append(f"{category.upper()}:")
            lines.extend(memories)
            lines.append("")

        return "\n".join(lines)
        
    def count(self) -> int:
        """
        Returns total number of stored memories.
        """
        return self.collection.count()