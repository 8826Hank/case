# main for DKGF

import os
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import PromptTemplate

# Adjust Python import path to ensure we can import from mem_lib
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)

# Import memory modules from mem_lib
from mem_lib.short_term import ShortTermMem  
from mem_lib.intermediate_term import IntermediateTermMem
from mem_lib import long_term as lt

# Import the Agent class
from agent import Agent
from tools.src_search import src_search
from tools.cypher_search import cypher_search

load_dotenv()  # Load environment variables

# Initialize the LLM (Ollama)
llm = Ollama(model=os.getenv("CHAT_MODEL"), request_timeout=120.0)
ollama_embedding = OllamaEmbedding(
    model_name="llama3.1",
    base_url="http://localhost:11434",
    ollama_additional_kwargs={"mirostat": 0}
)


# Constants / Config
QUEUE_SIZE = 10            # Maximum number of messages in short-term memory (30)
MEMORY_THRESHOLD = 2      # Generate intermediate summary every MEMORY_THRESHOLD messages (10)
KG_THRESHOLD = 10        # Convert to Knowledge Graph every KG_THRESHOLD messages (200)
SUMM_NUM = 5             # Number of recent messages used for summarization (15)
POOL_SIZE = 5            # Maximum pool size for intermediate memory (15)
conversation_count = 0
PROMPT_FOLDER = "prompt"
AGENT_PROMPT_PATH = os.path.join(PROMPT_FOLDER, "agent_temp.txt")
SUBFOLDER = "mem_queue"
STORE_PATH = os.path.join(SUBFOLDER, "intermediate_term_mem.json")

# Connect to neo4j database
NEO4J_URL = os.getenv("NEO4J_URL")
NEO4J_USERNAME = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
driver = GraphDatabase.driver(NEO4J_URL, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

# Build Agent
tools = {
    "src_search": src_search,
    "cypher_search" : cypher_search
}
agent = Agent(
    tools=tools,
    prompt_path=AGENT_PROMPT_PATH,
    llm=llm,
    model_timeout=120.0, 
    use_memory=True,
)

# For summarization / DUF / KG (IntermediateTermMem contains helpers and static loaders)
inter_mem = IntermediateTermMem()

def chat_once(user_message: str) -> str:
    """Send a user message to the Agent and return its final answer.

    This function forwards the user input to the Agent for processing.
    The Agent handles tool invocation, memory updates, and returns
    the final response.

    Args:
        user_message (str): The message entered by the user.

    Returns:
        str: The Agent's final response to the user input.
    """
    answer = agent.run(user_message, verbose=True, write_back=True)
    print(f"\n[User]: {user_message}")
    print(f"[AI]: {answer}\n")
    return answer

def postprocess_memory_pipeline():
    """Handle summarization, scoring, and promotion of memories.

    This function executes two major post-processing steps:
      1. Summarizes recent short-term memory items into intermediate-term memory
         every ``MEMORY_THRESHOLD`` turns.
      2. Applies the DUF function to select one intermediate memory for promotion
         to the knowledge graph every ``KG_THRESHOLD`` turns.

    Side Effects:
        - Updates intermediate-term memory with new summaries.
        - Converts selected memory into a Neo4j knowledge graph node.
        - Deletes the promoted memory from intermediate-term storage.
    """
    global conversation_count

    # 1) Summarize recent short-term conversations -> intermediate-term
    if conversation_count % MEMORY_THRESHOLD == 0:
        recent_convo = IntermediateTermMem.load_short_mem(fetch_size=SUMM_NUM)
        if recent_convo:
            summary_dict = inter_mem.scoring(recent_convo, verbose=False)
            inter_mem.save(summary_dict, pool_size=POOL_SIZE)

    # 2) DUF + Convert to KG (and delete that item from intermediate-term)
    if conversation_count % KG_THRESHOLD == 0:
        similarity_result = inter_mem.search_all_mems()
        if similarity_result:
            duf = inter_mem.DUF(similarity_results=similarity_result, punishment=1, verbose=True)
            idx = duf.index(max(duf))
            from mem_lib import long_term as lt
            lt.convert2graph(index=idx, verbose=True)
            inter_mem.delete(idx, verbose=True)

def main():
    """Run the main chat loop with memory management.

    This function starts the interactive chatbot loop. It allows the user to:
      - Optionally clear existing short-term and intermediate-term memories.
      - Continuously input messages to the Agent and receive responses.
      - Trigger memory summarization and promotion pipelines after each turn.
      - Exit the loop by typing ``exit`` or ``quit``.

    Side Effects:
        - Prints user and AI messages to the console.
        - Updates short-term, intermediate-term, and long-term memories.
        - Closes the Neo4j driver connection upon exit.
    """
    global conversation_count
    # Optional: clear memories on start
    clear = input("CLEAR MEMORY OR NOT? -> ")
    if clear.lower() in {"yes", "y"}:
        # Agent's ShortTermMem is internal; we can safely clear via the static loader path:
        # (IntermediateTermMem handles its own store file.)
        try:
            from mem_lib.short_term import ShortTermMem
            ShortTermMem().clear()
            inter_mem.clear()
        except Exception as e:
            print(f"Clear memory warning: {e}")

    print("Agent Chatbot is ready! Type 'exit' to quit.\n")

    while True:
        user_input = input("> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting the chat.")
            break
        if not user_input:
            continue

        print("=" * 30)
        _ = chat_once(user_input)

        conversation_count += 1
        postprocess_memory_pipeline()

    driver.close()

if __name__ == "__main__":
    main()