# main_apiver.py — Agent-driven (Google GenAI API version)
import os
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Google GenAI (used by Agent internally; here we only need it if you add extra LLM steps)
from llama_index.llms.google_genai import GoogleGenAI

# Imports & Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)

# Memory layers (APIVer)
from mem_lib.intermediate_term_apiver import IntermediateTermMem
from mem_lib import long_term_apiver as lt

# Agent (APIVer)
from agent_apiver import Agent

# Async memory worker & tasks
from mem_worker import BackgroundMemWorker, MemTask
from tasks_mem import summarize_task, promote_task

# Tools
from tools.src_search import src_search
from tools.cypher_search import cypher_search

tools = {
    "src_search": src_search,
    "cypher_search": cypher_search,
}

# Env / Clients
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY not found. Please set it in your .env file.")

# Neo4j (used in long-term conversion)
NEO4J_URL = os.getenv("NEO4J_URL")
NEO4J_USERNAME = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
driver = GraphDatabase.driver(NEO4J_URL, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

# Config
MEMORY_THRESHOLD = 2     # summarize to intermediate memory every N chats
KG_THRESHOLD = 10        # run DUF + convert to KG every N chats
SUMM_NUM = 5             # how many recent short-term items to summarize
POOL_SIZE = 5            # intermediate pool size
conversation_count = 0
STRICT_MEMORY = False      # if True, wait for must-finish tasks before next turn

PROMPT_FOLDER = "prompt"
AGENT_PROMPT_PATH = os.path.join(PROMPT_FOLDER, "agent_temp.txt")

# Build Agent (Google GenAI)
agent = Agent(
    tools=tools,                        # explicit tools
    prompt_path=AGENT_PROMPT_PATH,
    llm=None,                           # let Agent construct GoogleGenAI internally
    model_name=os.getenv("GOOGLE_CHAT_MODEL", "gemini-2.5-flash"),
    model_timeout=120.0,
    use_memory=True,                    # Agent will read/write mem_queue/short_term_mem.json
)

# For summarization / DUF / KG (IntermediateTermMem contains helpers and static loaders)
inter_mem = IntermediateTermMem()

# background worker to offload summarization/promote jobs
mem_worker = BackgroundMemWorker()
mem_worker.start()


def chat_once(user_message: str) -> str:
    """Send a user message to the Agent and return its final answer.

    This function forwards the user input to the Agent (Google GenAI API version).
    The Agent handles tool invocation, memory updates, and returns the final response.

    Args:
        user_message (str): The message entered by the user.

    Returns:
        str: The Agent's final response to the user input.
    """
    answer = agent.run(user_message, verbose=False, write_back=True)
    print(f"\n[User]: {user_message}")
    print(f"[AI]: {answer}\n")
    return answer


def maybe_enqueue_memory_jobs(conversation_count: int) -> None:
    """Enqueue memory jobs to the background worker based on thresholds.

    We do not block the main loop unless STRICT_MEMORY is True and a task
    is marked must_finish. This keeps the chat responsive while memory
    tasks run asynchronously.

    Args:
        conversation_count: The 1-based count of completed chat turns.
    """
    jobs = []

    # A) summarize short-term -> intermediate
    if conversation_count % MEMORY_THRESHOLD == 0:
        job = MemTask(
            name=f"summarize@{conversation_count}",
            fn=summarize_task(fetch_size=SUMM_NUM, pool_size=POOL_SIZE, verbose=False),
            must_finish=False,
        )
        mem_worker.submit(job)
        jobs.append(job)

    # B) promote intermediate -> KG (DUF)
    if conversation_count % KG_THRESHOLD == 0:
        job = MemTask(
            name=f"promote@{conversation_count}",
            fn=promote_task(punishment=1, verbose=False),
            must_finish=False,
        )
        mem_worker.submit(job)
        jobs.append(job)

    # In strict mode, wait for must-finish tasks
    if STRICT_MEMORY:
        for j in jobs:
            if j.must_finish:
                j.done.wait()
                if j.exc:
                    raise j.exc


def main():
    """Run the main chat loop with Google GenAI Agent & async memory pipeline.

    Flow:
        - (Optional) Clear memories.
        - Repeatedly read user input.
        - For each turn: Agent → console output.
        - After each turn: enqueue summarization & promotion jobs.
        - Type ``exit`` or ``quit`` to end.

    Side Effects:
        - Prints user and AI messages.
        - Updates short-/intermediate-/long-term memories asynchronously.
        - Closes the Neo4j driver connection upon exit.
    """
    global conversation_count

    clear = input("CLEAR MEMORY OR NOT? -> ")
    if clear.lower() in {"yes", "y"}:
        try:
            # Agent's ShortTermMem is managed internally; IntermediateTermMem handles its own store.
            from mem_lib.short_term import ShortTermMem
            ShortTermMem().clear()
            inter_mem.clear()
        except Exception as e:
            print(f"Clear memory warning: {e}")

    print("AI Chatbot (APIVer, Agent-driven, async memory) is ready! Type 'exit' to quit.\n")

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
        maybe_enqueue_memory_jobs(conversation_count)

    driver.close()


if __name__ == "__main__":
    main()
