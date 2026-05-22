# test_apiv.py

# Test harness for Agent — Google GenAI (Gemini API) version
# Previously based on Ollama, now migrated to Google GenAI (Gemini)

import os
from dotenv import load_dotenv

from tools.cypher_search import cypher_search
from tools.src_search import src_search  # keep original import path/name

from agent_apiver import Agent  # use the Gemini-based Agent

# LLM (Google GenAI)
from llama_index.llms.google_genai import GoogleGenAI

load_dotenv()

# Google GenAI configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CHAT_MODEL = os.getenv("GOOGLE_CHAT_MODEL", "gemini-2.5-flash")
if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY not found. Please set it in your .env file.")

# Define the tools you want the Agent to use
tools = {"src_search": src_search}
# tools = {"inference_search": cypher_search}

# Create your own LLM (any client with .complete)
llm = GoogleGenAI(model=GOOGLE_CHAT_MODEL, api_key=GOOGLE_API_KEY, request_timeout=60.0)

# Initialize Agent with custom parameters
agent = Agent(
    tools=tools,
    prompt_path="prompt/agent_temp.txt",
    llm=llm,
    model_timeout=60.0,
    use_memory=True,
)

# Test the agent with a query that invokes memory
query = "Do you remember what we talked about Galadriel last time?"
answer = agent.run(query, verbose=True, write_back=True)

print("=" * 30)
print("Agent Answer:", answer)
