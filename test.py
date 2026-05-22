import os
from tools.cypher_search import cypher_search
from tools.src_search import src_search
from agent import Agent
from dotenv import load_dotenv

load_dotenv()


# Define the tools you want the Agent to use
tools = {"src_search": src_search}
# tools = {"inference_search": cypher_search}

# Create your own LLM (any client with .complete)
from llama_index.llms.ollama import Ollama
llm = Ollama(model=os.getenv("CHAT_MODEL"), request_timeout=60.0)

# Initialize Agent with custom parameters
agent = Agent(
    tools=tools,
    prompt_path="prompt/agent_temp.txt",
    llm=llm,
    model_timeout=60.0,
    use_memory=True
)

# Test the agent with a query that invokes the 'add' tool
query = 'Do you remember what we talked about Galadriel last time?'
answer = agent.run(query, verbose=True, write_back=True)
print("="*30)
print("Agent Answer:", answer)