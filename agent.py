import json
import os
import re
from typing import Any, Callable, Dict, List, Tuple

# If no llm provided, we default to using Ollama
from llama_index.llms.ollama import Ollama

# Import memory module for optional short-term memory usage
from mem_lib.short_term import ShortTermMem

from rich.console import Console
# from rich.rule import Rule
from rich.panel import Panel

console = Console()

def search_tool(query: str) -> str:
    """
    Example search tool that returns placeholder search results.

    Args:
        query: The search query string.

    Returns:
        A formatted string simulating search results.
    """
    return f"Search results for '{query}'"

# Default tool dictionary
default_tools = {"search_tool": search_tool}


class Agent:
    """
    A generic AI Agent that executes multi-turn Thought/Action loops
    with any LLM implementing `.complete(prompt)` and a set of tools.

    Supports verbose mode to print chain-of-thought (COT) details.
    """

    def __init__(
        self,
        tools: Dict[str, Callable[..., Any]] = None,
        prompt_path: str = "prompt/agent_temp.txt",
        llm: Any = None,
        model_name: str = None,
        model_timeout: float = 120.0,
        use_memory: bool = False,
        persona: str = None,
    ):
        """
        Initialize the Agent.

        Args:
            tools: Dict mapping tool names to callables. Defaults to default_tools.
            prompt_path: Path to the system prompt template containing {tool_desc} and {tool_names}.
            llm: An LLM instance supporting `.complete(prompt)->Response`.
            model_name: Ollama model name if creating a new client.
            model_timeout: Timeout for LLM requests in seconds.
            use_memory: Whether to load and include short-term memory in the conversation.
            persona: Optional system persona description to inject at the top of the prompt.
        """
        # Configure tools and persona
        self.tools = tools or default_tools
        self.tools["return_answer"] = self.return_answer
        self.use_memory = use_memory
        self.persona = persona

        # Load and populate prompt template
        try:
            raw = open(prompt_path, "r", encoding="utf-8").read()
        except FileNotFoundError:
            raise RuntimeError(f"Prompt file not found: {prompt_path}")
        # Prepend persona if provided
        if self.persona:
            raw = self.persona.strip() + "\n\n" + raw
        # Build tool description and names
        tool_desc = "\n".join(
            f"- **{name}**: {func.__doc__ or 'No description.'}" for name, func in self.tools.items()
        )
        tool_names = ", ".join(self.tools.keys())
        # Replace placeholders and store system prompt
        self.system_prompt = raw.replace("{tool_desc}", tool_desc).replace("{tool_names}", tool_names)

        # Initialize or use provided LLM
        if llm is not None:
            self.llm = llm
        else:
            self.llm = Ollama(
                model=model_name or os.getenv("CHAT_MODEL"),
                request_timeout=model_timeout,
            )

        # Initialize short-term memory layer if needed
        if self.use_memory:
            self.short_mem = ShortTermMem()

    @staticmethod
    def return_answer(answer: str) -> str:
        """
        Return the final answer to the user. This tool is used by the agent
        when it has completed all necessary tool invocations and is ready
        to provide the final output.

        Args:
            answer (str): The final answer to return to the user.

        Returns:
            str: The same answer string.
        """
        return answer

    def _parse_action(self, text: str) -> Tuple[str, dict]:
        """Parse the LLM response to extract the tool name and parameters.

        This method locates the first line starting with "Action:", determines which supported tool
        is referenced by checking membership in the available tool keys, and parses the JSON payload
        from the "Action Input:" line. Raises detailed errors if parsing fails.

        Args:
            text (str): The raw response text from the LLM.

        Returns:
            Tuple[str, dict]: A tuple containing the selected tool name and a dictionary of parameters.

        Raises:
            ValueError: If no "Action:" line is found.
            ValueError: If no valid tool name is detected.
            ValueError: If no "Action Input:" JSON is found.
            ValueError: If the JSON payload is invalid.
        """
        # Find the first line that begins with "Action:"
        action_line = None
        for line in text.splitlines():
            if line.startswith("Action:"):
                action_line = line
                break
        if action_line is None:
            raise ValueError("No 'Action:' line found in LLM response.")

        # Identify which tool is being requested by checking each key in self.tools
        tool_name = None
        for name in self.tools:
            if f"Action: {name}" in action_line:
                tool_name = name
                break
        if tool_name is None:
            raise ValueError(f"No valid tool name found in action line: '{action_line}'")

        # Extract the JSON payload from the "Action Input:" section
        m_input = re.search(r"Action Input:\s*(\{.*?\})", text, re.S)
        if m_input is None:
            raise ValueError("No 'Action Input:' JSON found in LLM response.")

        # Parse and return the parameters
        try:
            params = json.loads(m_input.group(1))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in Action Input: {e}\nRaw input: {m_input.group(1)}")

        return tool_name, params


    def run(self, user_query: str, verbose: bool = False, write_back: bool = False) -> str:
        """
        Execute the Thought/Action loop until an Answer is produced.

        Args:
            user_query: The user's input question or command.
            verbose: If True, print COT events.
            write_back: If True, save the user query and AI response to short-term memory.

        Returns:
            Final answer string from the agent.
        """
        # Setup initial dialogue context with optional short-term memory
        messages: List[str] = [self.system_prompt]

        if self.use_memory:
            short_history = self.short_mem.load()
            if short_history:
                short_str = self.short_mem.to_string(short_history)
                messages.append(f"Short-term memory:\n{short_str}")
                messages.append(f"User: {user_query}")
                messages.append("Thought: Based on the short-term memory above, can I directly answer the user's question without using any tool? Just answer Yes or No.")

                response = self.llm.complete("\n\n".join(messages))
                judge = response.text.strip().lower()
                if verbose:
                    console.print("[bold green] Memory sufficiency check:[/bold green] " + judge)
                if judge.startswith("yes"):
                    messages.append("Thought: I can answer without using any more tools.")
                    messages.append("Action: return_answer")
                    messages.append("Action Input: {\"answer\": \"" + short_str.replace("\n", " ").strip() + "\"}")
                    return short_str

                # Clear and continue if not sufficient
                messages = [self.system_prompt, f"Short-term memory:\n{short_str}", f"User: {user_query}"]
        """
        if self.use_memory:
            short_history = self.short_mem.load()
            if short_history:
                short_str = self.short_mem.to_string(short_history)
                messages.append(f"Short-term memory:\n{short_str}")
        # Append user query
        messages.append(f"User: {user_query}")
        """
        iteration = 1
        while True:
            # Get LLM reply
            prompt_text = "\n\n".join(messages)
            response = self.llm.complete(prompt_text)
            reply = response.text.strip()

            # Verbose: iteration header
            if verbose:
                console.rule("[dim]Raw LLM output")
                console.print(reply, style="dim")

                console.rule(f"[bold yellow]Iteration {iteration}[/bold yellow]")
                for line in reply.splitlines():
                    if any(line.startswith(prefix) for prefix in ("Thought:", "Action:", "Action Input:")):
                        console.print(line, style="cyan")


            # Handle tool invocation
            if "Action:" in reply:
                try:
                    tool_name, params = self._parse_action(reply)
                    if verbose:
                        console.print(f"[bold green]Parsed Action:[/bold green] {tool_name}, Params: {params}")

                    if tool_name not in self.tools:
                        raise ValueError(f"Unknown tool: {tool_name}")
                    result = self.tools[tool_name](**params)

                    if tool_name == "return_answer":
                        if verbose:
                            console.print(Panel.fit(result, title="Final Answer (via return_answer)", style="bold green"))
                        if write_back and self.use_memory:
                            self.short_mem.add_to_queue(user_query, result, verbose=False)
                        return result
                    
                    observation = f"Observation: Retrieved memory result:\n{result}\nMemory found. This should be sufficient. Now use this to answer the user's question."
                    if verbose:
                        console.print(Panel.fit(result, title="Tool Result", style="bold white"))
                        console.print(Panel.fit(observation, title="Observation", style="blue"))

                except Exception as e:
                    observation = f"Observation: Error: {e}"
                    if verbose and "Error" in observation:
                        console.print(Panel(observation, title="Error", style="red"))

                messages.append(reply)
                messages.append(observation)
                messages.append("Reminder: If this observation gives you the needed memory, move on to produce an Answer.")
                iteration += 1
                continue

            # Final Answer
            if "Answer:" in reply:
                answer = reply.split("Answer:", 1)[1].strip()
                if verbose:
                    console.print(Panel.fit(answer, title="Final Answer", style="bold green"))

                # Write back to short-term memory if enabled
                if write_back and self.use_memory:
                    self.short_mem.add_to_queue(user_query, answer, verbose=False)
                    if verbose:
                        console.print(
                            f"[bold magenta]Wrote to memory[/bold magenta] → [blue]User:[/blue] {user_query} | [green]AI:[/green] {answer}"
                        )

                return answer

            # Fallback
            if verbose:
                console.print("[yellow] LLM response did not contain 'Answer:' or 'Action:', returning raw text.[/yellow]")
            return reply
