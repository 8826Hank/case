# agent_apiver.py
#
# Agent for DKGF — Google GenAI (Gemini API) version
# Previously based on Ollama, now migrated to Google GenAI (Gemini)

import json
import os
import re
from typing import Any, Callable, Dict, List, Tuple

from dotenv import load_dotenv

# LLM (Google GenAI)
from llama_index.llms.google_genai import GoogleGenAI

# Import memory module for optional short-term memory usage
from mem_lib.short_term import ShortTermMem

from rich.console import Console
from rich.panel import Panel

console = Console()

# Load environment variables early (for default model/api key)
load_dotenv()


def search_tool(query: str) -> str:
    """
    Example search tool that returns placeholder search results.

    Args:
        query (str): The search query string.

    Returns:
        str: A formatted string simulating search results.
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
        tools: Dict[str, Callable[..., Any]] | None = None,
        prompt_path: str = "prompt/agent_temp.txt",
        llm: Any | None = None,
        model_name: str | None = None,
        model_timeout: float = 120.0,
        use_memory: bool = False,
        persona: str | None = None,
    ):
        """
        Initialize the Agent.

        Args:
            tools: Dict mapping tool names to callables. Defaults to default_tools.
            prompt_path: Path to the system prompt template containing {tool_desc} and {tool_names}.
            llm: An LLM instance supporting `.complete(prompt)->Response`.
            model_name: Google GenAI model name if creating a new client.
            model_timeout: Timeout for LLM requests in seconds.
            use_memory: Whether to load and include short-term memory in the conversation.
            persona: Optional system persona description to inject at the top of the prompt.
        """
        # Configure tools and persona
        self.tools: Dict[str, Callable[..., Any]] = tools or default_tools
        # Ensure a finalization tool exists
        self.tools["return_answer"] = self.return_answer
        self.use_memory = use_memory
        self.persona = persona

        # Load and populate prompt template
        try:
            raw = open(prompt_path, "r", encoding="utf-8").read()
        except FileNotFoundError as e:
            raise RuntimeError(f"Prompt file not found: {prompt_path}") from e

        # Prepend persona if provided
        if self.persona:
            raw = self.persona.strip() + "\n\n" + raw

        # Build tool description and names
        tool_desc = "\n".join(
            f"- **{name}**: {func.__doc__ or 'No description.'}"
            for name, func in self.tools.items()
        )
        tool_names = ", ".join(self.tools.keys())

        # Replace placeholders and store system prompt
        self.system_prompt = raw.replace("{tool_desc}", tool_desc).replace("{tool_names}", tool_names)

        # Initialize or use provided LLM
        if llm is not None:
            self.llm = llm
        else:
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                raise EnvironmentError("GOOGLE_API_KEY not found. Please set it in your .env file.")
            self.llm = GoogleGenAI(
                model=model_name or os.getenv("GOOGLE_CHAT_MODEL", "gemini-2.5-flash"),
                api_key=google_api_key,
                request_timeout=model_timeout,
            )

        # Initialize short-term memory layer if needed
        if self.use_memory:
            self.short_mem = ShortTermMem()

    # -----------------------------
    # Output sanitization utilities
    # -----------------------------
    @staticmethod
    def _strip_react_traces(text: str) -> str:
        """
        Remove internal ReAct traces and obvious memory dumps.

        This function filters lines starting with "Thought:", "Action:",
        "Action Input:", and "Observation:". It also detects long memory
        dumps (e.g., multiple "User:" / "AI:" / timestamps) and replaces
        them with a safe placeholder.

        Args:
            text (str): Raw LLM output.

        Returns:
            str: Cleaned output text for end users.
        """
        # Drop ReAct control lines
        cleaned_lines: List[str] = []
        for line in text.splitlines():
            if line.strip().startswith(("Thought:", "Action:", "Action Input:", "Observation:")):
                continue
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines).strip()

        # Detect suspicious memory-dump patterns
        hits = 0
        hits += len(re.findall(r"\bUser:\b", cleaned))
        hits += len(re.findall(r"\bAI:\b", cleaned))
        hits += len(re.findall(r"\[\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\]", cleaned))
        if hits >= 2 or len(cleaned) > 2000:
            return "（Internal logs were omitted.）"

        return cleaned

    @staticmethod
    def return_answer(answer: str) -> str:
        """
        Return the final answer to the user. This tool is used by the agent
        when it has completed all necessary tool invocations and is ready
        to provide the final output.

        Args:
            answer (str): The final answer to return to the user.

        Returns:
            str: Cleaned final answer string (without internal traces).
        """
        # Sanitize ReAct traces and memory-dump-like content
        return Agent._strip_react_traces(answer)

    # -----------------------------
    # Internal parsing helpers
    # -----------------------------
    def _parse_action(self, text: str) -> Tuple[str, dict]:
        """
        Parse the LLM response to extract the tool name and parameters.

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
            raise ValueError(f"Invalid JSON in Action Input: {e}\nRaw input: {m_input.group(1)}") from e

        return tool_name, params

    # -----------------------------
    # Main reasoning loop
    # -----------------------------
    def run(self, user_query: str, verbose: bool = False, write_back: bool = False) -> str:
        """
        Execute the Thought/Action loop until an Answer is produced.

        Args:
            user_query (str): The user's input question or command.
            verbose (bool): If True, print COT events.
            write_back (bool): If True, save the user query and AI response to short-term memory.

        Returns:
            str: Final answer string from the agent.
        """
        # Setup initial dialogue context with optional short-term memory
        messages: List[str] = [self.system_prompt]

        # If memory is enabled, load a stringified snapshot as context
        if self.use_memory:
            short_history = self.short_mem.load()
            if short_history:
                short_str = self.short_mem.to_string(short_history)
                messages.append(f"Short-term memory:\n{short_str}")
                messages.append(f"User: {user_query}")

                # Lightweight self-check: we *do not* early-return memory anymore.
                messages.append(
                    "Thought: Based on the short-term memory above, do not quote past logs or memory dumps. "
                    "Proceed to answer concisely. Just continue."
                )

                # Keep messages concise and reset the frame to avoid runaway prompts
                messages = [self.system_prompt, f"Short-term memory:\n{short_str}", f"User: {user_query}"]
        else:
            messages.append(f"User: {user_query}")

        iteration = 1
        while True:
            # Get LLM reply
            prompt_text = "\n\n".join(messages)
            response = self.llm.complete(prompt_text)
            reply = response.text.strip()

            # Verbose: show model output and parsed control lines
            if verbose:
                console.rule("[dim]Raw LLM output")
                console.print(reply, style="dim")

                console.rule(f"[bold yellow]Iteration {iteration}[/bold yellow]")
                for line in reply.splitlines():
                    if any(line.startswith(prefix) for prefix in ("Thought:", "Action:", "Action Input:")):
                        console.print(line, style="cyan")

            # Handle tool invocation branch
            if "Action:" in reply:
                try:
                    tool_name, params = self._parse_action(reply)
                    if verbose:
                        console.print(f"[bold green]Parsed Action:[/bold green] {tool_name}, Params: {params}")

                    if tool_name not in self.tools:
                        raise ValueError(f"Unknown tool: {tool_name}")

                    result = self.tools[tool_name](**params)

                    # If the agent decided to finish, sanitize and return
                    if tool_name == "return_answer":
                        final_text = result
                        if verbose:
                            console.print(Panel.fit(final_text, title="Final Answer (via return_answer)", style="bold green"))
                        if write_back and self.use_memory:
                            self.short_mem.add_to_queue(user_query, final_text, verbose=False)
                        return final_text

                    # Otherwise, continue the loop with an observation
                    observation = "Observation: Tool result received. Use it to answer the user now."
                    if verbose:
                        console.print(Panel.fit(str(result), title="Tool Result", style="bold white"))
                        console.print(Panel.fit(observation, title="Observation", style="blue"))

                except Exception as e:
                    observation = f"Observation: Error: {e}"
                    if verbose:
                        console.print(Panel(observation, title="Error", style="red"))

                # Append model reply and observation to continue ReAct loop
                messages.append(reply)
                messages.append(observation)
                messages.append("Reminder: Produce 'Answer:' when ready.")
                iteration += 1
                continue

            # Final Answer branch
            if "Answer:" in reply:
                answer = reply.split("Answer:", 1)[1].strip()
                # Sanitize before saving or returning
                answer = self._strip_react_traces(answer)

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

            # Fallback: if the model did not follow the schema, still sanitize
            cleaned = self._strip_react_traces(reply)
            if verbose:
                console.print("[yellow]LLM response did not contain 'Answer:' or 'Action:'. Returning sanitized text.[/yellow]")
            if write_back and self.use_memory:
                self.short_mem.add_to_queue(user_query, cleaned, verbose=False)
            return cleaned
