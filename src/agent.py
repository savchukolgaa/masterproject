"""Simple tool-calling agent on top of Ollama with two tools."""

import ast
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path

import ollama

MODEL = "granite4.1:3b"  # chosen in docs/model_selection.md
MAX_STEPS = 5
OPTIONS = {"num_ctx": 2048, "num_predict": 256}
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

SYSTEM_PROMPTS = {
    # Prompt used in steps 3-4.
    "default": (
        "You are a helpful assistant. Answer general-knowledge questions directly. "
        "Use the calculator tool for arithmetic. Use the search_documents tool for "
        "questions about the lab, its projects, team, cluster or budget. "
        "When you have the answer, reply with a short final answer."
    ),
    # Explicit rules against the failure modes seen with llama3.2:3b in step 3.
    "strong": (
        "You are a helpful assistant with two tools: calculator and search_documents.\n"
        "Rules:\n"
        "1. Do NOT use any tool for simple general-knowledge questions (for example "
        "geography, dates, common facts). Answer them directly from your own knowledge.\n"
        "2. Use calculator only for arithmetic. Use search_documents only for questions "
        "about the lab, its projects, team, cluster, budget or other lab facts.\n"
        "3. Call only ONE tool per turn, then wait for its result.\n"
        "4. For multi-step tasks, first call search_documents. After you receive the "
        "search result, call calculator with an expression built from the exact numbers "
        "in that search result. Never guess numbers you have not seen.\n"
        "5. When you have the answer, reply with a short final answer that includes the result."
    ),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["default"]


# ---------------------------------------------------------------- tools

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression.

    Args:
        expression: Arithmetic expression using numbers and + - * / ** %, e.g. "12 * 64"

    Returns:
        The numeric result as a string
    """
    try:
        result = _eval_node(ast.parse(str(expression), mode="eval").body)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return str(result)
    except Exception as e:  # report errors back to the model
        return f"Error: {e}"


def search_documents(query: str) -> str:
    """Search the lab's local documents by keywords.

    Args:
        query: Keywords to search for, e.g. "Aurora budget"

    Returns:
        Text of the most relevant documents
    """
    words = set(re.findall(r"\w+", str(query).lower())) - {"the", "of", "a", "is", "what", "how", "in"}
    scored = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8-sig").strip()
        score = sum(1 for w in re.findall(r"\w+", text.lower()) if w in words)
        if score:
            scored.append((score, path.name, text))
    if not scored:
        return "No matching documents found."
    scored.sort(reverse=True)
    return "\n\n".join(f"[{name}] {text}" for _, name, text in scored[:2])


TOOLS = {"calculator": calculator, "search_documents": search_documents}


# ---------------------------------------------------------------- agent loop

@dataclass
class AgentResult:
    answer: str = ""
    steps: int = 0                 # LLM calls
    tool_calls: int = 0
    tools_used: list[str] = field(default_factory=list)
    tool_call_log: list[dict] = field(default_factory=list)  # step, name, arguments, output
    input_tokens: int = 0          # sum of prompt_eval_count over steps
    output_tokens: int = 0         # sum of eval_count over steps
    load_duration_s: float = 0.0
    eval_duration_s: float = 0.0   # time spent generating output tokens
    prompt_eval_duration_s: float = 0.0  # time spent processing prompt tokens
    finished: bool = False         # produced a complete final answer within MAX_STEPS
    truncated: bool = False        # last response stopped at the num_predict limit

    @property
    def tokens_per_s(self) -> float | None:
        return self.output_tokens / self.eval_duration_s if self.eval_duration_s else None


def strip_thinking(text: str) -> str:
    """Drop reasoning that some models leak into the answer, ending with </think>."""
    return text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text


def run_agent(task: str, model: str = MODEL, prompt_variant: str = "default",
              think: bool | None = None, options: dict | None = None) -> AgentResult:
    """Run the agent loop.

    think: for reasoning models such as qwen3, False asks the model not to think.
    None leaves the model default (and is required for models without thinking).

    With Ollama 0.40.13 and qwen3:4b, think=False alone only moves the reasoning
    into the answer text, which then fills the 256-token limit before any tool
    call. Adding Qwen3's "/no_think" switch to the user message makes it call
    tools, although it still writes a short reasoning preamble. The switch is
    Qwen-specific, so it is added only for qwen models; other models get think=False
    through the API alone.
    """
    qwen_switch = think is False and model.startswith("qwen")
    user_content = task + " /no_think" if qwen_switch else task
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt_variant]},
        {"role": "user", "content": user_content},
    ]
    res = AgentResult()
    extra = {} if think is None else {"think": think}
    opts = {**OPTIONS, **(options or {})}

    for _ in range(MAX_STEPS):
        resp = ollama.chat(model=model, messages=messages,
                           tools=list(TOOLS.values()), options=opts, **extra)
        res.steps += 1
        res.input_tokens += resp.prompt_eval_count or 0
        res.output_tokens += resp.eval_count or 0
        res.load_duration_s += (resp.load_duration or 0) / 1e9
        res.eval_duration_s += (resp.eval_duration or 0) / 1e9
        res.prompt_eval_duration_s += (resp.prompt_eval_duration or 0) / 1e9
        messages.append(resp.message)

        if not resp.message.tool_calls:
            res.answer = strip_thinking(resp.message.content or "")
            # Hitting num_predict means the answer (or a tool call) was cut off.
            res.truncated = resp.done_reason == "length"
            res.finished = not res.truncated
            break

        for call in resp.message.tool_calls:
            name = call.function.name
            func = TOOLS.get(name)
            try:
                output = func(**call.function.arguments) if func else f"Error: unknown tool {name}"
            except TypeError as e:
                output = f"Error: bad arguments: {e}"
            res.tool_calls += 1
            res.tools_used.append(name)
            res.tool_call_log.append({
                "step": res.steps,
                "name": name,
                "arguments": dict(call.function.arguments),
                "output": output,
            })
            messages.append({"role": "tool", "content": output, "tool_name": name})

    return res
