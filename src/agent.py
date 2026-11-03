"""Simple tool-calling agent on top of Ollama with two tools."""

import ast
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path

import ollama

MODEL = "llama3.2:3b"
MAX_STEPS = 5
OPTIONS = {"num_ctx": 2048, "num_predict": 256}
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer general-knowledge questions directly. "
    "Use the calculator tool for arithmetic. Use the search_documents tool for "
    "questions about the lab, its projects, team, cluster or budget. "
    "When you have the answer, reply with a short final answer."
)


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
    finished: bool = False         # produced a final answer within MAX_STEPS

    @property
    def tokens_per_s(self) -> float | None:
        return self.output_tokens / self.eval_duration_s if self.eval_duration_s else None


def run_agent(task: str) -> AgentResult:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    res = AgentResult()

    for _ in range(MAX_STEPS):
        resp = ollama.chat(model=MODEL, messages=messages,
                           tools=list(TOOLS.values()), options=OPTIONS)
        res.steps += 1
        res.input_tokens += resp.prompt_eval_count or 0
        res.output_tokens += resp.eval_count or 0
        res.load_duration_s += (resp.load_duration or 0) / 1e9
        res.eval_duration_s += (resp.eval_duration or 0) / 1e9
        messages.append(resp.message)

        if not resp.message.tool_calls:
            res.answer = resp.message.content or ""
            res.finished = True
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
