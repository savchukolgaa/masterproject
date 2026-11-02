"""Simple benchmark: send one prompt to llama3.2:3b via Ollama and report speed."""

import time

import ollama

MODEL = "llama3.2:3b"
PROMPT = "Explain in a few sentences what machine learning is."


def main() -> None:
    start = time.perf_counter()
    response = ollama.generate(model=MODEL, prompt=PROMPT)
    total_time = time.perf_counter() - start

    eval_count = response.eval_count or 0           # generated tokens
    eval_duration_s = (response.eval_duration or 0) / 1e9  # ns -> s
    tokens_per_sec = eval_count / eval_duration_s if eval_duration_s else 0.0

    print(f"Model:            {MODEL}")
    print(f"Total time:       {total_time:.2f} s")
    print(f"Tokens generated: {eval_count}")
    print(f"Tokens/second:    {tokens_per_sec:.2f}")


if __name__ == "__main__":
    main()
