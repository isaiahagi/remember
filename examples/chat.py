"""Terminal chat with persistent memory, using the Python API directly (no proxy).

    python examples/chat.py --model llama3.2:3b
    python examples/chat.py --model gemma3:4b      # different model, same memories

Works with Ollama by default; use --base-url lmstudio | llamacpp | http://host:port/v1 for others.
Type /memories to list what is stored, /forget <id> to delete one, /quit to exit.
"""
import argparse
import sys

from remember import LLMClient, LLMError, Memory

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--base-url", default="ollama")
ap.add_argument("--user", default="me", help="namespace; use one per person")
args = ap.parse_args()

llm = LLMClient(args.base_url)
mem = Memory(namespace=args.user, llm=llm, extract_model=args.model)   # ~/.remember/memory.db
history: list[dict] = []

while True:
    try:
        text = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not text:
        continue
    if text == "/quit":
        break
    if text == "/memories":
        for m in mem.list():
            print(f"  {m.id}  {m.content}")
        continue
    if text.startswith("/forget "):
        print("  deleted" if mem.delete(text.split(None, 1)[1]) else "  not found")
        continue

    # 1. recall: relevant memories go into the system prompt
    system = "You are a helpful assistant."
    block = mem.recall(text)
    if block:
        system += "\n\n" + block
    history.append({"role": "user", "content": text})
    try:
        reply = llm.chat([{"role": "system", "content": system}, *history[-12:]], args.model,
                         temperature=0.7, max_tokens=400)
    except LLMError as e:
        print(f"[model error] {e}", file=sys.stderr)
        history.pop()
        continue
    history.append({"role": "assistant", "content": reply})
    print(f"bot> {reply}")

    # 2. observe: store anything durable the user said
    for ev in mem.observe(text, source=args.model):
        print(f"  [memory {ev['action']}] {ev['memory']['content']}")
