"""Warm the persona boundary and measure its reuse on a different opening turn."""
import json
from pathlib import Path
import sys
import urllib.request


def warm(system, port):
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

    def probe(user):
        # One output token keeps Flare stepping at the system-message boundary.
        body = {"model": "bolt", "messages": [{"role": "system", "content": system},
                {"role": "user", "content": user}], "max_tokens": 1, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(endpoint, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    probe("Hello.")
    second = probe("What is your name?")
    details = second.get("usage", {}).get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    if not isinstance(cached, int) or cached < 1:
        raise RuntimeError("Bolt did not report a prefix-cache hit on a different opening turn")
    return cached


if __name__ == "__main__":
    count = warm(Path(sys.argv[1]).read_text(), int(sys.argv[2]))
    print(f"Bolt reused {count} prompt tokens on a different opening turn", flush=True)
