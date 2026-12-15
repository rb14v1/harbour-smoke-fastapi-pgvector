import hashlib
import json
import os
import urllib.request


def embed(text):
    """(vector, embedder): Azure OpenAI when configured, else a deterministic 8-dim hash vector."""
    endpoint, key = os.environ.get("AZURE_OPENAI_ENDPOINT", ""), os.environ.get("AZURE_OPENAI_API_KEY", "")
    # shortcut: uses the first deployment whose name contains "embed"; set one in AZURE_OPENAI_DEPLOYMENTS
    models = [m for m in os.environ.get("AZURE_OPENAI_DEPLOYMENTS", "").split(",") if "embed" in m.lower()]
    if endpoint and key and key != "placeholder" and models:  # BUILD's smoke run sets "placeholder": no real call there
        url = f"{endpoint.rstrip('/')}/openai/deployments/{models[0].strip()}/embeddings?api-version=2024-02-01"
        req = urllib.request.Request(url, json.dumps({"input": text}).encode(), {"api-key": key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.load(resp)["data"][0]["embedding"], "azure_openai"
    return [b / 127.5 - 1 for b in hashlib.sha256(text.encode()).digest()[:8]], "fake"
