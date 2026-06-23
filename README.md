# rag-on-the-fly-cli

Index a directory of markdown and ask questions against it. Embeddings and chat go through [Ollama](https://ollama.com); vectors live in a local SQLite file so re-indexing skips unchanged files.

No LangChain, no vector DB — just enough to grep your notes with semantics.

## Requirements

- Python 3.10+
- Ollama running locally with `nomic-embed-text` and a chat model (defaults to `llama3.2`)

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Usage

```bash
# index ./docs
rag-cli index ./docs

# ask something
rag-cli ask "How do we handle auth tokens?"

# poke ollama
rag-cli status
```

Options: `--ollama-url`, `--embed-model`, `--chat-model`, `--db` (default `.rag_cache/index.db`).

## How it works

1. Walk the tree, chunk `.md`/`.txt` (~800 chars, 120 overlap).
2. Hash each file; skip if unchanged since last index.
3. Embed chunks via Ollama `/api/embeddings`.
4. On `ask`, embed the question, cosine-sim against SQLite, top-k to the chat model.

## Limitations

- Brute-force similarity scan — fine for a few thousand chunks, not millions.
- Only markdown-ish text files; PDFs are out of scope.
- Retrieval quality depends entirely on your Ollama models.
- First index on a large repo will be slow (embedding is the bottleneck).

## Tests

```bash
pytest
```

MIT license.
