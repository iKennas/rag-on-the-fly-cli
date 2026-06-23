"""CLI entry point."""

from __future__ import annotations

from pathlib import Path

import click

from .ollama import OllamaClient
from .store import RagStore

DEFAULT_DB = Path(".rag_cache/index.db")


@click.group()
@click.option("--ollama-url", default="http://127.0.0.1:11434", show_default=True)
@click.option("--embed-model", default="nomic-embed-text", show_default=True)
@click.option("--chat-model", default="llama3.2", show_default=True)
@click.option("--db", "db_path", type=click.Path(), default=str(DEFAULT_DB))
@click.pass_context
def cli(ctx, ollama_url, embed_model, chat_model, db_path):
    ctx.ensure_object(dict)
    ctx.obj["ollama"] = OllamaClient(ollama_url)
    ctx.obj["embed_model"] = embed_model
    ctx.obj["chat_model"] = chat_model
    ctx.obj["db_path"] = Path(db_path)


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.pass_context
def index(ctx, directory):
    """Index markdown files under DIRECTORY."""
    ollama: OllamaClient = ctx.obj["ollama"]
    if not ollama.ping():
        raise click.ClickException("Ollama not reachable — is it running?")
    store = RagStore(ctx.obj["db_path"], ollama, ctx.obj["embed_model"])
    try:
        n = store.index_dir(Path(directory))
        click.echo(f"Indexed {n} changed file(s)")
    finally:
        store.close()


@cli.command()
@click.argument("question")
@click.option("-k", default=4, help="Number of chunks to retrieve")
@click.pass_context
def ask(ctx, question, k):
    """Ask a question against the indexed corpus."""
    ollama: OllamaClient = ctx.obj["ollama"]
    store = RagStore(ctx.obj["db_path"], ollama, ctx.obj["embed_model"])
    try:
        answer = store.ask(question, ctx.obj["chat_model"], k=k)
        click.echo(answer)
    finally:
        store.close()


@cli.command()
@click.pass_context
def status(ctx):
    """Check Ollama connectivity."""
    ok = ctx.obj["ollama"].ping()
    click.echo("ollama: ok" if ok else "ollama: unreachable")


if __name__ == "__main__":
    cli()
