"""Command-line interface for ResuMate."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console

from .ocr import DeepSeekOCR
from .parsers import parse_file

console = Console()


@click.group()
def cli() -> None:
    """ResuMate — extract text from resumes (images, PDF, DOC, DOCX, RTF, TXT)."""


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Wrap output as JSON: {path, text}.")
@click.option(
    "--mode",
    type=click.Choice(["tiny", "small", "base", "large", "gundam"]),
    default="gundam",
    show_default=True,
    help="DeepSeek-OCR resolution preset. 'gundam' = best for dense docs; "
    "'base' for simple clean pages; 'tiny' is only for large-font inputs.",
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Ignore the server-side result cache for this call.",
)
def parse(path: Path, as_json: bool, mode: str, no_cache: bool) -> None:
    """Extract text from a single resume file."""
    ocr = DeepSeekOCR(mode=mode, use_cache=not no_cache)
    with console.status(f"[bold cyan]Reading {path.name}..."):
        text = parse_file(path, ocr)

    if as_json:
        click.echo(json.dumps({"path": str(path), "text": text}, ensure_ascii=False, indent=2))
    else:
        click.echo(text)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
