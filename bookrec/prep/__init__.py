"""Expose the repository's preparation stages under ``bookrec.prep``."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2] / "prep"))
