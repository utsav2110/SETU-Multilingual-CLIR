# This file defines project-wide language and retrieval-system settings and resolves artifact paths.
from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass

LANGS = {
    "hi": "Hindi",
    "en": "English",
    "gu": "Gujarati",
    "bn": "Bengali",
    "kn": "Kannada",
}
SYSTEMS = {
    "S0_bm25": {"type": "lexical"},
    "S1_me5_small": {
        "type": "e5",
        "hf_id": "intfloat/multilingual-e5-small",
        "dim": 384,
    },
    "S2_me5_base": {"type": "e5", "hf_id": "intfloat/multilingual-e5-base", "dim": 768},
    "S3_me5_large": {
        "type": "e5",
        "hf_id": "intfloat/multilingual-e5-large",
        "dim": 1024,
    },
    "S4_bgem3_dense": {"type": "bge", "hf_id": "BAAI/bge-m3", "dim": 1024},
    "S5_bgem3_sparse": {"type": "sparse"},
    "S7_qwen3_embedding": {
        "type": "qwen",
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "dim": 1024,
    },
}
QUARANTINED = set()


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data(self):
        return self.root / "artifacts" / "data"

    @property
    def queries(self):
        return self.data / "queries"

    @property
    def embeddings(self):
        return self.root / "artifacts" / "embeddings"

    @property
    def indexes(self):
        return self.root / "artifacts" / "indexes" / "faiss"

    @property
    def runs(self):
        return self.root / "artifacts" / "runs"

    @property
    def metrics(self):
        return self.root / "artifacts" / "metrics"

    @property
    def pool(self):
        return self.data / "pool_500k.tsv"

    @property
    def vector_path(self):
        return self.root / "artifacts" / "vector_db" / "qdrant_demo"

    @property
    def manifest(self):
        return self.root / "artifacts" / "vector_db" / "qdrant_demo.manifest.json"

    @property
    def report(self):
        return self.root / "artifacts" / "metrics" / "a1_completion"


def get_paths(root: str | Path | None = None) -> ProjectPaths:
    value = root or os.getenv("CLIR_PROJECT_ROOT")
    if value is None:
        drive_root = Path("/content/drive/MyDrive/clir-hindi")
        value = drive_root if drive_root.exists() else Path.cwd()
    return ProjectPaths(Path(value).expanduser().resolve())
