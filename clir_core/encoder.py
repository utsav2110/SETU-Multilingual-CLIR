# This file provides a unified live query encoder for E5, BGE-M3, and Qwen retrieval models.
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import SYSTEMS, QUARANTINED


class EncoderError(RuntimeError):
    pass


class QueryEncoder:
    def __init__(self, system="S2_me5_base", device=None, adapter_path=None):
        if system in QUARANTINED:
            raise EncoderError("Excluded invalid cached embedding system")
        if system not in SYSTEMS or SYSTEMS[system]["type"] not in {
            "e5",
            "bge",
            "qwen",
        }:
            raise EncoderError(f"Unsupported live dense retriever: {system}")
        self.system = system
        self.cfg = SYSTEMS[system]
        self.device = device
        self.adapter_path = adapter_path
        self.model = None
        self.tokenizer = None
        self.torch = None

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        import torch

        self.torch = torch
        typ = self.cfg["type"]
        if typ == "bge":
            from FlagEmbedding import BGEM3FlagModel

            self.model = BGEM3FlagModel(
                self.cfg["hf_id"], use_fp16=torch.cuda.is_available()
            )
            return
        if typ == "qwen" and self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg["hf_id"],
            padding_side="left" if typ == "qwen" else "right",
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            self.cfg["hf_id"],
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()

    def encode(self, texts: list[str] | str, batch_size=16) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.cfg["dim"]), dtype=np.float32)
        self._load()
        typ = self.cfg["type"]
        if typ == "bge":
            out = self.model.encode(
                texts,
                batch_size=batch_size,
                max_length=64,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            arr = np.asarray(out["dense_vecs"], dtype=np.float32)
            return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
        import torch
        import torch.nn.functional as F

        prefix = (
            "query: "
            if typ == "e5"
            else "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
        )
        vecs = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = [prefix + str(t) for t in texts[start : start + batch_size]]
                tok = self.tokenizer(
                    batch,
                    max_length=64,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tok).last_hidden_state
                if typ == "qwen":
                    emb = hidden[:, -1]
                else:
                    mask = tok["attention_mask"].unsqueeze(-1)
                    emb = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                        min=1
                    )
                emb = F.normalize(emb.float(), p=2, dim=-1)
                vecs.append(emb.cpu().numpy().astype(np.float32))
        arr = np.concatenate(vecs)
        if arr.shape[1] != self.cfg["dim"]:
            raise EncoderError(
                f"wrong dimension {arr.shape[1]} expected {self.cfg['dim']}"
            )
        return arr
