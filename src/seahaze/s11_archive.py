"""Private full-vocabulary row archive for newly scored S11 results."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import torch

from seahaze.contrast import score_prefixes_independent
from seahaze.persistence import drop_page_cache


class RowArchive:
    def __init__(self, root: Path, base_id: str, *, verify: bool):
        digest = hashlib.sha256(base_id.encode("utf-8")).hexdigest()
        self.directory = root / digest
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.verify = verify
        self.contexts: list[str] = []
        self.maximum_difference = 0.0

    def save(self, name, texts, candidates, frame, scored, model, tokenizer):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in self.contexts:
            raise ValueError("invalid or repeated context name")
        if len(texts) != len(scored):
            raise ValueError("row and prompt variant counts differ")
        data = []
        for rows in scored:
            variants = []
            for candidate in candidates:
                tensor = rows.rows[candidate].detach().to(device="cpu", dtype=torch.float32).clone()
                targets = list(rows.targets[candidate])
                if tensor.ndim != 2 or tensor.shape[0] != len(targets) or not torch.isfinite(tensor).all():
                    raise ValueError("invalid full-vocabulary rows")
                variants.append({"log_softmax": tensor, "targets": targets})
            data.append(variants)
        path = self.directory / f"{name}.pt"
        with path.open("xb") as handle:
            os.chmod(path, 0o600)
            torch.save({"context": name, "variants": data}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        drop_page_cache(path)
        if self.verify:
            with path.open("rb") as handle:
                saved = torch.load(handle, map_location="cpu", weights_only=True)
            drop_page_cache(path)
            fresh = score_prefixes_independent(model, tokenizer, texts, candidates, frame, store_device="cpu")
            for variant_index, rows in enumerate(fresh):
                for candidate_index, candidate in enumerate(candidates):
                    stored = saved["variants"][variant_index][candidate_index]
                    tensor = rows.rows[candidate]
                    if stored["targets"] != rows.targets[candidate] or stored["log_softmax"].shape != tensor.shape:
                        raise ValueError("saved and fresh rows have different targets or shapes")
                    delta = float((stored["log_softmax"] - tensor).abs().max())
                    if not torch.isfinite(torch.tensor(delta)) or delta >= 1e-2:
                        raise ValueError(f"saved/fresh full-vocabulary self-check failed: {name}, delta={delta}")
                    self.maximum_difference = max(self.maximum_difference, delta)
        self.contexts.append(name)

    def metadata(self):
        return {"directory": self.directory.name, "contexts": self.contexts,
                "selfcheck3": "PASS" if self.verify else "NOT_SELECTED",
                "selfcheck3_max_abs": self.maximum_difference if self.verify else None}
