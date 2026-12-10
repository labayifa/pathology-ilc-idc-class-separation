"""Per-model extraction provenance, stamped into every feature-bearing .pt
file. Written in response to a real incident this session: 58 patients'
phikon_v2/virchow2 features were extracted locally under transformers==4.57.6
while the rest of the pipeline is pinned to transformers==5.22.2 on the VM --
structurally valid (right shapes, no NaNs) but silently inconsistent, and
nothing in the saved file would have told us. This records exactly which
library versions and model revision produced each model's features, per
patient, per model, so that question is answerable by reading the file
instead of reconstructing it from memory.

Usage: call capture(model_name, revision=...) once per model right after
loading it, and stash the result under data["provenance"][model_name] in the
same torch.save(...) call that writes the features.
"""
from __future__ import annotations

import platform
from datetime import datetime, timezone

import torch


def capture(model_name: str, revision: str | None = None) -> dict:
    stamp = {
        "model_name": model_name,
        "revision": revision,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "torch_version": torch.__version__,
    }
    try:
        import timm
        stamp["timm_version"] = timm.__version__
    except ImportError:
        pass
    try:
        import transformers
        stamp["transformers_version"] = transformers.__version__
    except ImportError:
        pass
    try:
        import huggingface_hub
        stamp["huggingface_hub_version"] = huggingface_hub.__version__
    except ImportError:
        pass
    return stamp
