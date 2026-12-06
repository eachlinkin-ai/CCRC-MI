"""Combine disjoint base/architecture checkpoints without changing their contents."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

BASE_MODELS = ("DeepConvNet", "ShallowConvNet", "EEGNet", "FBCNet", "EEG-DG", "Sinc-EEGNet", "EEG-Inception", "TFOC-Net", "SCSN-MMD", "LMDA-Net", "EEGNeX")
ARCHITECTURE_MODELS = ("EEGConformer", "ATCNet", "EEG-ITNet", "AGTCNet", "EEG-TCNet", "STMambaNet", "MIRepNet")


def assemble(base: Path, architecture: Path, output: Path) -> int:
    sources = []
    for root, models in ((base, BASE_MODELS), (architecture, ARCHITECTURE_MODELS)):
        for model in models:
            for fold in range(1, 10):
                relative = Path("checkpoints") / model / f"fold_{fold}.pt"
                source = root / relative
                if not source.is_file():
                    raise FileNotFoundError(source)
                sources.append((source, relative))
    output.mkdir(parents=True, exist_ok=False)
    for source, relative in sources:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return len(sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--architecture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Copied {assemble(args.base, args.architecture, args.output)} checkpoints to {args.output}")
