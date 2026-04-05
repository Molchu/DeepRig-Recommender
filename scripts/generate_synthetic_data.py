from __future__ import annotations

import argparse
from pathlib import Path

from neuralrig.data.synthetic import SyntheticConfig, save_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera dataset sintético para NeuralRig-Architect.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--n-candidates", type=int, default=1400)
    parser.add_argument("--n-interactions", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SyntheticConfig(
        n_candidates=args.n_candidates,
        n_interactions=args.n_interactions,
        seed=args.seed,
    )
    candidates_path, interactions_path = save_synthetic_dataset(args.output_dir, cfg)
    print(f"Candidates: {candidates_path}")
    print(f"Interactions: {interactions_path}")


if __name__ == "__main__":
    main()
