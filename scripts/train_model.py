from __future__ import annotations

import argparse
from pathlib import Path

from neuralrig.config import TrainConfig
from neuralrig.training.pipeline import train_and_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena Two-Tower NeuralRig-Architect.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/latest"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--embedding-dim", type=int, default=32)
    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        embedding_dim=args.embedding_dim,
    )
    metrics = train_and_export(config)
    print("Training metrics:")
    for k, v in metrics.items():
        print(f"- {k}: {v:.4f}")


if __name__ == "__main__":
    main()
