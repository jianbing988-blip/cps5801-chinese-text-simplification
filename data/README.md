# Data layout

From the repository root, run python scripts/fetch_assets.py --data-only to download the official MCTS snapshot into data/raw/mcts/. The file mcts_checksums.sha256 records all 14 required digests.

Run python development/src/mcts_preprocess.py --output-dir data/processed/mcts_20261014 to create development.jsonl and test.jsonl. Each record includes five aligned references. Follow the [root README](../README.md) for the model and evaluation workflow.
