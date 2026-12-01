# Key-Fact Preservation in Chinese Text Simplification

This package reproduces a comparison of a plain prompt and a structured fact-aware prompt with Qwen2.5-1.5B-Instruct on MCTS. The unchanged source is an additional automatic reference baseline. The model is used for inference with pretrained weights. The full test contains 357 source sentences and 714 generated outputs. The preselected human audit covers 50 source sentences. Two independent raters evaluated both candidates for all 50 audit sources. Rater B completed the preselected 25-source overlap first and the remaining 25 sources in a supplementary round under the same rubric.

## Environment

The recorded test used Python 3.12.14, PyTorch 2.7.1+cu118, Transformers 4.57.6, BF16 on an NVIDIA GeForce RTX 3060 Laptop GPU with 6 GiB, and NVIDIA driver 546.30. Run these commands from the repository root, with Python 3.12 and `curl` on the path. Activate a clean virtual environment before installing. On Windows use `.venv\Scripts\Activate.ps1`. On POSIX use `source .venv/bin/activate`.

Create the environment with `python -m venv .venv`, then activate it as described above.

```sh
python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Use a CUDA GPU with native BF16 support, such as the course-provided RTX A5000. The RTX 3060 Laptop GPU above is the hardware used for the reported run. The local runner validates its weight checksum and runs generation offline after the files are available.

## Fetch and prepare data

```sh
python scripts/fetch_assets.py
python "development/src/mcts_preprocess.py" --output-dir "data/processed/mcts_20261014"
```

The fetcher uses the official MCTS revision `0cae0aa45381b738c00a18af68e2c36156382160` and the Qwen snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. It resolves Git LFS pointers and verifies each downloaded MCTS file against the included checksums. If GitHub serves a text file with LF, the fetcher accepts a CRLF conversion only when it matches the original Windows snapshot checksum. The expected derived sizes are 366 development and 357 test sources with five aligned references per source. Preprocessing verifies text alignment and refuses to overwrite an existing derived directory. `--data-only` fetches only the dataset. [MCTS paper and repository](https://aclanthology.org/2024.lrec-main.969/) · [Pinned Qwen snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [Hugging Face download documentation](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)

## Reproduce generation and automatic scoring

First run a five-sentence development check. For the full run use the frozen configuration and its reproduction record. The public freeze record verifies the English release files and records the original configuration and protocol digests. All configuration paths are relative to the package root.

```sh
python "development/src/run_experiment.py"
python "development/src/run_experiment.py" --config "docs/protocol/frozen_20261119/test_config.json" --freeze "docs/protocol/frozen_20261119/freeze_record.json"
```

Each run writes a unique directory under `outputs/` with generated JSONL, runtime metadata, automatic score JSON and a score plot. The run metadata contains the effective decoding settings and checksums. To score your saved test run again, add `--run "outputs/<your test run directory>" --score-only` to the formal command. This uses the same frozen record and implementation version. Character tokenization separates non-whitespace Unicode code points. SARI uses the adapted EASSE numerical functions with five references and deletion F1. BLEU uses SacreBLEU with `tokenize=none`. See `results/automatic_scores.json` for the actual scores and signature. The archive contains these aggregates. The commands above regenerate model text locally.

## Reproduce the human analysis

The [English–Chinese Jupyter notebook](notebooks/reproduce.ipynb) recomputes the human audit and displays the archived automatic scores. Use a Jupyter kernel for the Python environment described above. The commands below also work from a terminal.

```sh
python scripts/recompute_human.py
```

The anonymous rating file contains the MCTS source IDs, prompt condition, ordinal scores, ordered fact labels and an unsupported-addition flag for each output. The files contain no rater names, source text, candidate text, fact wording or free-text notes. The primary comparison uses A’s 50 sources. Agreement pairs the raters' labels on the same 50 sources and both outputs per source. Each rater evaluated 100 outputs and 121 source-fact units per prompt. The script reproduces the P/O/A counts, four ordinal means, Cohen’s κ, quadratically weighted κ and the 95% percentile interval. The paired bootstrap resamples whole source sentences 10,000 times under seed 20261118. The observed counts and intervals are in `results/human_scores.json`.

| Rater | Plain correct | Fact-aware correct | Change |
| --- | ---: | ---: | ---: |
| A (primary) | 44/121 (36.36%) | 33/121 (27.27%) | -9.09 percentage points |
| B | 51/121 (42.15%) | 43/121 (35.54%) | -6.61 percentage points |

The paired 95% percentile interval for A is [-18.32, 0.00] percentage points. The fact-label agreement is 203/242 (83.9%, Cohen's kappa 0.697). The frozen generation and automatic scores cover all 357 test sources. The plain and fact-aware SARI scores are 41.29 and 41.03, and BLEU is 68.86 and 67.69.

The two raters checked all 100 audit candidates independently. The interface concealed prompt conditions and both raters used one verified fact inventory. `human_rating_ui.py` supplies that interface and `prepare_formal_rating.py` binds a completed formal run to its frozen audit plan and confirmed facts. `formal_audit_results.py` imports the private submissions and verifies the local analysis. The public recomputation path uses the anonymous numerical inputs instead of those private submissions.

## Contents and attribution

- `development/src/` contains preprocessing, inference, scoring, forms and human-audit code. `development/config/` contains the data, development and human-sampling configurations.
- The released preprocessing script omits student identifiers in its report template. The data transformation and output checksums are the same.
- `docs/protocol/frozen_20261119/` contains the frozen test configuration, protocol, rubric and reproduction record.
- `results/` contains the representative automatic and human results, an experiment log and anonymous rating inputs. Source and model files are supplied upstream.
- See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and the EASSE license.

Generative AI assisted implementation, debugging, draft fact inventories and drafting/editing. The project owner verified the shared fact inventory against the source sentences. The two human raters independently supplied the reported ratings. The automated scores and agreement statistics are reproducible from the recorded inputs and code.

## License

The project code is released under [GNU GPL version 3](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for code attribution and upstream asset terms.
