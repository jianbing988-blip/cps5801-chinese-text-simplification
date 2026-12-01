# Formal test protocol

## Generation and automatic evaluation

Run the two frozen Chinese prompts in test_config.json on all 357 MCTS test sources in official order. Use the same Qwen2.5-1.5B-Instruct snapshot, BF16 precision, greedy decoding, input limit and generation limit for both prompts. Score the unchanged source as an automatic reference baseline. Score the 714 generated candidates against five aligned human references using character-level SARI and BLEU. Record output length, empty outputs and token-limit flags. Complete every pair before formal scoring.

The recorded run used an NVIDIA RTX 3060 Laptop GPU. The course-provided RTX A5000 is a compatible reproduction target. Run the development check on the intended hardware before the full test.

## Human audit and uncertainty

The original plan fixes 50 audit sources and the initial 25-source overlap. The raters used separate fixed display orders and one verified source-fact inventory. Rater A supplies the primary paired effect over the 50 fixed sources. Resample source pairs 10,000 times with seed 20261118 and report the 2.5th and 97.5th percentiles.

Rater B independently completed the initial 25 pairs and then the remaining 25 under the same rubric. The final analysis uses 100 audit candidates per rater with 121 source facts per prompt. Report each rater's results separately and compute agreement across the paired judgments.

## Release provenance

The English paths and documentation were prepared on December 1, 2026. The freeze record verifies these release files and records the original freeze date and source digests. The original prompt text, dataset bytes, model revision, decoding settings, audit samples and scoring formulas were checked against the archived experiment.
