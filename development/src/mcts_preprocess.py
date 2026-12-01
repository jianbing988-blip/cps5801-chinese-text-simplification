"""Lossless MCTS packaging and structural audit. No model or metric dependencies."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata


VERSION = "1.0.3"


class IntegrityError(ValueError):
    """Stop preprocessing rather than silently repair unexpected input."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise IntegrityError(f"Path is outside the project: {relative}")
    return target


def verify_manifest(root, manifest, scope=None):
    entries = {}
    for line in Path(manifest).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise IntegrityError("Invalid checksum manifest entry")
        expected, relative = fields
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise IntegrityError("Invalid SHA-256 digest")
        if relative in entries:
            raise IntegrityError(f"Duplicate manifest path: {relative}")
        target = inside(root, relative)
        if scope is not None and not target.is_relative_to(Path(scope).resolve()):
            continue  # Optional datasets are not inputs to this MCTS-only run.
        actual = sha256(target)
        if actual != expected:
            raise IntegrityError(f"Checksum mismatch: {relative}")
        entries[relative] = actual
    if not entries:
        raise IntegrityError("Checksum manifest is empty")
    return entries


def read_lines(path):
    """Remove only physical LF/CRLF delimiters; preserve all sentence characters."""
    text = Path(path).read_bytes().decode("utf-8", errors="strict")
    pieces = text.split("\n")
    ends_with_lf = text.endswith("\n")
    if ends_with_lf:
        pieces.pop()  # A final line terminator is not an extra empty record.
    lines = []
    for i, piece in enumerate(pieces):
        terminated = i < len(pieces) - 1 or ends_with_lf
        if terminated and piece.endswith("\r"):
            piece = piece[:-1]  # Only the CR belonging to CRLF.
        if not piece.strip():
            raise IntegrityError(f"Empty/whitespace-only record: {Path(path).name}:{i + 1}")
        lines.append(piece)
    return lines


def audit_text(lines):
    unusual = []
    for line_no, text in enumerate(lines, 1):
        codes = sorted({f"U+{ord(c):04X}" for c in text
                        if unicodedata.category(c) in {"Cc", "Cf", "Zl", "Zp"}})
        if codes:
            unusual.append({"line": line_no, "codepoints": codes})
    counts = Counter(lines)
    return {
        "rows": len(lines),
        "empty_rows": 0,
        "edge_whitespace_rows": sum(s != s.strip() for s in lines),
        "unusual_character_rows": unusual,
        "duplicate_extra_rows": sum(n - 1 for n in counts.values()),
        "character_length_min": min(map(len, lines)),
        "character_length_max": max(map(len, lines)),
        "character_length_mean": round(sum(map(len, lines)) / len(lines), 3),
    }


def load_split(raw_dir, split, expected_count, reference_count):
    names = [f"mcts.{split}.orig"] + [f"mcts.{split}.simp.{i}" for i in range(reference_count)]
    columns = {name: read_lines(Path(raw_dir) / name) for name in names}
    if any(len(values) != expected_count for values in columns.values()):
        counts = {name: len(values) for name, values in columns.items()}
        raise IntegrityError(f"Unexpected row count/alignment in {split}: {counts}")
    records = []
    for index, source in enumerate(columns[names[0]]):
        records.append({
            "id": f"mcts.{split}.{index + 1:04d}",
            "split": split,
            "source_line": index + 1,
            "source": source,
            "references": [columns[name][index] for name in names[1:]],
            "source_file": names[0],
            "reference_files": names[1:],
        })
    return records, {name: audit_text(values) for name, values in columns.items()}


def validate_roundtrip(path, expected_records):
    with Path(path).open(encoding="utf-8") as handle:
        restored = [json.loads(line) for line in handle]
    if restored != expected_records:
        raise IntegrityError(f"JSONL round-trip mismatch: {path}")
    if len({r["id"] for r in restored}) != len(restored):
        raise IntegrityError("Duplicate record identifiers")


def write_new(path, text):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def make_report(config, summary, run_metadata=None):
    sizes = summary["split_counts"]
    file_audits = summary["file_audits"]
    whitespace = sum(v["edge_whitespace_rows"] for v in file_audits.values())
    unusual = sum(len(v["unusual_character_rows"]) for v in file_audits.values())
    recorded_version = (run_metadata or {}).get("schema_version", VERSION)
    english = f"""# MCTS Preprocessing Report

Stage: Data ingestion and lossless packaging. This report describes data preparation; model experiments have not started.

## Audit Results

| Check | Result |
| --- | --- |
| Development sources | {sizes['dev']} |
| Test sources | {sizes['test']} |
| Aligned human references per source | {config['references_per_source']} |
| MCTS raw files verified against the SHA-256 manifest | {summary['raw_files_verified']} |
| Empty or whitespace-only records | 0 |
| Source and reference text unchanged after JSONL round-trip | Yes |
| Extra duplicate source records within the development split | {summary['source_duplicate_extra_rows']['dev']} |
| Extra duplicate source records within the test split | {summary['source_duplicate_extra_rows']['test']} |
| Distinct source texts appearing in both splits | {summary['cross_split_exact_source_overlap']} |
| Records with leading or trailing whitespace | {whitespace} |
| Records with control, format, or Unicode line/paragraph separator characters | {unusual} |

## Processing Rules and Scope

- Each source is aligned with five human references using the original line numbers.
- Only physical LF/CRLF line delimiters are removed; sentence content and Unicode representation are preserved.
- Numbers, dates, entities, punctuation, and Chinese script are unchanged; records are not deduplicated or re-split.
- Duplicates and unusual characters are reported without automatic repair; empty records stop the pipeline.
- Stable IDs and original line numbers support traceability.
- Test data is used only for structural auditing and format conversion, not generation, prompt tuning, or scoring.
- Resource verification is restricted to MCTS and does not establish the integrity of other datasets.
- The preview shows the first {config['preview_dev_rows']} development records; references come from the official dataset, not model generation.
- Character length counts Unicode code points, including punctuation and spaces; it is not a token count or readability score.
- File integrity and round-trip consistency do not establish that the references have passed manual semantic assessment.

## Sources and Reproducibility

- Official author repository: {config['repository']}
- Dataset paper: {config['paper']}
- Dataset snapshot commit: {config['snapshot_commit']}
- Preprocessing version recorded for this run: {recorded_version}
- Current report generator version: {VERSION}
- The actual implementation, configuration, input/output SHA-256 hashes, and environment for each run are recorded in the run-metadata file named “preprocessing_metadata.json”.
- Each run uses a separate directory and does not overwrite earlier results.

## Project Progress Summary

Lossless preprocessing of the official MCTS dataset is complete, preserving {sizes['dev']} development sources and {sizes['test']} test sources, each aligned with {config['references_per_source']} human references.
The pipeline verifies raw-file checksums and row alignment, checks empty records, reports duplicates and unusual characters, and exports JSONL records with stable IDs and original line numbers.
A read-back check confirms that all source and reference texts are unchanged. This is data preparation; prompt development, model generation, experimental evaluation, and independent human annotation remain future work.
"""
    return english


def preprocess(project_root, config_path, output_dir):
    import platform
    import sys

    root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config.get("dataset") != "MCTS" or config.get("references_per_source") != 5
            or config.get("transformation") != "lossless_line_alignment_to_jsonl"
            or any(config.get(k) is not False for k in
                   ("semantic_normalization", "deduplication", "tokenization"))):
        raise IntegrityError("Only the declared lossless MCTS preprocessing is supported")
    output = Path(output_dir).resolve()
    derived = inside(root, "data/processed")
    if output == derived or not output.is_relative_to(derived):
        raise IntegrityError("Output must be a new subdirectory of derived data")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {output}")
    manifest = inside(root, config["checksum_manifest"])
    manifest_digest = sha256(manifest)
    raw = inside(root, config["raw_directory"])
    before = verify_manifest(root, manifest, scope=raw)
    records, audits = {}, {}
    for split in ("dev", "test"):
        records[split], split_audits = load_split(raw, split, config["expected_counts"][split], 5)
        audits.update(split_audits)
        for name in split_audits:
            relative = (raw / name).relative_to(root).as_posix()
            if relative not in before:
                raise IntegrityError(f"Input is missing from checksum manifest: {name}")
    summary = {
        "split_counts": {s: len(rows) for s, rows in records.items()},
        "file_audits": audits,
        "source_duplicate_extra_rows": {
            s: audits[f"mcts.{s}.orig"]["duplicate_extra_rows"] for s in records
        },
        "cross_split_exact_source_overlap": len(
            {r["source"] for r in records["dev"]} & {r["source"] for r in records["test"]}),
        "raw_files_verified": len(before),
    }
    output.mkdir(parents=True, exist_ok=False)
    output_hashes = {}
    for split, name in (("dev", "development.jsonl"), ("test", "test.jsonl")):
        path = output / name
        write_new(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records[split]))
        validate_roundtrip(path, records[split])
        output_hashes[name] = sha256(path)
    preview = ["# Development-set sample preview", "",
               "The first development samples with their official human references.", ""]
    for row in records["dev"][:config["preview_dev_rows"]]:
        preview += [f"## {row['id']} (original line {row['source_line']})", "", "Source:", row["source"], ""]
        for i, reference in enumerate(row["references"], 1):
            preview += [f"官方人工参考 {i}：{reference}", ""]
    preview += ["---", "", "# Development Sample Preview", "",
                "The first development records are shown. References are from the official dataset, not model outputs. The Chinese sentences are shown without translation.", ""]
    for row in records["dev"][:config["preview_dev_rows"]]:
        preview += [f"## {row['id']} (original source line {row['source_line']})", "", "Source sentence:", row["source"], ""]
        for i, reference in enumerate(row["references"], 1):
            preview += [f"Official human reference {i}: {reference}", ""]
    write_new(output / "development_preview.md", "\n".join(preview))
    write_new(output / "preprocessing_audit.md", make_report(config, summary))
    after = verify_manifest(root, manifest, scope=raw)
    if before != after or sha256(manifest) != manifest_digest:
        raise IntegrityError("Raw files or checksum manifest changed during preprocessing")
    metadata = {
        "schema_version": VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": config,
        "configuration_sha256": sha256(config_path),
        "implementation_sha256": sha256(Path(__file__)),
        "python_version": sys.version,
        "platform": platform.platform(),
        "raw_file_sha256": before,
        "raw_verification_scope": config["raw_directory"],
        "non_target_resources_verified": False,
        "checksum_manifest_sha256": manifest_digest,
        "output_sha256": output_hashes,
        "raw_unchanged": True,
        "roundtrip_text_unchanged": True,
        "model_loaded": False,
        "generation_performed": False,
        "metrics_computed": False,
        "test_data_usage": "structural_audit_and_lossless_conversion_only",
        "summary": summary,
    }
    write_new(output / "preprocessing_metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = args.config or args.project_root / "development/config/mcts_preprocessing.json"
    try:
        result = preprocess(args.project_root, config, args.output_dir)
    except (IntegrityError, OSError, UnicodeError, KeyError, json.JSONDecodeError) as error:
        parser.exit(1, f"Preprocessing stopped: {error}\n")
    print(json.dumps({"output_directory": str(args.output_dir.resolve()),
                      "split_counts": result["summary"]["split_counts"],
                      "raw_files_verified": result["summary"]["raw_files_verified"],
                      "raw_unchanged": result["raw_unchanged"],
                      "generation_performed": result["generation_performed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
