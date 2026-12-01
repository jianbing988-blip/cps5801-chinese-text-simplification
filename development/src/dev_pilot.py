"""Shared local inference for the MCTS pilot and approved final experiment."""
from __future__ import annotations

import hashlib
import html
import json
import os
import platform
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

VERSION = "0.5.0"
CONDITIONS = ("plain", "fact_aware")
DEV_STAGE = "development_pilot_not_formal_evaluation"
TEST_STAGE = "formal_test_evaluation"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path, text):
    """Write a managed text file atomically on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".writing_", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def project_path(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Path must stay inside the project")
    return target


def load_pilot(root, config_relative="development/config/development_pilot.json"):
    config = json.loads(project_path(root, config_relative).read_text(encoding="utf-8"))
    if config["split"] != "dev" or config["stage"] != DEV_STAGE:
        raise ValueError("Only a development pilot is supported")
    if config["selection"] != "first_n_in_original_order" or not 1 <= config["sample_count"] <= 20:
        raise ValueError("Use a small, fixed development prefix (1-20 rows)")
    return config, load_selected_sources(root, config)


def load_selected_sources(root, config):
    if set(config["prompts"]) != set(CONDITIONS):
        raise ValueError("Exactly two approved prompt conditions are required")
    if config["do_sample"] is not False or config["num_beams"] != 1:
        raise ValueError("This pilot uses greedy decoding")
    if config["quantization"] != "bfloat16_no_quantization" or config["cpu_threads"] != 1 or config["attention_implementation"] != "eager":
        raise ValueError("Use the verified BF16, single-thread, eager-attention pilot settings")
    if not 1 <= config["max_new_tokens"] <= 512 or not 1 <= config["max_input_tokens"] <= 4096:
        raise ValueError("Pilot token limits exceeded")
    split = config["split"]
    expected_name, expected_size = {"dev": ("development.jsonl", 366), "test": ("test.jsonl", 357)}[split]
    data_file = project_path(root, config["data_file"])
    if data_file.name != expected_name or sha256(data_file) != config["data_sha256"]:
        raise ValueError("MCTS split filename or data hash mismatch")
    rows = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines()]
    if len(rows) != expected_size:
        raise ValueError("Unexpected MCTS split size")
    for index, row in enumerate(rows, 1):
        if (row["split"], row["id"], row["source_line"], len(row["references"])) != (split, f"mcts.{split}.{index:04d}", index, 5):
            raise ValueError("MCTS split, source order, IDs, or reference count changed")
    return rows[:config["sample_count"]]


def build_messages(config, row, condition):
    if condition not in CONDITIONS or row["split"] != config["split"]:
        raise ValueError("Unsupported condition or split")
    return [
        {"role": "system", "content": config["system_prompt"]},
        {"role": "user", "content": config["prompts"][condition].format(source=row["source"])},
    ]


def start_run(root, config, rows, *, execution=None):
    root = Path(root).resolve()
    prefix = "formal_test_" if config["split"] == "test" else "development_pilot_"
    run_id = prefix + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    folder = root / "outputs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    selected = [{"id": r["id"], "split": r["split"], "source_line": r["source_line"], "source": r["source"]} for r in rows]
    metadata = {
        "version": VERSION, "stage": config["stage"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "selected_sources": selected, "code_sha256": sha256(__file__),
        "python": platform.python_version(), "status": "prepared", "generation_records": 0,
        "test_generation_performed": False, "formal_metrics_computed": False,
        "human_ratings_collected": False,
    }
    if execution is not None:
        metadata["execution"] = execution
    write_json(folder / "run_metadata.json", metadata)
    atomic_text(folder / "model_outputs.jsonl", "")
    return folder


class LocalRunner:
    def __init__(self, root, config):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this local pilot")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Native BF16 support is required")
        self.config, self.torch = config, torch
        torch.set_num_threads(config["cpu_threads"])
        model_dir = project_path(root, config["model_directory"])
        if sha256(model_dir / "model.safetensors") != config["weight_sha256"]:
            raise ValueError("Model-weight hash mismatch")
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        started = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation=config["attention_implementation"])
        self.model.eval()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        self.generation = GenerationConfig(
            max_new_tokens=config["max_new_tokens"], do_sample=False, num_beams=1,
            repetition_penalty=config["repetition_penalty"],
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id, use_cache=True,
        )
        self.runtime = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0), "quantization": config["quantization"], "dtype": str(self.model.dtype), "cpu_threads": torch.get_num_threads(), "attention_implementation": config["attention_implementation"], "load_seconds": round(self.load_seconds, 3), "device": str(self.model.device), "effective_generation_config": self.generation.to_dict()}
        class FiniteScoresOnly(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if not bool(torch.isfinite(scores).all().item()):
                    raise FloatingPointError("Non-finite generation scores detected; output was not accepted")
                return scores
        self.score_guard = FiniteScoresOnly()

    def generate(self, row, condition):
        messages = build_messages(self.config, row, condition)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = inputs["input_ids"].shape[-1]
        if length > self.config["max_input_tokens"]:
            raise ValueError("Input limit exceeded; no silent truncation")
        inputs = inputs.to(self.model.device)
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            result = self.model.generate(**inputs, generation_config=self.generation, logits_processor=[self.score_guard])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        generated = result[0, length:].tolist()
        eos_ids = self.generation.eos_token_id
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        stopped_eos = bool(generated and generated[-1] in eos_ids)
        raw = self.tokenizer.decode(generated, skip_special_tokens=True)
        output = raw.strip()
        return {
            "source_id": row["id"], "split": row["split"], "condition": condition,
            "source": row["source"], "messages": messages, "rendered_prompt": prompt,
            "raw_output": raw, "output": output,
            "input_tokens": length, "new_tokens_including_eos": len(generated),
            "elapsed_seconds": round(elapsed, 4), "stopped_at_eos": stopped_eos,
            "hit_token_limit": len(generated) >= self.config["max_new_tokens"] and not stopped_eos,
            "empty_output": not bool(output), "unchanged_source": output == row["source"],
            "source_characters": len(row["source"]), "output_characters": len(output),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def close(self):
        import gc
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def read_results(folder):
    return [json.loads(line) for line in (Path(folder) / "model_outputs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def run_batch(runner, folder, rows, conditions=CONDITIONS):
    folder = Path(folder)
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["code_sha256"] != sha256(__file__):
        raise ValueError("Core code changed; create a new run")
    if hasattr(runner, "config") and runner.config != metadata["config"]:
        raise ValueError("Pilot settings changed; create a new run")
    permitted = {row["id"]: row["source"] for row in metadata["selected_sources"]}
    for row in rows:
        if row["split"] != metadata["config"]["split"] or permitted.get(row["id"]) != row["source"]:
            raise ValueError("Input was not in the fixed source selection")
    results = read_results(folder)
    existing = {(r["source_id"], r["condition"]) for r in results}
    stable_runtime = lambda runtime: {key: value for key, value in runtime.items() if key != "load_seconds"}
    if "execution" in metadata and results and stable_runtime(metadata["runtime"]) != stable_runtime(runner.runtime):
        raise ValueError("Generation runtime changed; create a new run")
    metadata.update(status="running", runtime=runner.runtime)
    write_json(folder / "run_metadata.json", metadata)
    try:
        for row in rows:
            for condition in conditions:
                if condition not in CONDITIONS:
                    raise ValueError("Unsupported generation condition")
                if (row["id"], condition) in existing:
                    continue
                result = runner.generate(row, condition)
                results.append(result)
                existing.add((row["id"], condition))
                atomic_text(folder / "model_outputs.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
                metadata.update(generation_records=len(results), status="partial")
                if result.get("split") == "test":
                    metadata["test_generation_performed"] = True
                write_json(folder / "run_metadata.json", metadata)
                print(f"{row['id']} | {condition} | {result['elapsed_seconds']:.2f} s | {result['new_tokens_including_eos']} tokens", flush=True)
        complete = existing == {(r["id"], c) for r in metadata["selected_sources"] for c in CONDITIONS}
        metadata.update(status="complete" if complete else "partial", generation_records=len(results), output_sha256=sha256(folder / "model_outputs.jsonl"),
                        test_generation_performed=bool(results) and metadata["config"]["split"] == "test")
        write_json(folder / "run_metadata.json", metadata)
    except Exception as error:
        metadata.update(status="failed", error_type=type(error).__name__, error=str(error), generation_records=len(results))
        write_json(folder / "run_metadata.json", metadata)
        raise
    return results


def show_blocks(chinese_title, chinese_body, english_title, english_body):
    from IPython.display import HTML, display
    display(HTML(f'<section style="border-left:4px solid #315d7a;padding:6px 16px"><h3>{html.escape(chinese_title)}</h3><div>{chinese_body}</div><hr><h3>{html.escape(english_title)}</h3><div>{english_body}</div></section>'))


def comparison_table(results, chinese=True):
    labels = ["源句编号", "提示词", "原句", "模型原始简化输出", "耗时（秒）", "到达长度上限"] if chinese else ["Source ID", "Prompt", "Original source", "Raw simplified output", "Seconds", "Token limit reached"]
    rows = []
    for r in results:
        condition = {"plain": "普通", "fact_aware": "事实感知"}[r["condition"]] if chinese else r["condition"]
        values = [r["source_id"], condition, r["source"], r["output"], str(r["elapsed_seconds"]), str(r["hit_token_limit"])]
        rows.append('<tr>' + ''.join('<td style="border:1px solid #ddd;padding:8px;vertical-align:top">' + html.escape(v) + '</td>' for v in values) + '</tr>')
    return '<table style="text-align:left;width:100%;border-collapse:collapse"><thead><tr>' + ''.join('<th style="padding:8px;background:#edf2f6">' + html.escape(v) + '</th>' for v in labels) + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'


def write_preview(folder):
    folder = Path(folder)
    results = read_results(folder)
    count = len({r['source_id'] for r in results})
    note_cn = f"这是固定{count}句开发集的试跑，不是最终测试集评价。输出未人工修正；长度、耗时、原句复制与截断标记不能证明可读性或事实保留。首轮耗时包含预热影响。"
    note_en = f"This fixed {count}-source development pilot is not final test-set evaluation. Outputs are unedited. Length, time, source copying, and truncation flags do not establish readability or factual preservation. Initial timing includes warm-up effects."
    page = '<!doctype html><html><head><meta charset="utf-8"><title>开发集试跑预览</title><style>body{font:15px Arial,sans-serif;max-width:1200px;margin:24px auto;line-height:1.5}td{overflow-wrap:anywhere}hr{margin:32px 0}</style></head><body>'
    page += '<h1>开发集试跑：实际输出</h1><p>' + note_cn + '</p>' + comparison_table(results, True)
    page += '<hr><h1>Development pilot: actual outputs</h1><p>' + note_en + '</p>' + comparison_table(results, False) + '</body></html>'
    atomic_text(folder / "development_preview.html", page)
    return folder / "development_preview.html"
