"""Run or rescore a versioned MCTS experiment through a single entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import dev_evaluation as evaluation
import dev_pilot as pilot


DEFAULT_DEV_CONFIG = 'development/config/development_pilot.json'


def load_request(root, config_path, freeze_path=None):
    config_file = pilot.project_path(root, config_path)
    if freeze_path is None:
        config, samples = pilot.load_pilot(root, config_path)
        return config, samples, None

    freeze_file = pilot.project_path(root, freeze_path)
    approval = json.loads(freeze_file.read_text(encoding='utf-8'))
    protocol = pilot.project_path(root, approval['protocol_file'])
    if (approval['status'] != 'frozen'
            or not approval['reviewed_by'].strip() or not approval['frozen_at'].strip()
            or approval['config_sha256'] != pilot.sha256(config_file)
            or approval['protocol_sha256'] != pilot.sha256(protocol)):
        raise ValueError('Use the unchanged configuration and protocol reviewed before the test run')
    config = json.loads(config_file.read_text(encoding='utf-8'))
    if (config['stage'], config['split'], config['selection'], config['sample_count']) != (
            pilot.TEST_STAGE, 'test', 'all_in_original_order', 357):
        raise ValueError('A formal run must cover all 357 MCTS test sources in official order')
    return config, pilot.load_selected_sources(root, config), pilot.sha256(freeze_file)


def execute(root, config_path=DEFAULT_DEV_CONFIG, *, freeze_path=None, run=None, score_only=False):
    root = Path(root).resolve()
    config, samples, freeze_sha = load_request(root, config_path, freeze_path)
    sources = Path(__file__).resolve().parent
    execution = {'freeze_sha256': freeze_sha, 'code_sha256': {
        name: pilot.sha256(sources/name) for name in (
            'run_experiment.py', 'dev_pilot.py', 'dev_evaluation.py', 'third_party/easse_sari_numeric.py')
    }}
    if run is None:
        if score_only:
            raise ValueError('--score-only requires an existing --run')
        folder = pilot.start_run(root, config, samples, execution=execution)
    else:
        folder = pilot.project_path(root, run)
        meta = json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
        if meta['config'] != config or meta.get('execution') != execution:
            raise ValueError('The selected run uses a different configuration, protocol, or source version')

    print(f'Run: {folder}', flush=True)
    if not score_only:
        try:
            runner = pilot.LocalRunner(root, config)
        except (RuntimeError, OSError, ValueError) as error:
            meta = json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
            meta.update(status='failed' if meta['status'] != 'complete' else 'complete',
                        load_failure={'type': type(error).__name__, 'message': str(error)})
            pilot.write_json(folder/'run_metadata.json', meta)
            raise
        try:
            pilot.run_batch(runner, folder, samples)
        finally:
            runner.close()
    return folder, evaluation.evaluate(root, folder, samples, formal=freeze_sha is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--config', default=DEFAULT_DEV_CONFIG, help='Configuration path relative to --root')
    parser.add_argument('--freeze', help='Reviewed freeze record, required to use the formal test split')
    parser.add_argument('--run', help='Existing run path relative to --root, for continuation or rescoring')
    parser.add_argument('--score-only', action='store_true', help='Rescore saved outputs without loading the model')
    args = parser.parse_args()
    folder, result = execute(args.root, args.config, freeze_path=args.freeze, run=args.run, score_only=args.score_only)
    print(json.dumps({'run': str(folder), 'split': 'test' if result['formal_test_evaluated'] else 'dev',
                      'summary': result['summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
