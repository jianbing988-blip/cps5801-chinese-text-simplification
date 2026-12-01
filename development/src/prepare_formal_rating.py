"""Pair the completed formal run with its frozen sample and human-confirmed facts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import dev_evaluation as evaluation
import dev_pilot as pilot
from human_rating_ui import rating_page
from run_experiment import load_request


def prepare(root, run_path, freeze_dir, source_review_dir, confirmed_path=None):
    root = Path(root).resolve()
    run = pilot.project_path(root, run_path)
    frozen = pilot.project_path(root, freeze_dir)
    review_dir = pilot.project_path(root, source_review_dir)
    freeze_path = frozen/'freeze_record.json'
    read = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
    freeze = read(freeze_path)
    config, samples, freeze_sha = load_request(root, frozen/'test_config.json', freeze_path)
    meta = read(run/'run_metadata.json')
    if (meta['status'] != 'complete' or not meta['formal_metrics_computed']
            or meta['execution']['freeze_sha256'] != freeze_sha
            or meta['config'] != config or meta['output_sha256'] != pilot.sha256(run/'model_outputs.jsonl')):
        raise ValueError('The formal run must be complete and match this freeze record')

    audit_path = pilot.project_path(root, freeze['audit_file'])
    if pilot.sha256(audit_path) != freeze['audit_sha256']:
        raise ValueError('Frozen audit manifest changed')
    audit = read(audit_path)
    source_only = read(review_dir/'source_fact_review.json')
    sources = source_only['sources']
    by_id = {row['id']: row['source'] for row in samples}
    content_sha = hashlib.sha256(json.dumps(sources, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if (source_only['inventory_schema'] != 'formal-source-facts-v1' or source_only['items']
            or content_sha != source_only['content_sha256']
            or [row['source_id'] for row in sources] != audit['A_source_ids']
            or any(row['source'] != by_id[row['source_id']] for row in sources)):
        raise ValueError('Source-review task does not match the frozen test record')

    approval = None
    if confirmed_path is not None:
        confirmed_path = Path(confirmed_path)
        approval = read(confirmed_path)
        facts = approval['facts']
        fact_sha = hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if (approval['schema'] != source_only['inventory_schema']
                or approval['bundle_id'] != source_only['bundle_id'] or approval['content_sha256'] != content_sha
                or approval['approved'] is not True or approval['confirmed_by'] != freeze['reviewed_by']
                or set(facts) != set(audit['A_source_ids']) or approval['facts_sha256'] != fact_sha
                or any(not units or len(set(units)) != len(units) or any(not u.strip() for u in units) for units in facts.values())):
            raise ValueError('Need the complete human-confirmed facts for this exact source-only task')

    package = root/'data/annotations'/run.name
    provenance_file = package/'rating_provenance.json'
    provenance = {'run':run.relative_to(root).as_posix(), 'freeze_sha256':freeze_sha,
                  'output_sha256':meta['output_sha256'], 'audit_sha256':freeze['audit_sha256'],
                  'source_review_sha256':content_sha}
    if package.exists():
        if read(provenance_file) != provenance:
            raise ValueError('Existing rating package has a different run or source-review task')
    else:
        drafts = {row['source_id']: row['facts'] for row in sources}
        evaluation.prepare_human_package(root, run, samples, drafts, audit_plan=audit)
        pilot.write_json(provenance_file, provenance)

    if approval is not None:
        bundle = read(package/'rating_bundle.json')
        final_inventory = dict(approval, schema='formal-facts-v1', bundle_id=bundle['bundle_id'],
                               content_sha256=bundle['content_sha256'], source_confirmation_sha256=pilot.sha256(confirmed_path))
        confirmed = package/'confirmed_inventory.json'
        if confirmed.exists() and read(confirmed) != final_inventory:
            raise ValueError('A different confirmed inventory is already in use')
        archive = package/'original_submissions'/confirmed_path.name
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            shutil.copyfile(confirmed_path, archive)
        if pilot.sha256(archive) != final_inventory['source_confirmation_sha256']:
            raise ValueError('Archived human confirmation differs from the original')
        pilot.write_json(confirmed, final_inventory)
        by_item = {item['item_id']:item for item in bundle['items']}
        public = {k:v for k,v in bundle.items() if k not in ('role_item_ids', 'paired_bootstrap')}
        for role in ('A', 'B'):
            visible = [by_item[item_id] for item_id in bundle['role_item_ids'][role]]
            role_bundle = dict(public, items=visible, confirmed_inventory=final_inventory)
            pilot.atomic_text(package/f'rating_{role}.html',rating_page(role_bundle, role))
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='Completed formal run path relative to project root')
    parser.add_argument('--freeze-dir', required=True, help='Frozen inputs directory relative to the project root')
    parser.add_argument('--source-review-dir', required=True, help='Source-review task directory relative to the project root')
    parser.add_argument('--confirmed', type=Path, help='Downloaded and human-confirmed source facts')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(prepare(root, args.run, args.freeze_dir, args.source_review_dir, args.confirmed))


if __name__ == '__main__':
    main()
