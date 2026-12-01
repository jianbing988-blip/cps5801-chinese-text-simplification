"""Fetch the pinned upstream dataset and model into the release layout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT/'development/src'
sys.path.insert(0,str(CORE))
from dev_pilot import sha256


def fetch_data():
    cfg = json.loads((ROOT/'development/config/mcts_preprocessing.json').read_text(encoding='utf-8'))
    revision = 'blcuicall/mcts/'+cfg['snapshot_commit']+'/'
    curl = ['curl','--fail','--silent','--show-error','--location','--max-time','30']
    for line in (ROOT/cfg['checksum_manifest']).read_text(encoding='utf-8-sig').splitlines():
        expected,relative = line.split(maxsplit=1)
        target = ROOT/relative
        if target.exists():
            if sha256(target) != expected:
                raise ValueError(f'Checksum mismatch: {relative}')
            continue
        upstream = 'dataset/'+target.name if target.name.startswith('mcts.') else target.name
        data = subprocess.check_output(curl+['https://raw.githubusercontent.com/'+revision+upstream])
        if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
            pointer = dict(line.split(' ',1) for line in data.decode('ascii').splitlines())
            data = subprocess.check_output(curl+['https://media.githubusercontent.com/media/'+revision+upstream])
            if (pointer['oid'] != 'sha256:'+hashlib.sha256(data).hexdigest()
                    or int(pointer['size']) != len(data)):
                raise ValueError(f'Git LFS content mismatch for upstream {upstream}')
        if hashlib.sha256(data).hexdigest() != expected:
            # The recorded Windows snapshot used CRLF for files served as LF by GitHub.
            data = data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for upstream {upstream}')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    print('Verified MCTS snapshot checksums.')


def fetch_model():
    from huggingface_hub import snapshot_download
    cfg = json.loads((ROOT/'development/config/development_pilot.json').read_text(encoding='utf-8'))
    destination = ROOT/cfg['model_directory']
    assets = ['config.json','generation_config.json','merges.txt','model.safetensors',
              'tokenizer_config.json','tokenizer.json','vocab.json','LICENSE','README.md']
    snapshot_download(repo_id=cfg['model_id'],revision=cfg['model_revision'],local_dir=destination,
                      allow_patterns=assets,token=False)
    if sha256(destination/'model.safetensors') != cfg['weight_sha256']:
        raise ValueError('Weight checksum mismatch')
    print('Verified the pinned Qwen weight checksum.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-only',action='store_true',help='Fetch and verify MCTS without model weights')
    args = parser.parse_args()
    fetch_data()
    if not args.data_only:
        fetch_model()
