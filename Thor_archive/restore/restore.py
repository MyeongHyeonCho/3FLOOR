#!/usr/bin/env python3
"""Restore the archived Thor workspace into a dedicated directory and verify it."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE.parent / 'snapshot'
BC2 = Path('3FLOOR/gr00t-n17-thor-20261205/checkpoints')
PROCESSOR = Path('deeplearning_cse/final_project/checkpoints/cosmos_reason2_processor/config.json')


def data(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def inventory(groups):
    with gzip.open(HERE / 'inventory.tsv.gz', 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['group'] in groups:
                yield row


def destination(root, relative):
    path = root / relative
    if not path.parent.resolve().is_relative_to(root) or '..' in Path(relative).parts:
        raise ValueError(f'Invalid archive path {relative}')
    return path


def digest(path):
    if path.is_symlink():
        return hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(root, groups):
    count = 0
    for row in inventory(groups):
        path = destination(root, row['path'])
        if (path.is_symlink() != bool(row['link_target']) or
                path.lstat().st_size != int(row['bytes']) or digest(path) != row['sha256']):
            raise ValueError(f'Content mismatch at {path}')
        count += 1
    print(f'Verified {count:,} entries in {", ".join(sorted(groups))}', flush=True)


def copy_snapshot(root):
    verify(SNAPSHOT, {'snapshot'})
    for row in inventory({'snapshot'}):
        path = destination(root, row['path'])
        if path.is_symlink() or path.exists():
            if digest(path) != row['sha256'] or path.is_symlink() != bool(row['link_target']):
                raise ValueError(f'Existing file differs, leaving it in place: {path}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if row['link_target']:
            path.symlink_to(row['link_target'])
        else:
            shutil.copyfile(SNAPSHOT / row['path'], path)
            path.chmod(int(row['mode'], 8))
    for rel in ['3FLOOR/gr00t-n17-thor-20261205/fixtures', '3FLOOR/gr00t-n17-thor-20261205/results/robocasa_24']:
        destination(root, rel).mkdir(parents=True, exist_ok=True)


def git(path, *args, text=None):
    return subprocess.check_output(['git', '-C', str(path), *args], input=text, text=True).strip()


def checkout(root, spec):
    path = destination(root, spec['path'])
    revision = spec['revision']
    if path.is_symlink():
        raise ValueError(f'Unexpected symlink {path}')
    if path.exists() and any(path.iterdir()):
        if not (path / '.git').exists() or git(path, 'rev-parse', 'HEAD') != revision:
            raise ValueError(f'Non-empty source destination or revision mismatch: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Fetching {spec["path"]} at {revision[:12]}', flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / 'source'
        stage.mkdir()
        git(stage, 'init', '-q')
        git(stage, 'remote', 'add', 'origin', spec['repository'])
        git(stage, 'fetch', '-q', '--no-tags', '--depth=1', 'origin', revision)
        if 'sparse_patterns' in spec:
            git(stage, 'sparse-checkout', 'set', '--no-cone', '--stdin',
                text='\n'.join(spec['sparse_patterns']) + '\n')
        git(stage, 'checkout', '-q', '--detach', revision)
        if 'patch' in spec:
            git(stage, 'apply', str(destination(root, spec['patch'])))
            if digest(stage / spec['patched_file']) != spec['patched_sha256']:
                raise ValueError(f'Unexpected patch output in {path}')
        stage.rename(path)


def download(root, item, cached):
    import requests

    path = destination(root, item['path'])
    if path.is_symlink():
        raise ValueError(f'Unexpected symlink {path}')
    sha = item['sha256']
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if sha in cached:
            os.link(cached[sha], path)
            return
        headers = {}
        if item.get('hf_auth'):
            if not item['url'].startswith('https://huggingface.co/'):
                raise ValueError('Unexpected authentication host')
            token = os.environ.get('HF_TOKEN')
            if not token:
                token_path = Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface')) / 'token'
                if token_path.exists():
                    token = token_path.read_text().strip()
            if not token:
                raise RuntimeError('A Hugging Face login with Cosmos-Reason2-2B access is required')
            headers['Authorization'] = 'Bearer ' + token
        print('Downloading', item['path'], flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / 'payload'
            with requests.get(item['url'], headers=headers, stream=True, timeout=180) as response:
                response.raise_for_status()
                with staged.open('wb') as file:
                    for chunk in response.iter_content(4 << 20):
                        file.write(chunk)
            if staged.stat().st_size != item['bytes'] or digest(staged) != sha:
                raise ValueError(f'Download failed verification: {path}')
            os.link(staged, path)
    elif path.stat().st_size != item['bytes'] or digest(path) != sha:
        raise ValueError(f'Existing model differs: {path}')
    cached[sha] = path


def generate_runtime(root):
    checkpoint = root / BC2
    target = checkpoint / 'robocasa_24_runtime'
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir=checkpoint) as tmp:
        stage = Path(tmp) / 'runtime'
        subprocess.run([sys.executable, str(checkpoint / 'prepare_robocasa_runtime.py'),
                        '--source', str(checkpoint / 'robocasa_24'), '--destination', str(stage),
                        '--qwen-config', str(root / PROCESSOR)], check=True)
        # Keep the original path provenance, even when restoring to another home directory.
        shutil.copyfile(HERE / 'bc2-metadata/runtime_compatibility.json', stage / 'runtime_compatibility.json')
        stage.rename(target)


def link_assets(root, assets):
    count = 0
    for row in inventory({'asset-link'}):
        path = destination(root, row['path'])
        suffix = row['link_target'].split('/robocasa/models/assets/', 1)[1]
        target = assets / suffix
        if not target.exists():
            raise FileNotFoundError(target)
        if path.is_symlink() and path.resolve() == target.resolve():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)
        count += 1
    print(f'Created {count} simulator links')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, help='Dedicated workspace for restoration')
    parser.add_argument('--sources', action='store_true', help='Fetch pinned code and apply local patches')
    parser.add_argument('--models', action='store_true', help='Fetch verified model files and build the BC2 runtime')
    parser.add_argument('--assets', type=Path, help='Shared RoboCasa models/assets directory, after --sources')
    parser.add_argument('--verify-only', action='store_true', help='Read and check only the selected groups')
    args = parser.parse_args()
    if not args.target:
        if args.sources or args.models or args.assets:
            parser.error('Select --target for external dependencies')
        verify(SNAPSHOT, {'snapshot'})
        return
    root = args.target.resolve()
    if root == Path.home() or root == Path('/') or root.is_relative_to(HERE.parent):
        parser.error('Choose a dedicated directory outside the archive')
    groups = {'snapshot'}
    if args.sources:
        groups.add('source')
    if args.models:
        groups.update({'download', 'generated'})
    if not args.verify_only:
        root.mkdir(parents=True, exist_ok=True)
        copy_snapshot(root)
        if args.sources:
            for spec in data('sources.json'):
                checkout(root, spec)
        if args.models:
            cached = {}
            for model in data('models.json'):
                download(root, model, cached)
            generate_runtime(root)
        if args.assets:
            if not args.sources:
                parser.error('--assets requires --sources')
            link_assets(root, args.assets.resolve())
    verify(root, groups)


if __name__ == '__main__':
    main()
