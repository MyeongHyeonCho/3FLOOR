"""Package final RTX 5090 threshold records using the Python standard library."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


PAIRS = {'pi-libero': (10, 18), 'gr00t-libero': (4, 32)}
THRESHOLDS = ['0.98', '0.96', '0.94']
MAX_PART = 50 * 1024**2
PROFILE_HEADER = b'call,layer,branch,ref_step,step,cosine'
PROJECT_FILES = (
    'cosine_pilot.py', 'coco_style.py', 'robocasa24.json', 'cosine-pilot/pi05-libero/run.py',
    'groot/n16/environment.sh', 'groot/n16/execution.py', 'groot/n16/reuse.py',
    'groot/n16/simulation.py', 'groot/n16/sim_env.py', 'groot/n16/measure_latency.py',
)
RESULT_FILES = ('runner.py', 'runner-attached.py', 'time_5090.py', 'launch-5090.sh',
                'run-pair-5090.sh', 'orchestrate_5090.py', 'runbook.ko.md', 'plot_5090.py', 'audit_maps_5090.py')
ARCHIVED_SOURCES = ('thor/pi05_reuse_map.py', 'thor/sample_obs.pt', 'results/stage3/base10/episodes.jsonl')
GR_REV = 'ead52833afbbf4243f8cd5e7664f48a94de03b19'
GR_PATCH_PATH = 'gr00t/model/gr00t_n1d6/gr00t_n1d6.py'
ATTACHED_SHA = 'bd7ae0fa88e5af38936ee0414b8545145b5c05fea4c31aedcca5c0ed9aae5104'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(data):
    return {'bytes': len(data), 'sha256': sha(data)}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_checked_csv(data, header=None):
    first, newline, rest = data.partition(b'\n')
    if not newline or (header is not None and first.rstrip(b'\r') != header):
        raise ValueError('Missing CSV header or incompatible columns')
    # All raw profile columns contain numbers or a branch identifier on a single line.
    return rest.count(b'\n') + int(bool(rest) and not rest.endswith(b'\n'))


def load_plan(results):
    complete = json.loads((results/'plan.json').read_text())
    subset = {pair: complete[pair] for pair in PAIRS}
    for pair, jobs in subset.items():
        if jobs['thresholds'] != THRESHOLDS:
            raise ValueError(f'Unexpected threshold conditions for {pair}')
        for name, count in (('profile', 26), ('eval', 130)):
            ids = [job['id'] for job in jobs[name]]
            if len(ids) != count or len(set(ids)) != count or any(Path(s).name != s or not s for s in ids):
                raise ValueError(f'Unexpected episode plan for {pair}/{name}')
        if {j['id'] for j in jobs['profile']} & {j['id'] for j in jobs['eval']}:
            raise ValueError(f'Overlapping profile and evaluation episodes for {pair}')
    return subset


def episode(results, pair, job, condition, map_sha):
    is_profile = condition == 'dense-profile'
    folder = Path(pair, 'profile', job['id']) if is_profile else Path(pair, 'eval', condition)
    path = folder / ('episode.json' if is_profile else job['id'] + '.json')
    raw = (results/path).read_bytes()
    rec = json.loads(raw)
    if (rec['job'], rec['condition'], rec['map_sha256']) != (job, condition, map_sha):
        raise ValueError(f'Metadata mismatch in {path}')
    if rec['steps_native'] != PAIRS[pair][0] or rec['calls'] < 1 or '5090' not in rec['gpu']:
        raise ValueError(f'Unexpected hardware, native steps or calls in {path}')
    if not isinstance(rec['success'], bool) or not 0 < rec['steps_env'] <= job['cap']:
        raise ValueError(f'Invalid episode outcome in {path}')
    if not is_profile and len(rec['latency_ms']) != rec['calls']:
        raise ValueError(f'Missing latency samples in {path}')
    return path, raw, rec


def profile_members(results, pair, jobs):
    steps, layers = PAIRS[pair]
    for job in jobs:
        path, raw, rec = episode(results, pair, job, 'dense-profile', None)
        yield path, raw, {'records': 1, 'policy_calls': rec['calls']}
        path = path.parent/'samples.csv'
        data = (results/path).read_bytes()
        rows = read_checked_csv(data, PROFILE_HEADER)
        if rows != rec['calls'] * layers * 2 * math.comb(steps, 2):
            raise ValueError(f'Incomplete raw profile in {path}')
        yield path, data, {'rows': rows, 'policy_calls': rec['calls']}


def eval_members(results, pair, jobs, map_hashes):
    for condition, digest in map_hashes.items():
        for job in jobs:
            path, data, rec = episode(results, pair, job, condition, digest)
            yield path, data, {'records': 1, 'policy_calls': rec['calls']}


def archive(stage, pair, name, members, max_part=MAX_PART):
    rel = Path(pair, name + '.tar.gz')
    output = stage/rel
    output.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    with output.open('wb') as disk, gzip.GzipFile(fileobj=disk, mode='wb', filename='', mtime=0, compresslevel=6) as zipper:
        with tarfile.open(fileobj=zipper, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
            for path, data, extent in members:
                key = path.as_posix()
                if key in index or path.is_absolute() or '..' in path.parts:
                    raise ValueError(f'Duplicate or unsafe archive path {path}')
                info = tarfile.TarInfo(key)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))
                index[key] = {**metadata(data), **extent}
    size = output.stat().st_size
    digest = file_hash(output)
    parts = []
    if size > max_part:
        with output.open('rb') as src:
            while data := src.read(max_part):
                part = rel.with_name(rel.name + f'.part-{len(parts)+1:03}')
                (stage/part).write_bytes(data)
                parts.append({'path': part.as_posix(), **metadata(data)})
        output.unlink()
    else:
        parts.append({'path': rel.as_posix(), 'bytes': size, 'sha256': digest})
    return {'combined_path': rel.as_posix(), 'bytes': size, 'sha256': digest, 'parts': parts, 'members': index}


def copy_maps(results, stage, pair, jobs, profile):
    hashes = {'dense': None}
    members = profile['members']
    sources = []
    for job in jobs:
        row = members[f"{pair}/profile/{job['id']}/samples.csv"]
        sources.append({'episode': job['id'], 'calls': row['policy_calls'], 'csv_sha256': row['sha256']})
    for th in THRESHOLDS:
        condition = 'th' + th
        path = Path(pair, 'maps', condition + '.json')
        data = (results/path).read_bytes()
        obj = json.loads(data)
        if (obj['pair'], obj['threshold'], obj['profile_episodes']) != (pair, th, sources):
            raise ValueError(f'Map provenance does not match the archived profiles: {path}')
        target = stage/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[condition] = sha(data)
    return hashes


def copy_timings(results, stage, pair, jobs, maps):
    baseline = [episode(results, pair, job, 'dense', None)[2] for job in jobs]
    expected = [(j['id'], r['initial_observation'], r['instruction'], j['seed']*1000)
                for j, r in zip(jobs, baseline, strict=True)]
    input_sha = sha(json.dumps(expected, ensure_ascii=False, separators=(',', ':')).encode())
    for condition, map_sha in maps.items():
        path = Path(pair, 'latency', condition + '.json')
        data = (results/path).read_bytes()
        timing = json.loads(data)
        if (timing['pair'], timing['condition'], timing['map_sha256'], timing['steps'], timing['input_manifest_sha256'],
                timing['n'], timing['batch_size'], timing['warmups']) != (
                pair, condition, map_sha, PAIRS[pair][0], input_sha, len(jobs), 1, 3):
            raise ValueError(f'Unmatched isolated latency metadata in {path}')
        for job, dense, row in zip(jobs, baseline, timing['samples'], strict=True):
            if (row['episode_id'], row['suite'], row['task'], row['init'], row['initial_observation_sha256'],
                    row['noise_seed']) != (job['id'], job['suite'], job['task'], job['init'],
                                            dense['initial_observation'], job['seed']*1000):
                raise ValueError(f'Unmatched first observation in {path} for {job["id"]}')
            if timing['gpu_uuid'] != dense['gpu_uuid'] or not math.isfinite(row['policy_ms']) or row['policy_ms'] <= 0:
                raise ValueError(f'Invalid isolated measurement in {path}')
        (stage/path).parent.mkdir(parents=True, exist_ok=True)
        (stage/path).write_bytes(data)
    return input_sha


def copy_sources(results, stage):
    project = results.parent
    repro = stage/'reproduction'
    for rel in PROJECT_FILES:
        target = repro/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project/rel, target)
    for rel in RESULT_FILES:
        target = repro/'th-cosine-native-results'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results/rel, target)
    shutil.copyfile(Path(__file__), repro/'th-cosine-native-results/pack_5090.py')
    # Restore the transport line endings to preserve the exact attachment bytes.
    attached = (results/'runbook.ko.md').read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    if sha(attached) != ATTACHED_SHA:
        raise ValueError('Original attached runbook SHA-256 mismatch')
    (repro/'th-cosine-native-results/attached-runbook-original.md').write_bytes(attached)
    write_json(repro/'protocol_changes.json', {
        'scope': 'RTX 5090, pi-libero and gr00t-libero',
        'attachment_sha256': ATTACHED_SHA,
        'original_runner_sha256': file_hash(results/'runner-attached.py'),
        'executed_runner_sha256': file_hash(results/'runner.py'),
        'isolated_timing_runner_sha256': file_hash(results/'time_5090.py'),
        'closed_loop': 'Four conditions per model, 130 paired initializations per condition. Episode jobs can run concurrently. All individual successes, seeds, initial observation hashes and wall times are preserved.',
        'reported_latency': 'One independently timed complete policy call on the first dense observation of each of the 130 held-out episodes, per model and condition. Every mode uses identical observations and CPU noise seeds, batch size 1, three excluded warm-up calls and isolated GPU execution. Each timing JSON records the exact timing boundary and input and action SHA-256 values.',
        'raw_episode_latency': 'Per-call timings in the closed-loop episode JSON include concurrent workloads. They are diagnostic; published performance uses the 130 isolated calls per model and condition.',
        'capture': 'The per-job seed, instruction, raw observation content digest and action digest identify each timing input/output. RGB arrays from the local latency_inputs directory are omitted.',
    })
    upstream = project/'groot/n16/upstream'
    if subprocess.check_output(['git', '-C', upstream, 'rev-parse', 'HEAD'], text=True).strip() != GR_REV:
        raise ValueError('Unexpected GR00T source revision')
    patch = subprocess.check_output(['git', '-C', upstream, 'diff', '--no-ext-diff', '--no-color',
                                     '--full-index', GR_REV, '--', GR_PATCH_PATH])
    if not patch or b'paired_noise_seed' not in patch:
        raise ValueError('Expected GR00T paired-noise patch was not found')
    (repro/'groot/n16/paired-noise.patch').write_bytes(patch)
    return {f'3FLOOR/{rel}': {'bytes': (project/'source/3FLOOR'/rel).stat().st_size,
                                'sha256': file_hash(project/'source/3FLOOR'/rel)} for rel in ARCHIVED_SOURCES}


def archive_notes(archives):
    lines = ['# RTX 5090 raw artifacts', '',
             'Run these commands in the published RTX 5090 directory to verify and extract all four streams. '
             'Each archive restores paths relative to this directory. The checksums file covers this package.', '',
             '```bash', 'set -euo pipefail', 'sha256sum -c artifact_checksums.sha256']
    for item in archives:
        parts = item['parts']
        stream = item['combined_path']
        if len(parts) > 1:
            lines.append(f"cat {' '.join(p['path'] for p in parts)} > {stream}")
        lines.extend([f"echo '{item['sha256']}  {stream}' | sha256sum -c -", f'tar -xzf {stream}'])
    lines.extend(['```', '',
        'Each profile archive contains the original episode JSON and the complete branch cosine CSV per episode. '
        'Each evaluation archive contains 130 paired episode JSON files per condition. In-rollout timings are diagnostic. '
        'The eight latency JSON files contain the independent, isolated end-to-end measurements on the first dense observation from each held-out episode. '
        'The manifest lists the byte count and SHA-256 of each uncompressed member. CSV row counts exclude the header.', '',
        'The reproduction directory follows the original project layout. Its runbook specifies pinned model and simulator dependencies. '
        'Extract the repository’s 3FLOOR.tar.gz into the project source directory to supply the original wrapper and reference observations. '
        'The original archive members needed for the LIBERO adapters have checksums in artifact_manifest.json. '
        f'Apply reproduction/groot/n16/paired-noise.patch to an Isaac-GR00T checkout at {GR_REV} with git apply. '
        'The packager runs with Python 3.11 or newer and Git. The evaluation runner uses the environments specified in the runbook.', ''])
    return '\n'.join(lines)


def package(results, stage):
    plan = load_plan(results)
    completed = json.loads((results/'5090-complete.json').read_text())
    if set(completed['pairs']) != set(PAIRS) or set(completed['conditions']) != {'dense', *('th'+t for t in THRESHOLDS)}:
        raise ValueError('Incomplete 5090 orchestration marker')
    provenance = stage/'provenance'
    provenance.mkdir()
    for name in ('parallel_conformance.json', 'rollout_schedule.json', '5090-complete.json'):
        shutil.copyfile(results/name, provenance/name)
    write_json(stage/'plan.json', plan)
    (stage/'.gitattributes').write_text('**/*.csv -text\nreproduction/th-cosine-native-results/attached-runbook-original.md -text\n')
    manifest = {'format_version': 1, 'hardware': 'RTX 5090', 'max_part_bytes': MAX_PART, 'pairs': {}, 'archives': []}
    for pair, jobs in plan.items():
        profile = archive(stage, pair, 'profile', profile_members(results, pair, jobs['profile']))
        maps = copy_maps(results, stage, pair, jobs['profile'], profile)
        final = archive(stage, pair, 'eval', eval_members(results, pair, jobs['eval'], maps))
        input_sha = copy_timings(results, stage, pair, jobs['eval'], maps)
        manifest['archives'].extend((profile, final))
        manifest['pairs'][pair] = {'profile_episodes': len(jobs['profile']), 'eval_conditions': list(maps),
            'eval_records': len(final['members']), 'profile_rows': sum(v.get('rows', 0) for v in profile['members'].values()),
            'isolated_latency_samples': len(jobs['eval']) * len(maps), 'latency_input_manifest_sha256': input_sha}
        for filename, count in (('summary.csv', 4), ('by_task.csv', 52)):
            src, dst = results/pair/filename, stage/pair/filename
            with src.open(newline='') as f:
                rows = list(csv.DictReader(f))
                if len(rows) != count or any(int(row['timed_calls']) != (130 if filename == 'summary.csv' else 10) for row in rows):
                    raise ValueError(f'Incomplete summary at {src}')
            shutil.copyfile(src, dst)
    manifest['original_archive_members'] = copy_sources(results, stage)
    (stage/'ARCHIVES.md').write_text(archive_notes(manifest['archives']))
    files = sorted(p for p in stage.rglob('*') if p.is_file())
    manifest['files'] = {p.relative_to(stage).as_posix(): {'bytes': p.stat().st_size, 'sha256': file_hash(p)} for p in files}
    if any(info['bytes'] > MAX_PART for info in manifest['files'].values()):
        raise ValueError('Published file exceeds part size limit')
    write_json(stage/'artifact_manifest.json', manifest)
    files.append(stage/'artifact_manifest.json')
    (stage/'artifact_checksums.sha256').write_text(''.join(f'{file_hash(p)}  {p.relative_to(stage).as_posix()}\n' for p in sorted(files)))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results, out = args.results.resolve(), args.out.resolve()
    if out == results or results in out.parents or out in results.parents:
        raise ValueError('Use a staging destination separate from the source results')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pack-5090-', dir=out.parent) as tmp:
        stage = Path(tmp)
        manifest = package(results, stage)
        files = [p for p in stage.rglob('*') if p.is_file()]
        for src in files:
            dst = out/src.relative_to(stage)
            if dst.exists() and (not dst.is_file() or file_hash(dst) != file_hash(src)):
                raise FileExistsError(f'Existing staged artifact differs: {dst}')
        for src in sorted(files, key=lambda p: p.name == 'artifact_checksums.sha256'):
            dst = out/src.relative_to(stage)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.replace(src, dst)
    print(json.dumps({'out': str(out), 'pairs': manifest['pairs']}, indent=2))


if __name__ == '__main__':
    main()
