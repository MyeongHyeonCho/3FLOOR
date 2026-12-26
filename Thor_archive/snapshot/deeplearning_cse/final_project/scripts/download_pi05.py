#!/usr/bin/env python3
"""Download immutable official GCS pi05_base objects, verifying CRC32C checksums."""
from concurrent.futures import ThreadPoolExecutor
import base64
import json
from pathlib import Path
import urllib.parse
import urllib.request
import google_crc32c

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'checkpoints/pi05_base/'
DEST = ROOT / PREFIX

def download(item):
    path = ROOT / item['name']
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = base64.b64decode(item['crc32c'])
    if path.exists() and path.stat().st_size == int(item['size']):
        with path.open('rb') as f:
            digest = google_crc32c.Checksum()
            for chunk in iter(lambda: f.read(8 << 20), b''): digest.update(chunk)
        if digest.digest() == expected: return item['name']
    url = 'https://storage.googleapis.com/openpi-assets/' + urllib.parse.quote(item['name'], safe='/')
    url += '?generation=' + item['generation']
    temporary = path.with_name(path.name + '.partial')
    digest = google_crc32c.Checksum()
    with urllib.request.urlopen(url, timeout=300) as r, temporary.open('wb') as f:
        while chunk := r.read(8 << 20):
            f.write(chunk)
            digest.update(chunk)
    if temporary.stat().st_size != int(item['size']) or digest.digest() != expected:
        raise RuntimeError('GCS size/checksum mismatch: ' + item['name'])
    temporary.replace(path)
    print(f"verified {item['name']} ({int(item['size']) / 1e9:.3f} GB)", flush=True)
    return item['name']

def main():
    url = 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=' + PREFIX + '&maxResults=1000'
    metadata = json.load(urllib.request.urlopen(url))
    if metadata.get('nextPageToken'): raise RuntimeError('Pagination required')
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'gcs_manifest.json').write_text(json.dumps(metadata, indent=2))
    print(f"Downloading {sum(int(x['size']) for x in metadata['items']) / 1e9:.3f} GB from official GCS", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, metadata['items']))
    print('All official pi05_base files verified.', flush=True)

if __name__ == '__main__': main()
