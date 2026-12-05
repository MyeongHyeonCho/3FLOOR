import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for item in json.loads((root/'checkpoint-files.json').read_text()):
    f = root/'ckpt'/item['path']
    assert f.stat().st_size == item['size'], f
    if 'lfs' in item:
        with f.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == item['lfs']['oid'], f
        print(f.name, digest)
