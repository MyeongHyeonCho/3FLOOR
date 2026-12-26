from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download

project = Path(sys.argv[1])
sources = json.loads((project / "sources.json").read_text())["checkpoints"]

def fetch(checkpoint, file):
    repository, revision = checkpoint["repo"], checkpoint["revision"]
    destination = project / checkpoint["path"]
    path = destination / file["path"]
    if not path.is_file() or path.stat().st_size != file["bytes"]:
        path = Path(hf_hub_download(repository, file["path"], revision=revision,
                                    local_dir=destination, token=False))
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if (path.stat().st_size, checksum) != (file["bytes"], file["sha256"]):
        raise RuntimeError(f"File integrity error: {path}")
    print(f"{repository}@{revision} {file['path']}: OK", flush=True)

api = HfApi(token=False)
with ThreadPoolExecutor(max_workers=4) as pool:
    pending = []
    for checkpoint in sources:
        info = api.model_info(checkpoint["repo"], revision=checkpoint["revision"], files_metadata=True)
        if info.sha != checkpoint["revision"]:
            raise RuntimeError(f"Wrong checkpoint revision for {checkpoint['repo']}: {info.sha}")
        index = {file.rfilename: file for file in info.siblings}
        for file in checkpoint["files"]:
            remote = index[file["path"]]
            if remote.size != file["bytes"] or (remote.lfs and remote.lfs.sha256 != file["sha256"]):
                raise RuntimeError(f"HF and bootstrap manifest rules disagree: {file['path']}")
            pending.append(pool.submit(fetch, checkpoint, file))
    for future in pending:
        future.result()
