# RTX 5090 raw artifacts

Run these commands in the published RTX 5090 directory to verify and extract all four streams. Each archive restores paths relative to this directory. The checksums file covers this package.

```bash
set -euo pipefail
sha256sum -c artifact_checksums.sha256
echo 'c0ee263b90eb6a86b918eb6c382f39ae46d8e8c634333d0f364eea2c5f57840a  pi-libero/profile.tar.gz' | sha256sum -c -
tar -xzf pi-libero/profile.tar.gz
echo 'e6953a19a42c5e3c5c39c8f188df5862a38a677ef64c42576de3fb24de957782  pi-libero/eval.tar.gz' | sha256sum -c -
tar -xzf pi-libero/eval.tar.gz
echo 'e07ad11829477bc41f853998163e73edb1943665fbeb6baf57bf9df92e004bcd  gr00t-libero/profile.tar.gz' | sha256sum -c -
tar -xzf gr00t-libero/profile.tar.gz
echo '35d46cdb2504a5c18b2f4e08fc7571f93b552646532606c8eab90ad31546fc4e  gr00t-libero/eval.tar.gz' | sha256sum -c -
tar -xzf gr00t-libero/eval.tar.gz
```

Each profile archive contains the original episode JSON and the complete branch cosine CSV per episode. Each evaluation archive contains 130 paired episode JSON files per condition. In-rollout timings are diagnostic. The eight latency JSON files contain the independent, isolated end-to-end measurements on the first dense observation from each held-out episode. The manifest lists the byte count and SHA-256 of each uncompressed member. CSV row counts exclude the header.

The reproduction directory follows the original project layout. Its runbook specifies pinned model and simulator dependencies. Extract the repository’s 3FLOOR.tar.gz into the project source directory to supply the original wrapper and reference observations. The original archive members needed for the LIBERO adapters have checksums in artifact_manifest.json. Apply reproduction/groot/n16/paired-noise.patch to an Isaac-GR00T checkout at ead52833afbbf4243f8cd5e7664f48a94de03b19 with git apply. The packager runs with Python 3.11 or newer and Git. The evaluation runner uses the environments specified in the runbook.
