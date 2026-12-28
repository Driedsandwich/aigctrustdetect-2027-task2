#!/usr/bin/env bash
# Download the two official files at fixed commits of the organisers' repository and check them.
set -euo pipefail
base=https://raw.githubusercontent.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect
mkdir -p data
curl -fL --retry 3 -o data/2_train.json "$base/7c13322d31ba8dcf0870d01b5b054442596ce163/shared-tasks/2_train.json"
curl -fL --retry 3 -o data/2_test.json  "$base/fd27940aa5f0b556f5a115d8ae8f862c2219f4ff/shared-tasks/2_test.json"
python - <<'PY'
import hashlib
expected = {
    "data/2_train.json": "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840",
    "data/2_test.json": "45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e",
}
for path, digest in expected.items():
    with open(path, "rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise SystemExit(f"{path}: sha256 differs from the file this system was built on")
    print("ok", path)
PY
