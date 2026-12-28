#!/usr/bin/env bash
# Download the weights behind the submission (two parts, 3.4 GB) into runs/submitted/model and check them.
# Parts that are already in runs/submitted are not downloaded again.
set -euo pipefail
base=https://github.com/Driedsandwich/aigctrustdetect-2027-task2/releases/download/weights-v1
mkdir -p runs/submitted
for part in aa ab; do
  file=runs/submitted/model.tar.part-$part
  [[ -f $file ]] || { curl -fL --retry 3 -o "$file.tmp" "$base/model.tar.part-$part"; mv "$file.tmp" "$file"; }
done
cat runs/submitted/model.tar.part-aa runs/submitted/model.tar.part-ab | tar -xf - -C runs/submitted
python - <<'PY'
import hashlib
path = "runs/submitted/model/model.safetensors"
with open(path, "rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != "c8085df07e3bdd00a38e3c27d75803fce7fd43d41771dc4f8c64ad08e42e016a":
    raise SystemExit(f"{path}: sha256 differs; delete runs/submitted and try again")
print("ok", path)
PY
