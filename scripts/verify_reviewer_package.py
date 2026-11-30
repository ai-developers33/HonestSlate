#!/usr/bin/env python3
"""Verify anonymous release integrity before modifying or regenerating files."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / "reviewer_manifest_sha256.json"
if not manifest.is_file():
    sys.exit("Reviewer package checksum manifest is absent.")
expected = json.loads(manifest.read_text())["files"]
errors = []
for name, digest in expected.items():
    path = ROOT / name
    if not path.is_file():
        errors.append("Missing: " + name)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        errors.append("Changed: " + name)
print(json.dumps({"verified_files": len(expected) - len(errors),
                  "expected_files": len(expected), "errors": errors}, indent=2))
sys.exit(bool(errors))
