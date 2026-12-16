"""Freeze the list of WildRF's test images. Its train and val images are not used."""

import argparse
import hashlib
from collections import Counter
from zipfile import ZipFile

from deepfake_detector.data import COLUMNS, write_manifest

LABELS = {"0_real": "real", "1_fake": "fake"}

parser = argparse.ArgumentParser()
parser.add_argument("--zip", default="data/wildrf/WildRF.zip")
parser.add_argument("--out", default="manifests/wildrf.csv")
args = parser.parse_args()

rows = []
with ZipFile(args.zip) as archive:
    for path in sorted(archive.namelist()):
        if not path.startswith("WildRF/test/") or path.endswith("/"):
            continue
        _, _, platform, folder, _ = path.split("/")
        # some images are in there twice, and the same file gets the same group
        group = hashlib.sha256(archive.read(path)).hexdigest()[:16]
        rows.append(
            {
                "path": path,
                "label": LABELS[folder],
                "group": group,
                "split": "TEST",
                "source": platform,
            }
        )
write_manifest(args.out, rows, [*COLUMNS, "source"])
for (source, label), count in sorted(Counter((r["source"], r["label"]) for r in rows).items()):
    print(f"{source} {label}: {count}")
print(f"{len(rows)} images, {len({r['group'] for r in rows})} different")
