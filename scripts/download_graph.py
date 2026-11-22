"""Download the version-pinned, public CSO archive without third-party packages."""
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://cso.kmi.open.ac.uk/download/version-3.5/CSO.3.5.csv.zip"
EXPECTED_SHA256 = "5b16a3902e90b704bc90536034665022b2b3d074c7bf3fbf4291e5d6cc0aae20"
DEST = ROOT / "data" / "source" / "CSO.3.5.csv.zip"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "ScholarGraph/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read(50 * 1024 * 1024 + 1)
        if len(content) > 50 * 1024 * 1024:
            raise ValueError("Archive exceeds the 50 MiB download limit")
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if not any(name.lower().endswith(".csv") for name in archive.namelist()):
                raise ValueError("CSO archive does not contain a CSV")
        DEST.write_bytes(content)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("CSO archive does not match the pinned official download SHA-256")
    manifest = {
        "dataset": "Computer Science Ontology", "version": "3.5", "url": URL,
        "download_page": "https://cso.kmi.open.ac.uk/downloads",
        "schema_url": "https://cso.kmi.open.ac.uk/schema/cso",
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Salatino, Thanapalasingam, Mannocci, Osborne and Motta (2018), The Computer Science Ontology: A Large-Scale Taxonomy of Research Areas, ISWC.",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(DEST.relative_to(ROOT)).replace("\\", "/"), "sha256": digest,
    }
    path = DEST.parent / "manifest.json"
    if not path.exists():
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CSO 3.5", DEST.stat().st_size, "bytes", digest)
    with zipfile.ZipFile(DEST) as archive:
        print("Members:", archive.namelist())


if __name__ == "__main__":
    main()
