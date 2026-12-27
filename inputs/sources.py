"""Pinned public source identities and opt-in retrieval."""
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .contracts import CATALOG, CONTRACTS

VRT = "https://github.com/JingyunLiang/VRT/releases/download/v0.0/"
MIRROR = "shuoxing/KoNViD_1k_videos"
REVISION = "f78418908e095639c815c5b75700dab5cfe0b128"
TREE = f"https://huggingface.co/api/datasets/{MIRROR}/tree/{REVISION}"
FILES = f"https://huggingface.co/datasets/{MIRROR}/resolve/{REVISION}/"
KONVID = "KoNViD-128"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    """Hash all fields while ignoring whitespace, dict order and platform line endings."""
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=True,
                             separators=(",", ":"), allow_nan=False).encode("ascii"))


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate(path, size, expected):
    require(path.is_file() and not path.is_symlink(), f"Missing regular file {path.name}")
    require(path.stat().st_size == size and file_hash(path) == expected,
            f"Unexpected length or SHA-256 for {path.name}")


def archive_name(name):
    require(name in CONTRACTS and name != KONVID, "Unknown frame archive")
    return f"testset_{name}.tar.gz"


def rank(item):
    """Hash the decimal Flickr ID only, with the basename as a deterministic tie break."""
    name = item["path"]
    require(re.fullmatch(r"[1-9][0-9]*\.mp4", name), "Invalid Flickr filename")
    return digest(name[:-4].encode("ascii")), name


def select_catalog(entries):
    records = sorted(entries, key=rank)
    require(len(records) == 1200 and canonical(records) == CATALOG, "Catalogue mismatch")
    selected = records[:CONTRACTS[KONVID].sequences]
    require(canonical(selected) == CONTRACTS[KONVID].source, "KoNViD selection changed")
    return selected


def local_selection(directory):
    """Recover the same 128 records from local files, even without a catalogue."""
    require(directory.is_dir() and not directory.is_symlink(), "Missing KoNViD directory")
    paths = sorted(directory.glob("*.mp4"), key=lambda p: rank({"path": p.name}))
    spec = CONTRACTS[KONVID]
    require(len(paths) in (spec.sequences, 1200), "Supply exactly 128 or 1200 KoNViD videos")
    result = []
    for path in paths[:spec.sequences]:
        require(path.is_file() and not path.is_symlink(), "Missing regular MP4")
        result.append(dict(path=path.name, size=path.stat().st_size, sha256=file_hash(path)))
    require(canonical(result) == spec.source and sum(r["size"] for r in result) == spec.size,
            "KoNViD IDs or bytes differ from the pinned selection")
    return result


def public_catalog():
    import requests
    records = []
    url = TREE + "?limit=1000"
    for _ in range(4):
        if not url:
            break
        require(url.startswith(TREE + "?"), "Unexpected directory continuation")
        with requests.get(url, timeout=(12, 90)) as response:
            response.raise_for_status()
            page = response.json()
            url = response.links.get("next", {}).get("url")
        for item in page:
            if item["path"] == ".gitattributes":
                continue
            require(item["type"] == "file" and item["size"] == item["lfs"]["size"],
                    "Malformed remote directory")
            records.append(dict(path=item["path"], size=item["size"], sha256=item["lfs"]["oid"]))
    require(not url, "Incomplete directory")
    return select_catalog(records)


def download(url, path, size, expected):
    """Save only an exact digest match. Existing verified objects are reused."""
    import requests
    require(not path.parent.is_symlink(), "Refusing an indirect destination")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() or path.is_symlink():
        validate(path, size, expected)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        part = Path(staging) / "download"
        h, total = hashlib.sha256(), 0
        with requests.get(url, timeout=(12, 90), stream=True,
                          headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            require(response.status_code == 200 and response.url.startswith("https://"),
                    "Expected a complete HTTPS response")
            with part.open("xb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    total += len(chunk)
                    require(total <= size, "Response too large")
                    h.update(chunk)
                    out.write(chunk)
        require(total == size and h.hexdigest() == expected, "Download failed verification")
        require(not path.exists() and not path.is_symlink(), "Destination changed")
        part.rename(path)


def fetch(name, source):
    """Retrieve the exact published sample. Failure never selects a substitute."""
    source = Path(source)
    require(not source.is_symlink(), "Refusing an indirect destination")
    spec = CONTRACTS[name]
    if name != KONVID:
        filename = archive_name(name)
        download(VRT + filename, source / filename, spec.size, spec.source)
        return
    for entry in public_catalog():
        filename = entry["path"]
        download(FILES + filename, source / "konvid" / filename, entry["size"], entry["sha256"])
    local_selection(source / "konvid")
