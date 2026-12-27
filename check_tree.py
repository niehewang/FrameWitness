"""Verify distribution checksums and basic source-only package constraints."""
import hashlib
from pathlib import Path
import re


def check_content(name, contents):
    prohibited = [
        r"(?i)\b(?:gh[pousr]_|github_pat_|hf_|sk-)[a-z0-9_-]{16,}",
        r"(?i)\b(?:authorization|proxy-authorization|set-cookie)\s*[:=]\s*\S+|\bbearer\s+[\w.-]{12,}",
        r"(?i)(?:docs|drive)\.google\.com/|file:/{2}|(?<![\w./])/(?:data|root|tmp|nas|media|workspace)/",
        r"(?i)(?<![\w.=<>~-])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|\b[\w.-]+\.(?:local|internal|lan)\b",
        r"(?i)\b(?:host[_-]?name|user_name|username|server_ip|proxy[_-]?jump|ssh_host)\s*[:=]\s*['\"]?\w+",
        r"(?i)\b(?:under.review|target.journal|submitted.to|submission.ready|reviewer.response|cover.letter)\b",
        r"(?i)\b(?:t[pd][a-z]{2,4}|t[c]svt|t[i]fs)\b.{0,18}(?:submission|version|draft)",
        r"(?i)\b(?:research[ _-]os|latest[ _-]hando[f]f|project[ _-]state|next[ _-]action|current[ _-]decision)\b",
        r"(?i)(?:^|/)(?:logs?|images|videos|raw|weights|private|cache|hand[_-]?offs?|checkpoints|\.env)(?:/|$)",
    ]
    for pattern in prohibited:
        if re.search(pattern, name + "\n" + contents):
            raise ValueError("Unexpected metadata or content: " + name)


def metadata(root, names):
    required = {"docs/transfer.md", "transfer_experiment.py", "transfer_results.py",
                "angular_check.py", "channel_envelope.py", "holdout_results.py",
                ".github/workflows/check.yml", ".gitignore", "tests/test_channel_envelope.py"}
    if not required.issubset(names):
        raise ValueError("Missing experiment or reproducibility files")
    doc = (root/"README.md").read_text(encoding="utf-8")
    citation = (root/"CITATION.cff").read_text(encoding="utf-8")
    if not all(part in doc for part in ("Quick start", "Installation", "Layout", "All rights reserved")):
        raise ValueError("Check the installation and rights statement")
    if "type: software" not in citation or "FrameWitness" not in citation or "version:" not in citation:
        raise ValueError("Check software citation")
    if "\nlicense:" in citation or any(n.upper().startswith("LICENSE") for n in names):
        raise ValueError("Reconcile license metadata with README")
    if "report" not in (root/"SECURITY.md").read_text(encoding="utf-8").lower():
        raise ValueError("Missing reporting guidance")


def check(root):
    manifest = root / "SHA256SUMS"
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 131072:
        raise ValueError("Expected a regular checksum list")
    names = set()
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        parts = name.split("/")
        if (name in names or not re.fullmatch("[a-f0-9]{64}", digest)
                or any(not re.fullmatch(r"[a-zA-Z0-9_.-]+", part)
                       or part.endswith(".") or part.lower() == ".git" for part in parts)):
            raise ValueError("Invalid digest record")
        f = root / name
        if f.suffix.lower() not in {".py", ".yml", ".txt", ".cff", ".md"} and name != ".gitignore":
            raise ValueError(f"Unexpected file type for {name}")
        path = root
        for part in parts:
            path = path / part
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError("Unexpected link")
        if not f.is_file() or not f.resolve().is_relative_to(root) or f.stat().st_size > 2 * 1024**2:
            raise ValueError("Unexpected file")
        b = f.read_bytes()
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        names.add(name)
        s = b.decode("utf-8")
        if f.suffix == ".py":
            compile(s, name, "exec")
        if name == "check_tree.py":
            continue
        check_content(name, s)
        if re.search(r"(?i)-{5}BEGIN [\w ]*PRIVATE KEY-{5}|https?://[^/\s]+:[^/\s]+@|"
                     r"(?<!\w)[a-z]:[\\/]|/(?:home|Users|mnt|scratch|srv|opt)/[\w.]+|"
                     r"\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"][^'\"]{6,}", s):
            raise ValueError(f"Check local configuration in {name}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and ".git" not in p.relative_to(root).parts and p != manifest}
    if actual != names:
        raise ValueError("Unexpected or unregistered files in the distribution")
    if not {"README.md", "CITATION.cff", "SECURITY.md", "THIRD_PARTY.md",
            "experiment.py", "requirements.txt"}.issubset(names):
        raise ValueError("Incomplete distribution")
    metadata(root, names)
    print("Checked", len(names), "source files")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
