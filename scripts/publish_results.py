"""Publish one verified selection of final media and a portable report.

A manifest is a UTF-8 JSON object with category, name, report and files.
Files maps paths in the delivery to paths relative to the project root.
No training imports or uploads. Without --publish this only reads files.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
MEDIA = {".mp4", ".png", ".jpg", ".jpeg", ".ply", ".obj"}
REPORT = "实验报告.md"
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|(?:COM|LPT)[1-9])(?:\..*)?", re.I)


def relative(name):
    if not isinstance(name, str) or not name or "\\" in name or any(
        not part or part.startswith(".") or part.endswith((" ", ".")) or RESERVED.fullmatch(part) or
        any(c in '<>:"|?*' or ord(c) < 32 for c in part) for part in name.split("/")
    ):
        raise ValueError(f"Invalid relative path {name!r}")
    return Path(name)


def source(root, path, allowed):
    candidate = (root / relative(path)).resolve(strict=True)
    if not any(candidate.is_relative_to(root / base) for base in allowed):
        raise ValueError(f"Outside allowed source folders: {path}")
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    return candidate


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_report(report, files, note=""):
    """Keep text and web links. Local links must work after an SFTP download."""
    text = report.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError("Empty report")
    destinations = {src: quote(dest.as_posix(), safe="/") for dest, src in files.items()}

    def local(match):
        image, label, url = match.groups()
        if url.startswith(("https://", "http://", "mailto:", "#")):
            return match.group(0)
        target = (report.parent / unquote(url.split("#")[0].strip("<>"))).resolve()
        if target in destinations:
            return f"{image}[{label}]({destinations[target]})"
        return label

    text = re.sub(r"(!?)\[([^\]\n]*)\]\(([^()\n]+)\)", local, text)
    if not isinstance(note, str) or "\n" in note:
        raise ValueError("The optional selection note should be one line")
    media = []
    for dest in files:
        name = dest.as_posix()
        media.append(f"[`{name}`]({quote(name, safe='/')})")
    lines = [" · ".join(media[i:i + 3]) for i in range(0, len(media), 3)]
    intro = "\n\n".join([f"**本目录有 {len(files)} 份成品。** {note}".rstrip(), *lines])
    title = re.search(r"^# .+$", text, re.M)
    split = title.end() if title else 0
    return (text[:split] + "\n\n" + intro + "\n\n" + text[split:].lstrip()).lstrip().encode("utf-8")


def prepare(spec, root):
    category, name = relative(spec["category"]), relative(spec["name"])
    if len(category.parts) != 1 or len(name.parts) != 1:
        raise ValueError("Expected one category and one experiment name")
    target = root / "outputs" / category / name
    if target.resolve() != target or target.is_symlink():
        raise ValueError("Destination must not follow a symlink")
    report = source(root, spec["report"], ["docs/reports"])
    if report.suffix.lower() != ".md":
        raise ValueError("A Markdown report is required")
    files, names, folders = {}, {REPORT.casefold()}, {}
    for dest, src in spec["files"].items():
        path = relative(dest)
        key = unicodedata.normalize("NFC", dest).casefold()
        if path.suffix.lower() not in MEDIA or key in names or key in folders:
            raise ValueError(f"Unsupported or duplicate output: {dest}")
        for parent in path.parents:
            folder = unicodedata.normalize("NFC", parent.as_posix()).casefold()
            if folder in names or folders.setdefault(folder, parent) != parent:
                raise ValueError(f"Conflicting destination directory: {parent}")
        original = source(root, src, ["runs", "MeasDiff3D"])
        if original.suffix.lower() != path.suffix.lower():
            raise ValueError(f"File type mismatch: {src}")
        files[path] = original
        names.add(key)
    if not files:
        raise ValueError("No final media selected")
    return target, files, portable_report(report, files, spec.get("note", ""))


def publish(spec, root=ROOT, *, apply=False):
    """Validate, stage outside outputs, then publish once without overwriting."""
    root = root.resolve()
    target, files, report = prepare(spec, root)
    expected = {p: checksum(src) for p, src in files.items()}
    expected[Path(REPORT)] = hashlib.sha256(report).hexdigest()

    def verify(folder):
        entries = list(folder.rglob("*"))
        directories = {parent for item in expected for parent in item.parents} - {Path(".")}
        if (any(p.is_symlink() for p in entries) or
                {p.relative_to(folder) for p in entries if p.is_dir()} != directories or
                len(entries) != len(expected) + len(directories) or
                {p.relative_to(folder) for p in entries if p.is_file()} != expected.keys() or
                any(checksum(folder / p) != digest for p, digest in expected.items())):
            raise FileExistsError(f"Different content at {folder}. Choose a new experiment name.")

    if target.exists():
        verify(target)
        return target, "unchanged"
    if not apply:
        return target, "ready"
    work = root / "runs"
    if work.is_symlink():
        raise ValueError("Unexpected runs symlink")
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix=".publish-") as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for path, src in files.items():
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, stage / path)
        (stage / REPORT).write_bytes(report)
        verify(stage)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if target.resolve() != target or os.path.lexists(target):
                raise FileExistsError(target)
            stage.rename(target)
        finally:
            os.close(fd)
    return target, "published"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--publish", action="store_true", help="write the verified result directory")
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    target, status = publish(spec, apply=args.publish)
    print(f"{status}  {target}")


if __name__ == "__main__":
    main()
