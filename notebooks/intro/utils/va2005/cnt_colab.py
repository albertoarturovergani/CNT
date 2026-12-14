"""Portable, standard-library helpers for the self-contained CNT Colab notebooks.

Reference files are scientific results, so their bytes and provenance are checked
before use.  This module deliberately has no Brian2 or Google Colab dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from typing import Iterable
import zipfile


REFERENCE_PREFIX = "notebooks/intro/utils/va2005/reference_results/stdp_pathway_learning/"
_MODULE_PREFIX = "notebooks/intro/utils/va2005"
_CHUNK_BYTES = 1024 * 1024
_ZIP_TIMESTAMP = (2026, 1, 1, 0, 0, 0)
_HASH_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


def file_sha256(path: str | os.PathLike) -> str:
    """Return a file's SHA-256 without loading it into memory."""
    with Path(path).open("rb") as handle:
        return _stream_sha256(handle)


def _stream_sha256(handle) -> str:
    digest = hashlib.sha256()
    while True:
        block = handle.read(_CHUNK_BYTES)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _validated_hash(value, label: str) -> str:
    if not isinstance(value, str) or not _HASH_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a SHA-256 hexadecimal digest")
    return value.lower()


def _relative_parts(name: str, *, directory: bool = False) -> tuple[str, ...]:
    """Validate portable ZIP/manifest paths before joining any filesystem root."""
    if not isinstance(name, str) or not name:
        raise ValueError("An empty path is not allowed")
    if "\\" in name or ":" in name or any(ord(char) < 32 for char in name):
        raise ValueError(f"Unsafe path: {name!r}")
    if name.startswith("/"):
        raise ValueError(f"Absolute paths are not allowed: {name!r}")
    clean = name[:-1] if directory and name.endswith("/") else name
    parts = clean.split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe path component: {name!r}")
    # Windows normalizes trailing spaces/dots and reserved device names. Reject
    # these on every platform so archives have the same meaning in Colab/local.
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))
    for part in parts:
        if part.rstrip(" .") != part or part.split(".", 1)[0].upper() in reserved:
            raise ValueError(f"Non-portable path component: {name!r}")
    return tuple(parts)


def _safe_destination(root: Path, parts: tuple[str, ...]) -> Path:
    candidate = root.joinpath(*parts)
    cursor = root
    for part in parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symbolic links are not allowed: {cursor}")
    try:
        candidate.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes the requested root: {candidate}") from exc
    return candidate


def _reference_directory(root: Path) -> Path:
    return _safe_destination(root, _relative_parts(REFERENCE_PREFIX, directory=True))


def install_reference_archive(
    archive_path: str | os.PathLike,
    root: str | os.PathLike,
    expected_sha256: str,
) -> Path:
    """Install the verified reference ZIP below ``root`` without overwriting data.

    All members and existing destination bytes are checked before extraction.
    Reinstalling identical files is safe; any conflicting file is an error.
    The returned path is the reference directory. Call :func:`verify_reference`
    afterwards to validate the results against the installed model sources.
    """
    archive_path = Path(archive_path).expanduser().resolve()
    root = Path(root).expanduser().resolve()
    expected = _validated_hash(expected_sha256, "expected_sha256")
    if file_sha256(archive_path) != expected:
        raise ValueError("Reference archive SHA-256 mismatch; the archive was not installed")
    reference_dir = _reference_directory(root)
    checked = []
    seen = set()
    with zipfile.ZipFile(archive_path, "r") as archive:
        for info in archive.infolist():
            parts = _relative_parts(info.filename, directory=info.is_dir())
            member_name = "/".join(parts)
            if not (member_name + "/").startswith(REFERENCE_PREFIX):
                raise ValueError(f"Archive member is outside the reference prefix: {info.filename}")
            key = member_name.casefold()
            if key in seen:
                raise ValueError(f"Duplicate archive member: {info.filename}")
            seen.add(key)
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Archive contains a link or special file: {info.filename}")
            if file_type == stat.S_IFDIR and not info.is_dir():
                raise ValueError(f"Inconsistent directory entry: {info.filename}")
            destination = _safe_destination(root, parts)
            if info.is_dir():
                if destination.exists() and not destination.is_dir():
                    raise FileExistsError(f"A file conflicts with archive directory: {destination}")
                checked.append((info, destination, True))
                continue
            with archive.open(info, "r") as source:
                member_hash = _stream_sha256(source)  # Also validates ZIP CRC.
            exists = destination.exists()
            if exists and (not destination.is_file() or file_sha256(destination) != member_hash):
                raise FileExistsError(f"Refusing to overwrite different existing data: {destination}")
            # A parent file would otherwise fail only after some extraction.
            for parent in destination.parents:
                if parent == root:
                    break
                if parent.exists() and not parent.is_dir():
                    raise FileExistsError(f"A file conflicts with an archive parent directory: {parent}")
            checked.append((info, destination, exists))
        # Reject file/directory conflicts internal to the archive before writing.
        files = {str(path).casefold() for info, path, _ in checked if not info.is_dir()}
        for _, path, _ in checked:
            if any(str(parent).casefold() in files for parent in path.parents):
                raise ValueError("Archive contains conflicting file and directory paths")
        for info, destination, exists in checked:
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            elif not exists:
                destination.parent.mkdir(parents=True, exist_ok=True)
                _safe_destination(root, _relative_parts(info.filename))
                created = False
                try:
                    with destination.open("xb") as target:
                        created = True
                        with archive.open(info, "r") as source:
                            shutil.copyfileobj(source, target, _CHUNK_BYTES)
                except BaseException:
                    if created:
                        destination.unlink(missing_ok=True)
                    raise
    return reference_dir


def verify_reference(root: str | os.PathLike) -> dict:
    """Check every manifest NPZ and the unchanged core/STDP source code hashes."""
    root = Path(root).expanduser().resolve()
    reference_dir = _reference_directory(root)
    manifest_path = _safe_destination(reference_dir, ("experiment_manifest.json",))
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("The experiment manifest must contain a files mapping")
    for key, filename in (("core_sha256", "va2005_core.py"), ("engine_sha256", "va2005_stdp.py")):
        expected = _validated_hash(manifest.get(key), key)
        path = _safe_destination(root, _relative_parts(f"{_MODULE_PREFIX}/{filename}"))
        if file_sha256(path) != expected:
            raise ValueError(f"Reference source SHA-256 mismatch: {filename}")
    seen = set()
    for filename, digest in manifest["files"].items():
        parts = _relative_parts(filename)
        if PurePosixPath(filename).suffix.lower() != ".npz":
            raise ValueError(f"The reference manifest lists a non-NPZ file: {filename}")
        key = filename.casefold()
        if key in seen:
            raise ValueError(f"Duplicate reference manifest path: {filename}")
        seen.add(key)
        expected = _validated_hash(digest, filename)
        path = _safe_destination(reference_dir, parts)
        if file_sha256(path) != expected:
            raise ValueError(f"Reference data SHA-256 mismatch: {filename}")
    return manifest


def _write_deterministic_zip(
    entries: Iterable[tuple[str, Path]], destination: Path, *, allow_identical: bool = False
) -> Path:
    entries = sorted(entries, key=lambda entry: entry[0])
    if destination.exists() and not allow_identical:
        raise FileExistsError(f"Refusing to overwrite an existing archive: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".cnt-archive-", suffix=".zip", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name, source in entries:
                _relative_parts(name)
                info = zipfile.ZipInfo(name, date_time=_ZIP_TIMESTAMP)
                info.create_system = 3
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.file_size = source.stat().st_size
                with source.open("rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
                    shutil.copyfileobj(reader, writer, _CHUNK_BYTES)
        if destination.exists():
            if allow_identical and destination.is_file() and file_sha256(destination) == file_sha256(temporary):
                return destination
            raise FileExistsError(f"Refusing to overwrite a different existing archive: {destination}")
        # Exclusive creation also guards against a destination appearing after
        # the check above. No replacement/overwrite operation is performed.
        created = False
        try:
            with destination.open("xb") as target, temporary.open("rb") as source:
                created = True
                shutil.copyfileobj(source, target, _CHUNK_BYTES)
        except BaseException:
            if created:
                destination.unlink(missing_ok=True)
            raise
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def build_reference_archive(root: str | os.PathLike, destination: str | os.PathLike) -> Path:
    """Build a reproducible ZIP of reference NPZ/JSON bytes, after verification.

    Fixed entry order, timestamps, permissions and ZIP_STORED compression make
    repeated builds byte-identical. An identical existing archive is accepted.
    """
    root = Path(root).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    verify_reference(root)
    reference_dir = _reference_directory(root)
    entries = []
    for path in reference_dir.rglob("*"):
        if path.suffix.lower() not in {".npz", ".json"}:
            continue
        relative = path.relative_to(root).as_posix()
        path = _safe_destination(root, _relative_parts(relative))
        if path.is_file():
            entries.append((relative, path))
    return _write_deterministic_zip(entries, destination, allow_identical=True)


def _excluded_directory(name: str) -> bool:
    name = name.lower()
    return (
        name in {"cache", "caches", "_cache", "_runtime", "__pycache__"}
        or name.endswith("_cache")
        or name.endswith("_caches")
        or name.startswith("cache_")
    )


def export_results(
    root: str | os.PathLike,
    lesson: str,
    destination: str | os.PathLike,
    include_arrays: bool = False,
) -> Path:
    """Export one lesson's figures/tables; include NPZ only when requested.

    Output paths are relative to ``root``. Runtime folders, caches, symlinks,
    pickle files, code and unrelated lessons are never exported.
    """
    if not isinstance(lesson, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", lesson):
        raise ValueError("lesson must be a single safe output-folder name")
    if not isinstance(include_arrays, bool):
        raise TypeError("include_arrays must be True or False")
    root = Path(root).expanduser().resolve()
    lesson_dir = _safe_destination(root, ("notebooks", "outputs", lesson))
    if not lesson_dir.is_dir():
        raise FileNotFoundError(f"Lesson output folder does not exist: {lesson_dir}")
    destination = Path(destination).expanduser().resolve()
    allowed = {".csv", ".json", ".png", ".svg"}
    if include_arrays:
        allowed.add(".npz")
    entries = []
    for directory, subdirectories, filenames in os.walk(lesson_dir, followlinks=False):
        folder = Path(directory)
        subdirectories[:] = [name for name in subdirectories if not _excluded_directory(name) and not (folder / name).is_symlink()]
        for name in filenames:
            path = folder / name
            if path.is_symlink() or path.suffix.lower() not in allowed or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            entries.append((relative, _safe_destination(root, _relative_parts(relative))))
    return _write_deterministic_zip(entries, destination)
