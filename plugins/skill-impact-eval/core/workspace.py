"""Pre-turn workspace snapshotting, isolated control sandboxes, turn-only diffs, and verifiers."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

SKIP_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    "target",
})

MAX_SNAPSHOT_FILE_BYTES = 25 * 1024 * 1024  # 25 MB per file cap
MAX_DIFF_FILE_BYTES = 512 * 1024  # 512 KB for text unified diff


def _run_git(args: list[str], cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_git_repo_with_head(cwd: Path) -> tuple[bool, Path | None, str | None]:
    top = _run_git(["rev-parse", "--show-toplevel"], cwd)
    if top.returncode != 0:
        return False, None, None
    git_root = Path(top.stdout.decode("utf-8", errors="replace").strip()).resolve()
    head = _run_git(["rev-parse", "--verify", "HEAD"], git_root)
    if head.returncode != 0:
        return False, git_root, None
    head_sha = head.stdout.decode("utf-8", errors="replace").strip()
    return True, git_root, head_sha


def _iter_workspace_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        base = Path(dirpath)
        for fn in sorted(filenames):
            p = base / fn
            if p.is_symlink() or not p.is_file():
                continue
            try:
                if p.stat().st_size > MAX_SNAPSHOT_FILE_BYTES:
                    continue
            except OSError:
                continue
            files.append(p)
    return files


def _git_visible_files(git_root: Path) -> list[str]:
    proc = _run_git(["ls-files", "-z", "--cached", "--others", "--exclude-standard"], git_root)
    if proc.returncode != 0:
        return []
    out: list[str] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="replace")
        if any(part in SKIP_DIRS for part in Path(rel).parts):
            continue
        p = git_root / rel
        if p.is_file() and not p.is_symlink():
            try:
                if p.stat().st_size <= MAX_SNAPSHOT_FILE_BYTES:
                    out.append(rel)
            except OSError:
                pass
    return sorted(set(out))


def capture_pre_turn_snapshot(cwd: str | Path, snapshot_dir: str | Path) -> dict[str, Any]:
    """Capture fast pre-turn workspace state so control fork runs on identical bytes."""
    cwd_path = Path(cwd).expanduser().resolve()
    snap = Path(snapshot_dir).expanduser().resolve()
    snap.mkdir(parents=True, exist_ok=True)

    has_git, git_root, head_sha = _is_git_repo_with_head(cwd_path)

    if has_git and git_root is not None and head_sha:
        try:
            rel_cwd = str(cwd_path.relative_to(git_root))
        except ValueError:
            rel_cwd = "."

        diff_proc = _run_git(["diff", "--binary", "HEAD"], git_root)
        (snap / "tracked.patch").write_bytes(diff_proc.stdout if diff_proc.returncode == 0 else b"")

        # Capture exact pre-turn bytes of modified tracked files and untracked files
        dirty_proc = _run_git(["status", "--porcelain=v1", "-z"], git_root)
        untracked_files: list[str] = []
        overlay_dir = snap / "pre_turn_overlay"
        overlay_dir.mkdir(exist_ok=True)
        overlay_manifest: dict[str, str | None] = {}

        entries = dirty_proc.stdout.split(b"\x00") if dirty_proc.returncode == 0 else []
        idx = 0
        while idx < len(entries):
            raw = entries[idx]
            idx += 1
            if not raw or len(raw) < 4:
                continue
            status_code = raw[:2].decode("utf-8", errors="replace")
            rel_path = raw[3:].decode("utf-8", errors="replace")
            if status_code[0] in ("R", "C") or status_code[1] in ("R", "C"):
                # Next entry is original path in porcelain -z
                if idx < len(entries):
                    idx += 1
            full = git_root / rel_path
            if status_code == "??":
                if full.is_file() and not full.is_symlink():
                    try:
                        if full.stat().st_size <= MAX_SNAPSHOT_FILE_BYTES:
                            untracked_files.append(rel_path)
                    except OSError:
                        pass
            if full.is_file() and not full.is_symlink():
                try:
                    data = full.read_bytes()
                    if len(data) <= MAX_SNAPSHOT_FILE_BYTES:
                        dest = overlay_dir / rel_path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        overlay_manifest[rel_path] = _sha256_bytes(data)
                except OSError:
                    pass
            elif not full.exists():
                overlay_manifest[rel_path] = None  # Deleted before turn start

        tar_path = snap / "untracked.tar"
        with tarfile.open(tar_path, "w") as tf:
            for rel_path in sorted(set(untracked_files)):
                full = git_root / rel_path
                if full.is_file():
                    tf.add(str(full), arcname=rel_path)

        # Record pre-turn file hash manifest of visible repo files for fast turn-only diffing
        file_hashes: dict[str, str] = {}
        for rel in _git_visible_files(git_root):
            try:
                file_hashes[rel] = _sha256_bytes((git_root / rel).read_bytes())
            except OSError:
                pass

        meta = {
            "mode": "git",
            "cwd": str(cwd_path),
            "git_root": str(git_root),
            "rel_cwd": rel_cwd,
            "head_sha": head_sha,
            "untracked_count": len(untracked_files),
            "overlay_manifest": overlay_manifest,
            "file_hashes": file_hashes,
            "captured_at": time.time(),
        }
        (snap / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    # Non-Git or unborn HEAD fallback: copy filtered directory tree
    tree_dir = snap / "tree"
    tree_dir.mkdir(exist_ok=True)
    file_hashes = {}
    for p in _iter_workspace_files(cwd_path):
        rel = str(p.relative_to(cwd_path))
        dest = tree_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = p.read_bytes()
        dest.write_bytes(data)
        file_hashes[rel] = _sha256_bytes(data)

    meta = {
        "mode": "tree",
        "cwd": str(cwd_path),
        "git_root": None,
        "rel_cwd": ".",
        "head_sha": None,
        "file_hashes": file_hashes,
        "captured_at": time.time(),
    }
    (snap / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _load_pre_turn_bytes(snapshot_dir: Path, meta: dict[str, Any], rel_path: str) -> bytes | None:
    if meta.get("mode") == "tree":
        p = snapshot_dir / "tree" / rel_path
        return p.read_bytes() if p.is_file() else None

    overlay_manifest = meta.get("overlay_manifest") or {}
    if rel_path in overlay_manifest:
        if overlay_manifest[rel_path] is None:
            return None
        p = snapshot_dir / "pre_turn_overlay" / rel_path
        return p.read_bytes() if p.is_file() else None

    git_root = Path(meta["git_root"])
    head_sha = meta["head_sha"]
    proc = _run_git(["show", f"{head_sha}:{rel_path}"], git_root)
    if proc.returncode == 0:
        return proc.stdout
    return None


def materialize_control_sandbox(snapshot_dir: str | Path, sandbox_root: str | Path) -> dict[str, Any]:
    """Create an isolated pre-turn workspace sandbox for the control fork."""
    snap = Path(snapshot_dir).expanduser().resolve()
    meta = json.loads((snap / "metadata.json").read_text(encoding="utf-8"))
    sandbox = Path(sandbox_root).expanduser().resolve()
    if sandbox.exists():
        shutil.rmtree(sandbox, ignore_errors=True)
    sandbox.parent.mkdir(parents=True, exist_ok=True)

    if meta.get("mode") == "git" and meta.get("git_root") and meta.get("head_sha"):
        git_root = Path(meta["git_root"])
        head_sha = meta["head_sha"]
        wt = _run_git(["worktree", "add", "--detach", str(sandbox), head_sha], git_root)
        used_worktree = wt.returncode == 0
        if not used_worktree:
            # Fallback to local clone if worktree add fails (e.g., locked repo)
            clone = _run_git(["clone", "--quiet", str(git_root), str(sandbox)], git_root.parent)
            if clone.returncode == 0:
                _run_git(["checkout", "--quiet", "--detach", head_sha], sandbox)
            else:
                sandbox.mkdir(parents=True, exist_ok=True)
                for p in _iter_workspace_files(git_root):
                    rel = p.relative_to(git_root)
                    dest = sandbox / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)

        patch_file = snap / "tracked.patch"
        if patch_file.is_file() and patch_file.stat().st_size > 0:
            _run_git(["apply", "--binary", "--whitespace=nowarn", str(patch_file)], sandbox)

        tar_file = snap / "untracked.tar"
        if tar_file.is_file() and tar_file.stat().st_size > 0:
            with tarfile.open(tar_file, "r") as tf:
                for member in tf.getmembers():
                    member_path = (sandbox / member.name).resolve()
                    try:
                        member_path.relative_to(sandbox)
                    except ValueError:
                        continue
                    tf.extract(member, path=str(sandbox))

        rel_cwd = meta.get("rel_cwd") or "."
        sandbox_cwd = (sandbox / rel_cwd).resolve()
        sandbox_cwd.mkdir(parents=True, exist_ok=True)
        return {
            "sandbox_root": str(sandbox),
            "sandbox_cwd": str(sandbox_cwd),
            "used_worktree": used_worktree,
            "mode": "git",
        }

    # Tree mode
    tree_src = snap / "tree"
    if tree_src.is_dir():
        shutil.copytree(tree_src, sandbox)
    else:
        sandbox.mkdir(parents=True, exist_ok=True)
    return {
        "sandbox_root": str(sandbox),
        "sandbox_cwd": str(sandbox),
        "used_worktree": False,
        "mode": "tree",
    }


def cleanup_control_sandbox(snapshot_dir: str | Path, sandbox_info: dict[str, Any]) -> None:
    """Cleanly remove detached git worktree registration and temp sandbox directory."""
    snap = Path(snapshot_dir).expanduser().resolve()
    sandbox_root = Path(sandbox_info["sandbox_root"])
    if sandbox_info.get("used_worktree"):
        meta_path = snap / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("git_root"):
                git_root = Path(meta["git_root"])
                _run_git(["worktree", "remove", "--force", str(sandbox_root)], git_root)
                _run_git(["worktree", "prune"], git_root)
    if sandbox_root.exists():
        shutil.rmtree(sandbox_root, ignore_errors=True)


def capture_post_turn_diff(snapshot_dir: str | Path, target_root: str | Path) -> dict[str, Any]:
    """Compute exact turn-only unified diff between pre-turn snapshot and target_root."""
    snap = Path(snapshot_dir).expanduser().resolve()
    meta = json.loads((snap / "metadata.json").read_text(encoding="utf-8"))
    target = Path(target_root).expanduser().resolve()

    pre_hashes: dict[str, str] = meta.get("file_hashes") or {}
    if meta.get("mode") == "git" and (target / ".git").exists():
        cur_rels = _git_visible_files(target)
    else:
        cur_rels = [str(p.relative_to(target)) for p in _iter_workspace_files(target)]

    cur_hashes: dict[str, str] = {}
    for rel in cur_rels:
        try:
            cur_hashes[rel] = _sha256_bytes((target / rel).read_bytes())
        except OSError:
            pass

    all_paths = sorted(set(pre_hashes.keys()) | set(cur_hashes.keys()))
    changed_files: list[str] = []
    patch_chunks: list[str] = []
    insertions = 0
    deletions = 0

    for rel in all_paths:
        old_h = pre_hashes.get(rel)
        new_h = cur_hashes.get(rel)
        if old_h == new_h:
            continue
        changed_files.append(rel)
        old_bytes = _load_pre_turn_bytes(snap, meta, rel) if old_h is not None else None
        new_bytes = (target / rel).read_bytes() if new_h is not None and (target / rel).is_file() else None

        if (old_bytes and (b"\x00" in old_bytes or len(old_bytes) > MAX_DIFF_FILE_BYTES)) or (
            new_bytes and (b"\x00" in new_bytes or len(new_bytes) > MAX_DIFF_FILE_BYTES)
        ):
            patch_chunks.append(f"--- a/{rel}\n+++ b/{rel}\nBinary or oversized file changed\n")
            continue

        old_lines = (old_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)) if old_bytes else []
        new_lines = (new_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)) if new_bytes else []
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel}" if old_bytes is not None else "/dev/null",
                tofile=f"b/{rel}" if new_bytes is not None else "/dev/null",
            )
        )
        for line in diff_lines:
            if line.startswith("+") and not line.startswith("+++"):
                insertions += 1
            elif line.startswith("-") and not line.startswith("---"):
                deletions += 1
        if diff_lines:
            patch_chunks.append("".join(diff_lines))

    return {
        "files_changed": changed_files,
        "file_count": len(changed_files),
        "insertions": insertions,
        "deletions": deletions,
        "patch_text": "\n".join(patch_chunks),
    }


def run_verifiers(
    workspace_cwd: str | Path,
    verify_commands: list[str],
    timeout_sec: int = 120,
    isolate_copy: bool = False,
) -> dict[str, Any]:
    """Run deterministic verification commands (tests, linters, typechecks)."""
    if not verify_commands:
        return {"ran": False, "all_passed": None, "commands": []}

    src = Path(workspace_cwd).expanduser().resolve()
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    run_cwd = src
    if isolate_copy:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="skill-eval-verify-")
        run_cwd = Path(temp_dir_obj.name) / "ws"
        shutil.copytree(
            src,
            run_cwd,
            ignore=shutil.ignore_patterns(".git", "node_modules", ".venv", "venv", "__pycache__"),
        )

    results: list[dict[str, Any]] = []
    all_passed = True
    try:
        for cmd in verify_commands:
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(run_cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_sec,
                    text=True,
                    check=False,
                )
                passed = proc.returncode == 0
                if not passed:
                    all_passed = False
                results.append({
                    "command": cmd,
                    "exit_code": proc.returncode,
                    "passed": passed,
                    "duration_ms": int((time.monotonic() - started) * 1000),
                    "stdout_tail": (proc.stdout or "")[-2000:],
                    "stderr_tail": (proc.stderr or "")[-2000:],
                })
            except subprocess.TimeoutExpired:
                all_passed = False
                results.append({
                    "command": cmd,
                    "exit_code": 124,
                    "passed": False,
                    "duration_ms": int((time.monotonic() - started) * 1000),
                    "stdout_tail": "",
                    "stderr_tail": f"Command timed out after {timeout_sec}s",
                })
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()

    return {
        "ran": True,
        "all_passed": all_passed,
        "commands": results,
    }
