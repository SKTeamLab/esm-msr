#!/usr/bin/env python3
"""Standalone, pure-stdlib environment installer invoked by the ChimeraX-ESM-MSR GUI.

Creates an isolated Python 3.11/3.12 virtual environment (using ChimeraX's bundled Python or
another selected interpreter), installs platform-appropriate PyTorch + ESM-MSR dependencies,
and verifies ``torch``, ``esm``, and ``esm_msr`` imports cleanly.

Emits structured progress markers parsed by ``ChimeraX-ESM_MSR/src/tool.py``:
  [ESM_MSR_SETUP_PROGRESS] <0..100> <message>
  [ESM_MSR_SETUP_DONE] <json payload>
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import shutil
import ssl
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROGRESS_PREFIX = "[ESM_MSR_SETUP_PROGRESS]"
DONE_PREFIX = "[ESM_MSR_SETUP_DONE]"
PORTABLE_PYTHON_RELEASE_TAG = "20261215"
PORTABLE_PYTHON_VERSION = "3.11.18"

PORTABLE_PYTHON_ASSETS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("Darwin", "arm64"): {
        "filename": "cpython-3.11.18+20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
        "sha256": "4532afc17efb9c01267f8ff8e691b5cbd7479e5dfa77c8987043c8d6124af2c8",
        "size_mb": 24.5,
    },
    ("Darwin", "x86_64"): {
        "filename": "cpython-3.11.18+20261215-x86_64-apple-darwin-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-apple-darwin-install_only_stripped.tar.gz",
        "sha256": "56b1ed9e7e9a6b70e827026058a0fdba5bbaab843df22d0da376a05a99feea15",
        "size_mb": 24.3,
    },
    ("Windows", "x86_64"): {
        "filename": "cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        "sha256": "6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e",
        "size_mb": 25.5,
    },
    ("Windows", "arm64"): {
        "filename": "cpython-3.11.18+20261215-aarch64-pc-windows-msvc-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-pc-windows-msvc-install_only_stripped.tar.gz",
        "sha256": "f4ae5677af32e6f636cfd6d28ec94a1a813c31b2d0761c0c717547a5efd7ad0e",
        "size_mb": 24.5,
    },
    ("Linux", "x86_64"): {
        "filename": "cpython-3.11.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "sha256": "5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3",
        "size_mb": 28.5,
    },
    ("Linux", "arm64"): {
        "filename": "cpython-3.11.18+20261215-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "sha256": "d7724ebe89a9e37ebd1e973f618c691dc434dd588994b41847215689a2e3bba0",
        "size_mb": 28.9,
    },
}

BACKEND_INDEX_URLS: Dict[str, str] = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu124": "https://download.pytorch.org/whl/cu124",
    "cpu": "https://download.pytorch.org/whl/cpu",
    "pypi": "",
}


def _safe_print(msg: str) -> None:
    """Print safely even on legacy Windows cp1252 consoles."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        safe = msg.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, flush=True)


def _emit_progress(pct: int, msg: str) -> None:
    _safe_print(f"{PROGRESS_PREFIX} {max(0, min(100, int(pct)))} {msg}")


def _clean_subprocess_env() -> Dict[str, str]:
    """Strip host ChimeraX/virtualenv variables so the new venv runs completely isolated."""
    env = dict(os.environ)
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONUSERBASE",
        "PYTHONPLATLIBDIR",
        "PYTHONSTARTUP",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "PYTHONNOUSERSITE",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "DYLD_FRAMEWORK_PATH",
        "LD_LIBRARY_PATH",
    ):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    return env


def _find_venv_python(env_dir: Path) -> Optional[Path]:
    for rel in (
        Path("Scripts") / "python.exe",
        Path("python.exe"),
        Path("bin") / "python",
        Path("bin") / "python3",
    ):
        cand = env_dir / rel
        if cand.is_file():
            # Preserve symlink path inside <venv>/bin so pyvenv.cfg activates properly on POSIX!
            return Path(os.path.normpath(os.path.abspath(str(cand))))
    return None


def _run_stream(cmd: List[str], *, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> int:
    _safe_print(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _safe_print(line.rstrip("\r\n"))
    return proc.wait()


def _verify_environment(venv_python: Path, env: Dict[str, str]) -> Dict[str, object]:
    probe_code = (
        "import json, sys; "
        "import numpy; "
        "import pandas; "
        "import scipy; "
        "from scipy.spatial.transform import Rotation; "
        "import torch; "
        "import peft; "
        "from Bio import PDB; "
        "import esm; "
        "from esm.utils.structure.protein_chain import ProteinChain; "
        "import esm_msr; "
        "import esm_msr.preprocess; "
        "import esm_msr.inference; "
        "cuda_ok = bool(torch.cuda.is_available()); "
        "bf16_ok = bool(cuda_ok and getattr(torch.cuda, 'is_bf16_supported', lambda: False)()); "
        "mps_ok = bool(getattr(getattr(torch, 'backends', None), 'mps', None) and torch.backends.mps.is_available()); "
        "gpu_name = torch.cuda.get_device_name(0) if cuda_ok else ''; "
        "out = {"
        "'python_version': f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}', "
        "'torch_version': getattr(torch, '__version__', ''), "
        "'scipy_version': getattr(scipy, '__version__', ''), "
        "'pandas_version': getattr(pandas, '__version__', ''), "
        "'numpy_version': getattr(numpy, '__version__', ''), "
        "'esm_version': getattr(esm, '__version__', ''), "
        "'cuda_available': cuda_ok, "
        "'bf16_supported': bf16_ok, "
        "'mps_available': mps_ok, "
        "'gpu_name': gpu_name"
        "}; "
        "print('__VERIFY_JSON__' + json.dumps(out))"
    )
    res = subprocess.run(
        [str(venv_python), "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if res.returncode != 0:
        err_txt = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Post-install import verification failed (exit={res.returncode}):\n{err_txt}")

    for line in reversed(res.stdout.splitlines()):
        if "__VERIFY_JSON__" in line:
            return json.loads(line.split("__VERIFY_JSON__", 1)[1].strip())
    raise RuntimeError(f"Verification probe did not return expected JSON marker. Output:\n{res.stdout}")


def _make_ssl_context() -> ssl.SSLContext:
    """Create an HTTPS SSLContext, preferring certifi's CA bundle when available (critical on macOS ChimeraX)."""
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _normalize_arch(machine: Optional[str] = None) -> str:
    m = (machine or platform.machine() or "").strip().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return m


def _default_portable_python_dir() -> Path:
    return (
        Path.home()
        / ".esm_msr"
        / "portable_python"
        / f"cpython-{PORTABLE_PYTHON_VERSION}+{PORTABLE_PYTHON_RELEASE_TAG}"
    )


def _find_portable_python(cache_dir: Path) -> Optional[Path]:
    for rel in (
        Path("python") / "python.exe",
        Path("python") / "bin" / "python3.11",
        Path("python") / "bin" / "python3",
        Path("python") / "bin" / "python",
    ):
        cand = cache_dir / rel
        if cand.is_file():
            return Path(os.path.normpath(os.path.abspath(str(cand))))
    return None


def _probe_python_version(py_exe: Path, env: Dict[str, str]) -> Optional[Tuple[int, int, int]]:
    try:
        res = subprocess.run(
            [str(py_exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode != 0:
            return None
        parts = res.stdout.strip().splitlines()[-1].strip().split(".")
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) >= 3 else 0)
    except Exception:
        pass
    return None


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as tf:
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(dest_dir, filter="data")
        else:
            dest_resolved = dest_dir.resolve()
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
            tf.extractall(dest_dir)


def _ensure_portable_python(
    cache_dir: Path,
    clean_env: Dict[str, str],
    *,
    local_archive: Optional[Path] = None,
    dry_run: bool = False,
) -> Optional[Path]:
    """Ensure standalone portable CPython 3.11 is available at ``cache_dir`` (atomic download + SHA-256 verify)."""
    existing = _find_portable_python(cache_dir)
    if existing is not None:
        v = _probe_python_version(existing, clean_env)
        if v is not None and v[0] == 3 and 11 <= v[1] < 13:
            _emit_progress(12, f"Reusing cached portable Python {v[0]}.{v[1]}.{v[2]}...")
            _safe_print(f"Reusing cached portable Python: {existing} (Python {v[0]}.{v[1]}.{v[2]})")
            return existing
        _safe_print(f"[WARNING] Cached portable Python at '{cache_dir}' failed version check; re-extracting.")
        shutil.rmtree(cache_dir, ignore_errors=True)

    sys_name = platform.system()
    arch = _normalize_arch()
    asset = PORTABLE_PYTHON_ASSETS.get((sys_name, arch))

    if local_archive is None and asset is None:
        raise RuntimeError(
            f"No prebuilt portable Python 3.11 archive is registered for {sys_name}/{arch}. "
            "Please select a local Python 3.11 or 3.12 interpreter via Browse..."
        )

    if dry_run and local_archive is None:
        assert asset is not None
        _emit_progress(12, f"Dry-run: would download portable Python {PORTABLE_PYTHON_VERSION} ({asset['size_mb']} MB)...")
        _safe_print(f"[DRY RUN] Planned portable Python 3.11 download: {asset['url']}")
        _safe_print(f"[DRY RUN] Expected SHA-256: {asset['sha256']}")
        _safe_print(f"[DRY RUN] Target cache dir: {cache_dir}")
        return None

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = cache_dir.parent / f".{cache_dir.name}.tmp_{os.getpid()}"
    tmp_archive = cache_dir.parent / f".{cache_dir.name}.tmp_{os.getpid()}.tar.gz"
    shutil.rmtree(staging_dir, ignore_errors=True)
    if tmp_archive.exists():
        tmp_archive.unlink()

    try:
        if local_archive is not None:
            archive_to_use = local_archive
            _emit_progress(10, f"Extracting local portable Python archive '{local_archive.name}'...")
            _safe_print(f"Using local portable Python archive: {local_archive}")
        else:
            assert asset is not None
            url = str(asset["url"])
            expected_sha = str(asset["sha256"]).lower()
            _emit_progress(
                6,
                f"Downloading portable Python {PORTABLE_PYTHON_VERSION} (~{asset['size_mb']:.0f} MB, no system Python needed)...",
            )
            _safe_print(f"Downloading: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "ChimeraX-ESM-MSR/0.5"})
            ctx = _make_ssl_context()
            hasher = hashlib.sha256()
            downloaded = 0
            last_pct = 6
            with urllib.request.urlopen(req, context=ctx, timeout=120) as resp, open(tmp_archive, "wb") as out_fh:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = 6 + int(7 * min(1.0, downloaded / total))
                        if pct > last_pct:
                            last_pct = pct
                            _emit_progress(
                                pct,
                                f"Downloading portable Python {PORTABLE_PYTHON_VERSION} "
                                f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)...",
                            )
            got_sha = hasher.hexdigest().lower()
            if expected_sha and got_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 verification failed for portable Python download (expected {expected_sha}, got {got_sha})."
                )
            _safe_print(f"SHA-256 verified OK ({got_sha[:16]}...)")
            archive_to_use = tmp_archive

        _emit_progress(13, f"Extracting portable Python {PORTABLE_PYTHON_VERSION}...")
        staging_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar_gz(archive_to_use, staging_dir)

        staged_py = _find_portable_python(staging_dir)
        if staged_py is None:
            raise RuntimeError(f"Portable Python archive did not contain python/bin/python3.11 or python/python.exe.")
        ver = _probe_python_version(staged_py, clean_env)
        if ver is None or not (ver[0] == 3 and 11 <= ver[1] < 13):
            raise RuntimeError(f"Extracted portable Python at '{staged_py}' reported unsupported version: {ver}")

        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.move(str(staging_dir), str(cache_dir))
        final_py = _find_portable_python(cache_dir)
        if final_py is None:
            raise RuntimeError(f"Portable Python missing after move to '{cache_dir}'.")
        _safe_print(f"Portable Python ready: {final_py} (Python {ver[0]}.{ver[1]}.{ver[2]})")
        return final_py
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if tmp_archive.exists():
            try:
                tmp_archive.unlink()
            except OSError:
                pass


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create and install an isolated ESM-MSR Python environment.")
    ap.add_argument("--repo_dir", required=True, help="Root directory of the esm-msr repository (contains pyproject.toml).")
    ap.add_argument("--env_dir", required=True, help="Target directory for the virtual environment (e.g. <repo>/msr_venv).")
    ap.add_argument(
        "--backend",
        choices=tuple(BACKEND_INDEX_URLS.keys()),
        default="cpu",
        help="PyTorch wheel index backend (cu128, cu126, cu124, cpu, pypi).",
    )
    ap.add_argument(
        "--download_portable_python",
        action="store_true",
        help="Download (or reuse cached) standalone portable CPython 3.11 before creating --env_dir.",
    )
    ap.add_argument(
        "--portable_python_dir",
        default="",
        help="Optional cache directory for standalone portable CPython 3.11 (default: ~/.esm_msr/portable_python/...).",
    )
    ap.add_argument(
        "--portable_python_archive",
        default="",
        help="Optional local portable Python .tar.gz archive (offline mode / testing).",
    )
    ap.add_argument(
        "--skip_venv_create",
        action="store_true",
        help="Install into an already-existing environment at --env_dir instead of running 'python -m venv'.",
    )
    ap.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate --env_dir from scratch if it already exists.",
    )
    ap.add_argument(
        "--no_editable",
        action="store_true",
        help="Install esm-msr normally ('pip install <repo>') instead of editable ('pip install -e <repo>').",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate inputs, create the venv (unless --skip_venv_create), print planned pip commands, and exit without network installs.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    args = parse_args(argv)

    _emit_progress(5, "Checking Python version and ESM-MSR repository...")
    ver = sys.version_info[:3]

    repo_dir = Path(os.path.expanduser(args.repo_dir)).resolve()
    env_dir = Path(os.path.expanduser(args.env_dir)).resolve()

    if not (repo_dir / "pyproject.toml").is_file() or not (repo_dir / "src" / "esm_msr" / "inference.py").is_file():
        _safe_print(
            f"[ERROR] Base Repo Dir '{repo_dir}' does not contain pyproject.toml and src/esm_msr/inference.py."
        )
        return 2

    if args.recreate and args.skip_venv_create:
        _safe_print("[ERROR] Cannot combine --recreate with --skip_venv_create.")
        return 2

    # Guard against accidentally wiping the repository root, home directory, or a Conda installation if --recreate is passed
    if args.recreate and env_dir in (repo_dir, Path.home().resolve(), Path(env_dir.anchor)):
        _safe_print(f"[ERROR] Refusing to recreate unsafe target path: '{env_dir}'.")
        return 2
    if args.recreate and (env_dir / "conda-meta").is_dir():
        _safe_print(
            f"[ERROR] Refusing to delete Conda environment '{env_dir}' with --recreate. "
            "Pick an isolated venv folder (e.g. <repo>/msr_venv or ~/.esm_msr/msr_venv) instead, "
            "or remove the Conda env via 'conda env remove -n <name>' first."
        )
        return 2

    clean_env = _clean_subprocess_env()
    _safe_print(f"Host Python: {sys.executable} (Python {ver[0]}.{ver[1]}.{ver[2]})")
    _safe_print(f"Platform:    {platform.system()} {platform.machine()}")
    _safe_print(f"Repository:  {repo_dir}")
    _safe_print(f"Target Env:  {env_dir}")
    _safe_print(f"PyTorch:     {args.backend} ({BACKEND_INDEX_URLS[args.backend] or 'default PyPI'})")

    # Resolve target Python 3.11-3.12 base interpreter (either host Python or auto-downloaded portable 3.11)
    base_py_exe = Path(os.path.normpath(os.path.abspath(sys.executable)))
    base_py_ver: Tuple[int, int, int] = (ver[0], ver[1], ver[2])

    if args.download_portable_python:
        portable_dir = (
            Path(os.path.expanduser(args.portable_python_dir)).resolve()
            if args.portable_python_dir
            else _default_portable_python_dir()
        )
        local_arc = Path(os.path.expanduser(args.portable_python_archive)).resolve() if args.portable_python_archive else None
        try:
            portable_py = _ensure_portable_python(
                portable_dir,
                clean_env,
                local_archive=local_arc,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            _safe_print(f"[ERROR] Could not prepare portable Python 3.11: {exc}")
            return 3
        if portable_py is None:
            # Dry-run without network download: emit planned commands and exit cleanly
            planned_vpy = env_dir / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
            index_url = BACKEND_INDEX_URLS[args.backend]
            torch_cmd = [str(planned_vpy), "-m", "pip", "install", "--prefer-binary", "torch", "torchvision", "torchaudio"]
            if index_url:
                torch_cmd += ["--index-url", index_url]
            esm_cmd = [str(planned_vpy), "-m", "pip", "install", "--prefer-binary"]
            if not args.no_editable:
                esm_cmd.append("-e")
            esm_cmd.append(str(repo_dir))
            _emit_progress(50, "Dry-run: skipping portable Python and pip network downloads...")
            _safe_print("[DRY RUN] Planned PyTorch install: " + " ".join(torch_cmd))
            _safe_print("[DRY RUN] Planned ESM-MSR install: " + " ".join(esm_cmd))
            _emit_progress(100, "Dry-run environment setup complete.")
            payload = {
                "ok": True,
                "dry_run": True,
                "portable_python": True,
                "python_path": str(planned_vpy),
                "env_dir": str(env_dir),
                "backend": args.backend,
                "cuda_available": False,
                "bf16_supported": False,
                "mps_available": False,
            }
            _safe_print(f"{DONE_PREFIX} {json.dumps(payload)}")
            return 0
        base_py_exe = portable_py
        probed = _probe_python_version(base_py_exe, clean_env)
        if probed is not None:
            base_py_ver = probed
    elif not args.skip_venv_create and not (ver[0] == 3 and 11 <= ver[1] < 13):
        _safe_print(
            f"[ERROR] ESM-MSR requires Python 3.11 or 3.12, but installer was launched with "
            f"Python {ver[0]}.{ver[1]}.{ver[2]} ({sys.executable}). "
            "Pass --download_portable_python to auto-download standalone Python 3.11."
        )
        return 2

    # Step 1: Create or locate virtual environment
    if args.skip_venv_create:
        _emit_progress(15, f"Using existing environment at {env_dir}...")
        venv_python = _find_venv_python(env_dir)
        if venv_python is None:
            _safe_print(f"[ERROR] No Python executable found inside existing environment '{env_dir}'.")
            return 3
        v_exist = _probe_python_version(venv_python, clean_env)
        if v_exist is not None and not (v_exist[0] == 3 and 11 <= v_exist[1] < 13):
            _safe_print(
                f"[ERROR] Existing environment '{env_dir}' uses Python {v_exist[0]}.{v_exist[1]}.{v_exist[2]}, "
                "but ESM-MSR requires Python 3.11 or 3.12."
            )
            return 2
    else:
        if args.recreate and env_dir.exists():
            _emit_progress(14, f"Removing existing environment at {env_dir}...")
            shutil.rmtree(env_dir)
        venv_python = _find_venv_python(env_dir)
        if venv_python is None:
            _emit_progress(16, f"Creating isolated Python {base_py_ver[0]}.{base_py_ver[1]} virtual environment...")
            env_dir.parent.mkdir(parents=True, exist_ok=True)
            rc = _run_stream([str(base_py_exe), "-m", "venv", str(env_dir)], env=clean_env)
            if rc != 0:
                _safe_print(f"[ERROR] Failed creating virtual environment (exit={rc}).")
                return rc or 4
            venv_python = _find_venv_python(env_dir)
            if venv_python is None:
                _safe_print(f"[ERROR] Virtual environment created, but Python executable not found under '{env_dir}'.")
                return 4
        else:
            if (env_dir / "conda-meta").is_dir():
                _safe_print(
                    f"[WARNING] Target '{env_dir}' is an existing Conda environment. "
                    "Installing pip packages into an existing Conda env can cause conda/pip conflicts "
                    "(e.g. SciPy/OpenMM ABI mismatches). Prefer a clean isolated venv folder."
                )
            _emit_progress(16, f"Reusing existing virtual environment at {env_dir}...")

    # Verify pip exists inside the venv (bootstrap via ensurepip if needed)
    pip_check = subprocess.run(
        [str(venv_python), "-m", "pip", "--version"],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    if pip_check.returncode != 0:
        _emit_progress(18, "Bootstrapping pip inside virtual environment (ensurepip)...")
        rc = _run_stream([str(venv_python), "-m", "ensurepip", "--upgrade"], env=clean_env)
        if rc != 0:
            _safe_print(f"[ERROR] Could not bootstrap pip inside '{env_dir}' (exit={rc}).")
            return rc or 5

    index_url = BACKEND_INDEX_URLS[args.backend]
    # Use --prefer-binary so pip never falls back to compiling newer C-extension sdists (which
    # would invoke /usr/bin/clang on macOS and trigger the Command Line Developer Tools popup).
    torch_cmd = [str(venv_python), "-m", "pip", "install", "--prefer-binary", "torch", "torchvision", "torchaudio"]
    if index_url:
        torch_cmd += ["--index-url", index_url]
    esm_cmd = [str(venv_python), "-m", "pip", "install", "--prefer-binary"]
    if not args.no_editable:
        esm_cmd.append("-e")
    esm_cmd.append(str(repo_dir))

    if args.dry_run:
        _emit_progress(50, "Dry-run: skipping network downloads...")
        _safe_print("[DRY RUN] Planned PyTorch install: " + " ".join(torch_cmd))
        _safe_print("[DRY RUN] Planned ESM-MSR install: " + " ".join(esm_cmd))
        _emit_progress(100, "Dry-run environment setup complete.")
        payload = {
            "ok": True,
            "dry_run": True,
            "python_path": str(venv_python),
            "env_dir": str(env_dir),
            "backend": args.backend,
            "cuda_available": False,
            "bf16_supported": False,
            "mps_available": False,
        }
        _safe_print(f"{DONE_PREFIX} {json.dumps(payload)}")
        return 0

    # Step 2: Upgrade pip / setuptools / wheel
    _emit_progress(25, "Upgrading pip, setuptools, and wheel...")
    rc = _run_stream(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        env=clean_env,
    )
    if rc != 0:
        _safe_print(f"[ERROR] Failed upgrading pip/setuptools/wheel (exit={rc}).")
        return rc or 6

    # Step 3: Install PyTorch for the selected hardware backend
    _emit_progress(45, f"Installing PyTorch ({args.backend}) — this may take 1–4 minutes...")
    rc = _run_stream(torch_cmd, env=clean_env)
    if rc != 0:
        _safe_print(f"[ERROR] PyTorch installation failed (exit={rc}). Check internet access or try another CUDA/CPU backend.")
        return rc or 7

    # Step 4: Install ESM-MSR and all core dependencies
    _emit_progress(75, "Installing ESM-MSR and core scientific dependencies...")
    rc = _run_stream(esm_cmd, cwd=repo_dir, env=clean_env)
    if rc != 0:
        _safe_print(f"[ERROR] ESM-MSR package installation failed (exit={rc}).")
        return rc or 8

    # Step 5: Verify imports and hardware acceleration
    _emit_progress(95, "Verifying torch, esm, and esm_msr imports...")
    try:
        verify_info = _verify_environment(venv_python, clean_env)
    except Exception as exc:
        _safe_print(f"[ERROR] {exc}")
        return 9

    _safe_print(
        f"Verified: torch {verify_info.get('torch_version')} | "
        f"cuda={verify_info.get('cuda_available')} | "
        f"bf16={verify_info.get('bf16_supported')} | "
        f"mps={verify_info.get('mps_available')} | "
        f"esm={verify_info.get('esm_version')}"
    )
    _emit_progress(100, "ESM-MSR environment setup complete!")
    payload = {
        "ok": True,
        "dry_run": False,
        "python_path": str(venv_python),
        "env_dir": str(env_dir),
        "backend": args.backend,
        **verify_info,
    }
    _safe_print(f"{DONE_PREFIX} {json.dumps(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
