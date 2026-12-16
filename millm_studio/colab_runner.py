"""Orquestador mejorado para Google Colab CLI (streaming en vivo y descarga por fragmentos)."""

import hashlib
import inspect
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, List, Optional, Sequence


def _supports_timeout_kw(fn: Any) -> bool:
    """Comprueba si subprocess.run (o su mock side_effect) acepta el argumento timeout."""
    target = getattr(fn, "side_effect", None)
    check_fn = target if callable(target) else fn
    try:
        sig = inspect.signature(check_fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return "timeout" in sig.parameters


def default_colab_exe() -> str:
    """Ruta por defecto a colab.exe; configurable con la variable COLAB_EXE."""
    env = os.environ.get("COLAB_EXE", "").strip()
    if env:
        return env
    home = os.path.expanduser("~")
    return os.path.join(
        home, ".gemini", "antigravity", "scratch", "minimind-colab", ".venv", "Scripts", "colab.exe"
    )


DEFAULT_COLAB_EXE = default_colab_exe()


def find_colab_exe() -> Optional[str]:
    candidates: List[str] = []
    env = os.environ.get("COLAB_EXE", "").strip()
    if env:
        candidates.append(env)
    candidates.append(DEFAULT_COLAB_EXE)
    candidates.append(default_colab_exe())
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return shutil.which("colab") or shutil.which("colab.exe")


def sha256_file(path: str, buf_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(buf_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def reassemble_chunks(part_paths: Sequence[str], out_path: str, buf_size: int = 1024 * 1024) -> int:
    """Combina archivos .partN en streaming para consumir muy poca RAM local."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    total_bytes = 0
    with open(out_path, "wb") as fout:
        for p in part_paths:
            with open(p, "rb") as fin:
                while True:
                    chunk = fin.read(buf_size)
                    if not chunk:
                        break
                    fout.write(chunk)
                    total_bytes += len(chunk)
    return total_bytes


def exec_streaming(session: str, script_path: str, timeout: int = 0) -> int:
    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")
    timeout_s = max(0.0, float(timeout))
    timeout_arg = str(int(timeout_s)) if timeout_s.is_integer() else str(timeout_s)
    cmd = [colab, "exec", "-s", session, "--timeout", timeout_arg, "-f", script_path]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if proc.stdout is None:
        return proc.wait()
    lines: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader() -> None:
        try:
            for line in proc.stdout:
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    deadline = time.monotonic() + timeout_s if timeout_s > 0 else None
    timed_out = False
    while True:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                timed_out = True
                break
        else:
            line = lines.get()
        if line is None:
            break
        print(line, end="", flush=True)

    if timed_out:
        print(
            f"\n>>> [colab_runner] Tiempo límite local de {timeout_s:g}s agotado; terminando proceso...",
            flush=True,
        )
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        return 124

    try:
        return proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        return 124


def exec_code(session: str, python_code: str, timeout: int = 120) -> str:
    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")
    if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) < 0.0:
        raise ValueError(f"timeout inválido: {timeout!r}.")
    timeout_s = float(timeout)
    timeout_arg = str(int(timeout_s)) if timeout_s.is_integer() else str(timeout_s)
    local_timeout = timeout_s if timeout_s > 0.0 else None

    fd, tmp_path = tempfile.mkstemp(prefix="millm_exec_", suffix=".py")
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(python_code)
        cmd = [colab, "exec", "-s", session, "--timeout", timeout_arg, "-f", tmp_path]
        run_kwargs = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "check": True,
        }
        if local_timeout is not None and _supports_timeout_kw(subprocess.run):
            run_kwargs["timeout"] = local_timeout
        proc = subprocess.run(cmd, **run_kwargs)
        return proc.stdout
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def download_chunked(
    session: str,
    remote_base_path: str,
    local_out_path: str,
    num_parts: int,
    expected_sha256: Optional[str] = None,
    timeout: Optional[int] = 240,
) -> int:
    if isinstance(num_parts, bool) or int(num_parts) < 0:
        raise ValueError(f"num_parts inválido: {num_parts!r}.")
    num_parts = int(num_parts)
    timeout_val: Optional[float] = None
    if timeout is not None:
        if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) < 0.0:
            raise ValueError(f"timeout inválido en download_chunked: {timeout!r}.")
        if float(timeout) > 0.0:
            timeout_val = float(timeout)

    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")
    part_locals = []
    try:
        for idx in range(num_parts):
            r_part = f"{remote_base_path}.part{idx}"
            l_part = f"{local_out_path}.part{idx}"
            run_kwargs = {"check": True}
            if timeout_val is not None and _supports_timeout_kw(subprocess.run):
                run_kwargs["timeout"] = timeout_val
            subprocess.run([colab, "download", "-s", session, r_part, l_part], **run_kwargs)
            part_locals.append(l_part)
        total = reassemble_chunks(part_locals, local_out_path)
        if expected_sha256:
            expected = expected_sha256.strip().lower()
            actual = sha256_file(local_out_path)
            if actual != expected:
                if os.path.exists(local_out_path):
                    os.remove(local_out_path)
                raise ValueError(
                    f"SHA-256 no coincide para '{local_out_path}': esperado {expected}, obtenido {actual}."
                )
        return total
    finally:
        for lp in part_locals:
            if os.path.exists(lp):
                os.remove(lp)


def upload_chunked(
    session: str,
    local_path: str,
    remote_base_path: str,
    chunk_mb: float = 2,
    retries: int = 5,
    timeout: int = 120,
) -> int:
    """Sube un archivo en fragmentos <= chunk_mb MB con reintentos, reensambla y verifica SHA-256 en Colab."""
    src_path = os.fspath(local_path)
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"No se encontró el archivo local '{src_path}'.")
    if isinstance(chunk_mb, bool) or not math.isfinite(float(chunk_mb)) or float(chunk_mb) <= 0.0:
        raise ValueError(f"chunk_mb debe ser > 0, recibido {chunk_mb!r}.")
    if isinstance(retries, bool) or int(retries) < 1:
        raise ValueError(f"retries debe ser >= 1, recibido {retries!r}.")
    if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) <= 0.0:
        raise ValueError(f"timeout debe ser > 0, recibido {timeout!r}.")

    max_retries = int(retries)
    timeout_val = float(timeout)
    chunk_bytes = max(1, int(float(chunk_mb) * 1024 * 1024))
    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")

    total_size = os.path.getsize(src_path)
    expected_sha = sha256_file(src_path)
    buf_size = min(1024 * 1024, chunk_bytes)
    num_parts = 0

    with tempfile.TemporaryDirectory(prefix="millm_upload_") as tmp:
        with open(src_path, "rb") as fin:
            while True:
                part_local = os.path.join(tmp, f"chunk.part{num_parts}")
                written = 0
                with open(part_local, "wb") as fout:
                    while written < chunk_bytes:
                        block = fin.read(min(buf_size, chunk_bytes - written))
                        if not block:
                            break
                        fout.write(block)
                        written += len(block)
                if written == 0 and num_parts > 0:
                    os.remove(part_local)
                    break

                r_part = f"{remote_base_path}.part{num_parts}"
                cmd = [colab, "upload", part_local, r_part, "-s", session]
                last_exc: Optional[BaseException] = None
                for attempt in range(1, max_retries + 1):
                    try:
                        run_kwargs = {"check": True}
                        if _supports_timeout_kw(subprocess.run):
                            run_kwargs["timeout"] = timeout_val
                        subprocess.run(cmd, **run_kwargs)
                        last_exc = None
                        break
                    except (subprocess.SubprocessError, OSError) as exc:
                        last_exc = exc
                        if attempt < max_retries:
                            time.sleep(min(2.0, 0.25 * attempt))
                if last_exc is not None:
                    raise last_exc

                if os.path.exists(part_local):
                    os.remove(part_local)
                num_parts += 1
                if written == 0:
                    break

    reassemble_code = (
        "import hashlib, os\n"
        f"raw_base = {remote_base_path!r}\n"
        f"num_parts = {num_parts}\n"
        f"expected = {expected_sha!r}\n"
        "if raw_base.startswith('/'):\n"
        "    fs_base = raw_base\n"
        "elif raw_base.startswith('content/'):\n"
        "    fs_base = '/' + raw_base\n"
        "else:\n"
        "    fs_base = '/content/' + raw_base.lstrip('/')\n"
        "parent = os.path.dirname(fs_base)\n"
        "if parent:\n"
        "    os.makedirs(parent, exist_ok=True)\n"
        "tmp_out = fs_base + '.tmp'\n"
        "h = hashlib.sha256()\n"
        "total = 0\n"
        "with open(tmp_out, 'wb') as fout:\n"
        "    for idx in range(num_parts):\n"
        "        p = f'{fs_base}.part{idx}'\n"
        "        with open(p, 'rb') as fin:\n"
        "            while True:\n"
        "                b = fin.read(1 << 20)\n"
        "                if not b:\n"
        "                    break\n"
        "                fout.write(b)\n"
        "                h.update(b)\n"
        "                total += len(b)\n"
        "actual = h.hexdigest()\n"
        "if actual != expected:\n"
        "    if os.path.exists(tmp_out):\n"
        "        os.remove(tmp_out)\n"
        "    raise ValueError(f'SHA-256 mismatch: {actual} != {expected}')\n"
        "os.replace(tmp_out, fs_base)\n"
        "for idx in range(num_parts):\n"
        "    p = f'{fs_base}.part{idx}'\n"
        "    if os.path.exists(p):\n"
        "        os.remove(p)\n"
        "print(f'UPLOAD_OK bytes={total} sha256={actual}')\n"
    )
    out = exec_code(session, reassemble_code, timeout=int(math.ceil(timeout_val)))
    if "UPLOAD_OK" not in out or expected_sha not in out:
        raise RuntimeError(
            f"Fallo al reensamblar o verificar SHA-256 remoto para '{remote_base_path}': {out.strip()}"
        )
    return total_size


def status(session: str) -> int:
    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")
    return subprocess.run([colab, "status", "-s", session]).returncode


def stop_session(session: str) -> int:
    colab = find_colab_exe()
    if not colab:
        raise FileNotFoundError("No se encontró google-colab-cli (colab.exe).")
    return subprocess.run([colab, "stop", "-s", session]).returncode
