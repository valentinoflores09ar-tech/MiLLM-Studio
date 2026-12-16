"""Utilidades compartidas por las recetas de entrenamiento de MiLLM-Studio.

Solo usa la biblioteca estandar. Cada script ``NN_*.py`` de ``training_scripts/``
importa este modulo (Python agrega la carpeta del script a ``sys.path`` al ejecutarlo).

Que resuelve:

- La raiz del repo: variable ``MILLM_REPO``, carpeta padre de ``training_scripts/``
  o el directorio actual (y sus padres).
- El ``PYTHONPATH`` y la ejecucion de ``python -m millm_studio ...`` via subprocess.
- El modo ``--dry_run``: imprime comandos y acciones sin tocar el disco.
- La validacion de archivos requeridos y la preparacion de ``work_dirs`` de
  especialistas con enlaces simbolicos (o copias) a ``tokenizer.json``, ``data/``
  y ``out/millm_pretrain_fp16.pt`` para no pisar la base ni compartir ``out/``.
- Los nombres logicos de artefactos Branch-Train-Merge: ``base``, ``chat``,
  ``code1``, ``code2``, ``reason_corto``, ``reason_largo`` y ``reason``.

Convencion de ``work_dirs`` en Colab (todo cuelga de ``/content``):

- ``/content/mi_llm``            -> base 53M + chat SFT (millm_pretrain_fp16.pt, millm_sft_fp16.pt)
- ``/content/millm_code``        -> Especialista de codigo 1 (SFT Python/JS/HTML)
- ``/content/millm_code_grpo``   -> Especialista de codigo 2 (SFT problemas + GRPO)
- ``/content/millm_reason``      -> Razonamiento R1 corto / largo
- ``/content/millm_abl_*``       -> Ablaciones de pre-entrenamiento
- ``/content/millm_smoke``       -> Smoke test del pipeline
"""

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WORK_ROOT = "/content"
RESUME_PRETRAIN = "pretrain_resume.pt"
RESUME_SFT = "sft_resume.pt"

# nombre logico -> (subcarpeta dentro de work_root, ruta relativa dentro del work_dir)
ARTIFACTS: Dict[str, tuple] = {
    "base": ("mi_llm", "out/millm_pretrain_fp16.pt"),
    "chat": ("mi_llm", "out/millm_sft_fp16.pt"),
    "code1": ("millm_code", "out/millm_sft_fp16.pt"),
    "code2": ("millm_code_grpo", "out/millm_grpo_fp16.pt"),
    "reason_corto": ("millm_reason", "out/millm_reason_corto_fp16.pt"),
    "reason_largo": ("millm_reason", "out/millm_reason_largo_fp16.pt"),
}

# Nombres planos sugeridos al descargar los .pt a la PC para los scripts de merge.
LOCAL_NAMES: Dict[str, str] = {
    "base": "millm_pretrain_fp16.pt",
    "chat": "millm_sft_fp16.pt",
    "code1": "millm_code_sft_fp16.pt",
    "code2": "millm_code_grpo_fp16.pt",
    "reason": "millm_reason_largo_fp16.pt",
    "reason_largo": "millm_reason_largo_fp16.pt",
    "reason_corto": "millm_reason_corto_fp16.pt",
}


# --------------------------------------------------------------------------- #
# Salida UTF-8 y utilidades de consola
# --------------------------------------------------------------------------- #

def utf8_stdout() -> None:
    """Fuerza salida UTF-8 (util en PowerShell/Windows con cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def print_header(title: str) -> None:
    print("")
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)


def warn(message: str) -> None:
    print(f"AVISO: {message}", flush=True)


def fail(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def make_parser(description: str) -> argparse.ArgumentParser:
    """Parser base con ayuda legible; recorda usar ``parse_known_args()``."""
    return argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def add_dry_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Imprime los comandos y acciones sin ejecutarlos ni modificar el disco.",
    )


# --------------------------------------------------------------------------- #
# Raiz del repo, entorno y ejecucion de comandos
# --------------------------------------------------------------------------- #

def _is_repo_root(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "millm_studio", "cli.py"))


def find_repo_root() -> str:
    """Resuelve la raiz del repo: MILLM_REPO, padre de training_scripts/, cwd o sus padres."""
    candidates: List[str] = []
    env = os.environ.get("MILLM_REPO", "").strip()
    if env:
        candidates.append(os.path.abspath(env))
    candidates.append(os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir)))
    cwd = os.path.abspath(os.getcwd())
    candidates.append(cwd)
    current = cwd
    while True:
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
        candidates.append(current)
    for candidate in candidates:
        if _is_repo_root(candidate):
            return candidate
    return os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))


REPO_ROOT = find_repo_root()


def check_repo(dry_run: bool = False) -> None:
    """Avisa/aborta si no se encuentra el paquete ``millm_studio``."""
    if _is_repo_root(REPO_ROOT):
        return
    message = (
        f"No se encontro el paquete millm_studio en {REPO_ROOT}. "
        "Subi millm_studio/ a /content (junto a training_scripts/) o defini MILLM_REPO=/ruta/al/repo."
    )
    if dry_run:
        print(f"[dry-run] Aviso: {message}", flush=True)
        return
    fail(message)


def build_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Copia el entorno y antepone REPO_ROOT al PYTHONPATH."""
    env = os.environ.copy()
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = REPO_ROOT if not old else REPO_ROOT + os.pathsep + old
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if extra:
        env.update(extra)
    return env


def run_cmd(
    cmd: Sequence[str],
    dry_run: bool = False,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> None:
    """Imprime y ejecuta un comando; con ``dry_run`` solo lo imprime."""
    parts = [str(item) for item in cmd]
    print(f">>> {shlex.join(parts)}", flush=True)
    if dry_run:
        print("    [dry-run] comando no ejecutado", flush=True)
        return
    try:
        subprocess.run(parts, cwd=cwd or REPO_ROOT, env=env or build_env(), check=True)
    except FileNotFoundError as exc:
        fail(f"no se encontro el ejecutable: {exc}")
    except subprocess.CalledProcessError as exc:
        fail(f"el comando fallo con codigo {exc.returncode}", code=int(exc.returncode) or 1)


def run_millm(
    args: Sequence[str],
    dry_run: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    """Ejecuta ``python -m millm_studio <args>`` desde la raiz del repo."""
    cmd = [sys.executable, "-m", "millm_studio"] + [str(item) for item in args]
    run_cmd(cmd, dry_run=dry_run, cwd=REPO_ROOT, env=build_env(extra_env))


def run_millm_module(
    module: str,
    args: Sequence[str],
    dry_run: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    """Ejecuta ``python -m <module> <args>`` (util para modulos sin subcomando)."""
    cmd = [sys.executable, "-m", module] + [str(item) for item in args]
    run_cmd(cmd, dry_run=dry_run, cwd=REPO_ROOT, env=build_env(extra_env))


# --------------------------------------------------------------------------- #
# Archivos, validaciones y escritura segura
# --------------------------------------------------------------------------- #

def ensure_dir(path: str, dry_run: bool = False) -> None:
    if os.path.isdir(path):
        return
    if dry_run:
        print(f"    [dry-run] crearia carpeta {path}", flush=True)
        return
    os.makedirs(path, exist_ok=True)


def require_paths(paths: Sequence[str], dry_run: bool = False, hint: str = "") -> None:
    """Aborta si falta algun archivo; en ``dry_run`` solo avisa."""
    missing = [p for p in paths if not os.path.exists(p)]
    if not missing:
        return
    if dry_run:
        print("[dry-run] Aviso: faltarian estos archivos (no se valida en dry-run):", flush=True)
        for path in missing:
            print(f"    - {path}", flush=True)
        if hint:
            print(f"    {hint}", flush=True)
        return
    print("ERROR: faltan archivos requeridos:", file=sys.stderr, flush=True)
    for path in missing:
        print(f"  - {path}", file=sys.stderr)
    if hint:
        print(hint, file=sys.stderr)
    raise SystemExit(2)


def file_size_mb(path: str) -> float:
    try:
        return os.path.getsize(path) / (1024.0 * 1024.0)
    except OSError:
        return 0.0


def count_lines(path: str) -> int:
    total = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for _ in fh:
            total += 1
    return total


def write_json(path: str, obj: Any, dry_run: bool = False) -> None:
    """Escribe JSON atomico (tmp + replace: nunca atraviesa un symlink destino)."""
    if dry_run:
        print(f"    [dry-run] escribiria {path}", flush=True)
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    print(f"    escrito {path}", flush=True)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]], dry_run: bool = False) -> int:
    """Escribe JSONL atomico (tmp + replace) y devuelve la cantidad de lineas."""
    count = 0
    if dry_run:
        for _ in rows:
            count += 1
        print(f"    [dry-run] escribiria {count} lineas en {path}", flush=True)
        return count
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    print(f"    escritas {count} lineas en {path}", flush=True)
    return count


# --------------------------------------------------------------------------- #
# Checkpoints: reanudacion, artefactos y reportes
# --------------------------------------------------------------------------- #

def reset_checkpoint(work_dir: str, ckpt_filename: str, dry_run: bool = False) -> None:
    """Borra un checkpoint de reanudacion (para ``--fresh``)."""
    path = os.path.join(work_dir, "checkpoints", ckpt_filename)
    if not os.path.exists(path):
        return
    if dry_run:
        print(f"    [dry-run] borraria checkpoint de reanudacion: {path}", flush=True)
        return
    os.remove(path)
    print(f"    checkpoint de reanudacion eliminado: {path}", flush=True)


def report_artifact(path: str, download_name: str = "") -> None:
    """Muestra tamano/fragmentos del artefacto exportado y el nombre sugerido al descargarlo."""
    if not os.path.exists(path):
        print(f"AVISO: no se encontro el artefacto esperado: {path}", flush=True)
        return
    parts = sorted(glob.glob(path + ".part*"))
    print("", flush=True)
    print(f"ARTEFACTO LISTO: {path} ({file_size_mb(path):.1f} MB)", flush=True)
    if parts:
        print(f"    fragmentos .partN: {len(parts)}", flush=True)
    else:
        print("    sin fragmentos .partN (chunk_mb=0)", flush=True)
    if download_name:
        print(f"    al descargarlo a la PC, nombralo: {download_name}", flush=True)


def artifact_path(name: str, work_root: str = DEFAULT_WORK_ROOT) -> str:
    sub, rel = ARTIFACTS[name]
    return os.path.join(work_root, sub, rel)


def resolve_artifact_token(token: str, work_root: str = DEFAULT_WORK_ROOT) -> str:
    """Si ``token`` es un nombre logico (base, chat, code1, ...) devuelve su ruta en Colab."""
    if token in ARTIFACTS:
        return artifact_path(token, work_root)
    return token


def resolve_local_ckpt(token: str, models_dir: str) -> str:
    """Resuelve un token logico ('chat', 'code1', ...) o una ruta a un .pt local."""
    if os.path.exists(token):
        return os.path.abspath(token)
    filename = LOCAL_NAMES.get(token, token)
    return os.path.join(models_dir, filename)


def resolve_local_ckpts(tokens: Sequence[str], models_dir: str, dry_run: bool = False) -> List[str]:
    paths = [resolve_local_ckpt(token, models_dir) for token in tokens]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        if dry_run:
            print("[dry-run] Aviso: faltarian estos checkpoints:", flush=True)
            for path in missing:
                print(f"    - {path}", flush=True)
        else:
            fail(
                "Faltan checkpoints para fusionar:\n  - "
                + "\n  - ".join(missing)
                + f"\nRevisa --work_dir (carpeta de modelos: {os.path.abspath(models_dir)})."
            )
    return paths


# --------------------------------------------------------------------------- #
# Work_dirs de especialistas: enlaces simbolicos o copias
# --------------------------------------------------------------------------- #

# os.symlink puede fallar en Windows sin privilegios (OSError/NotImplementedError)
SYMLINK_ERRORS = (OSError, NotImplementedError)


def link_or_copy(src: str, dst: str, dry_run: bool = False) -> bool:
    """Enlaza ``src`` en ``dst`` (symlink; si falla, copia). Nunca sobrescribe."""
    if not os.path.exists(src):
        print(f"    aviso: no existe {src}; se omite enlace a {dst}", flush=True)
        return False
    if os.path.lexists(dst):
        print(f"    ya existe {dst}; se conserva", flush=True)
        return True
    if dry_run:
        print(f"    [dry-run] enlazaria {src} -> {dst}", flush=True)
        return True
    parent = os.path.dirname(os.path.abspath(dst))
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        os.symlink(src, dst)
        print(f"    enlace {dst} -> {src}", flush=True)
    except SYMLINK_ERRORS:
        shutil.copy2(src, dst)
        print(f"    copia  {src} -> {dst}", flush=True)
    return True


def prepare_specialist_work_dir(
    work_dir: str,
    source_work_dir: str,
    dry_run: bool = False,
    data_files: Optional[Dict[str, str]] = None,
    link_data: bool = True,
    exclude_data: Sequence[str] = (),
    link_pretrain: bool = True,
    pretrain_src: Optional[str] = None,
    extra_links: Optional[Dict[str, str]] = None,
) -> None:
    """Prepara un ``work_dir`` aislado para un especialista.

    - Enlaza ``<source>/tokenizer.json`` -> ``<work_dir>/tokenizer.json``.
    - Si ``link_data`` y ``data_files`` es None: enlaza cada archivo de ``<source>/data``
      (menos ``exclude_data``) dentro de ``<work_dir>/data``.
    - Si ``data_files`` es un dict ``{"data/destino": "/ruta/origen"}``: enlaza solo esos.
    - Si ``link_pretrain``: enlaza ``pretrain_src`` (o ``<source>/out/millm_pretrain_fp16.pt``)
      como ``<work_dir>/out/millm_pretrain_fp16.pt``.
    - ``extra_links``: dict ``{"relativa/al/work_dir": "/ruta/origen"}`` adicional.

    En ``dry_run`` solo imprime lo que haria. Nunca pisa archivos existentes.
    """
    print_header(f"Work_dir especialista: {work_dir}")
    print(f"Origen: {source_work_dir}", flush=True)
    ensure_dir(work_dir, dry_run)
    ensure_dir(os.path.join(work_dir, "data"), dry_run)
    ensure_dir(os.path.join(work_dir, "out"), dry_run)
    ensure_dir(os.path.join(work_dir, "checkpoints"), dry_run)

    link_or_copy(
        os.path.join(source_work_dir, "tokenizer.json"),
        os.path.join(work_dir, "tokenizer.json"),
        dry_run,
    )

    if link_data:
        if data_files is not None:
            for dest_rel, src in data_files.items():
                link_or_copy(src, os.path.join(work_dir, dest_rel), dry_run)
        else:
            src_data = os.path.join(source_work_dir, "data")
            excluded = set(exclude_data)
            if os.path.isdir(src_data):
                for name in sorted(os.listdir(src_data)):
                    if name in excluded:
                        continue
                    src = os.path.join(src_data, name)
                    if os.path.isfile(src):
                        link_or_copy(src, os.path.join(work_dir, "data", name), dry_run)
            else:
                print(f"    aviso: no existe {src_data}; no se enlazan datos", flush=True)
                if dry_run:
                    print(
                        f"    [dry-run] enlazaria los archivos de {src_data} "
                        f"(excepto {sorted(excluded)})",
                        flush=True,
                    )

    if link_pretrain:
        src_ckpt = pretrain_src or os.path.join(source_work_dir, "out", "millm_pretrain_fp16.pt")
        link_or_copy(src_ckpt, os.path.join(work_dir, "out", "millm_pretrain_fp16.pt"), dry_run)

    if extra_links:
        for dest_rel, src in extra_links.items():
            link_or_copy(src, os.path.join(work_dir, dest_rel), dry_run)


__all__ = [
    "ARTIFACTS",
    "DEFAULT_WORK_ROOT",
    "LOCAL_NAMES",
    "REPO_ROOT",
    "RESUME_PRETRAIN",
    "RESUME_SFT",
    "SCRIPT_DIR",
    "add_dry_run",
    "artifact_path",
    "build_env",
    "check_repo",
    "count_lines",
    "ensure_dir",
    "fail",
    "file_size_mb",
    "find_repo_root",
    "link_or_copy",
    "make_parser",
    "prepare_specialist_work_dir",
    "print_header",
    "report_artifact",
    "require_paths",
    "reset_checkpoint",
    "resolve_artifact_token",
    "resolve_local_ckpt",
    "resolve_local_ckpts",
    "run_cmd",
    "run_millm",
    "run_millm_module",
    "utf8_stdout",
    "warn",
    "write_json",
    "write_jsonl",
]
