#!/usr/bin/env python3
"""Sincroniza la skill millm-training-recipes entre la copia canonica y las copias globales.

Canonica: <repo>/.agents/skills/millm-training-recipes (workspace; la leen
OpenCode y Antigravity). Destinos globales por defecto:
  - ~/.config/opencode/skills/millm-training-recipes  (OpenCode)
  - ~/.gemini/config/skills/millm-training-recipes    (Antigravity global)
  - ~/.agents/skills/millm-training-recipes           (cross-tool global)

Uso:
    python -B sync_skill.py --repo .
    python -B sync_skill.py --repo . --check
    python -B sync_skill.py --source .agents/skills/millm-training-recipes --target DESTINO
"""
import argparse
import os
import shutil
import sys

SKILL_NAME = "millm-training-recipes"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
IGNORED_DIRS = {"__pycache__", ".git", ".pytest_cache"}
IGNORED_SUFFIXES = (".pyc", ".pyo")


def find_repo(explicit):
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("MILLM_REPO", "").strip()
    if env:
        candidates.append(env)
    candidates.append(os.getcwd())
    here = SCRIPT_DIR
    for _ in range(5):
        candidates.append(os.path.abspath(os.path.join(here, os.pardir)))
        here = os.path.dirname(here)
    for cand in candidates:
        cand = os.path.abspath(cand)
        if os.path.isfile(os.path.join(cand, "millm_studio", "cli.py")):
            return cand
    return None


def list_files(root):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in sorted(filenames):
            if name.endswith(IGNORED_SUFFIXES):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            files.append(rel)
    return files


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def diff_targets(source, target):
    """Devuelve (faltantes, distintos, sobrantes) comparando por ruta relativa."""
    src_files = set(list_files(source))
    if not os.path.isdir(target):
        return sorted(src_files), [], []
    dst_files = set(list_files(target))
    missing = sorted(src_files - dst_files)
    extra = sorted(dst_files - src_files)
    changed = []
    for rel in sorted(src_files & dst_files):
        if read_bytes(os.path.join(source, rel.replace("/", os.sep))) != read_bytes(
            os.path.join(target, rel.replace("/", os.sep))
        ):
            changed.append(rel)
    return missing, changed, extra


def sync_target(source, target):
    missing, changed, extra = diff_targets(source, target)
    os.makedirs(target, exist_ok=True)
    copied = 0
    for rel in sorted(set(missing) | set(changed)):
        src = os.path.join(source, rel.replace("/", os.sep))
        dst = os.path.join(target, rel.replace("/", os.sep))
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    removed = 0
    for rel in extra:
        os.remove(os.path.join(target, rel.replace("/", os.sep)))
        removed += 1
    # Limpiar directorios vacios sobrantes (sin borrar la raiz destino).
    for dirpath, dirnames, filenames in os.walk(target, topdown=False):
        if dirpath == target:
            continue
        try:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
        except OSError:
            pass
    return copied, removed, len(missing), len(changed), len(extra)


def default_targets():
    home = os.path.expanduser("~")
    return [
        os.path.join(home, ".config", "opencode", "skills", SKILL_NAME),
        os.path.join(home, ".gemini", "config", "skills", SKILL_NAME),
        os.path.join(home, ".agents", "skills", SKILL_NAME),
    ]


def resolve_source(args):
    if args.source:
        return os.path.abspath(args.source)
    repo = find_repo(args.repo)
    if repo:
        candidate = os.path.join(repo, ".agents", "skills", SKILL_NAME)
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return SKILL_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Sincroniza la skill millm-training-recipes con las copias globales."
    )
    parser.add_argument("--repo", default=None, help="Raiz del repo para ubicar la canonica.")
    parser.add_argument("--source", default=None, help="Carpeta de la skill canonica.")
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help="Destino a sincronizar (repetible). Si se pasa, reemplaza los destinos globales.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="No escribe: informa drift entre la canonica y los destinos; exit 1 si hay diferencias.",
    )
    args = parser.parse_args(argv)

    source = resolve_source(args)
    if not os.path.isfile(os.path.join(source, "SKILL.md")):
        print("ERROR: no se encontro SKILL.md en la fuente %s" % source, file=sys.stderr)
        return 2
    targets = [os.path.abspath(t) for t in (args.target or default_targets())]
    if os.path.abspath(source) in targets:
        targets = [t for t in targets if os.path.abspath(t) != os.path.abspath(source)]
    print("Canonica: %s (%d archivos)" % (source, len(list_files(source))))

    drift = False
    for target in targets:
        missing, changed, extra = diff_targets(source, target)
        if args.check:
            if missing or changed or extra:
                drift = True
                print("DRIFT en %s: faltan=%d distintos=%d sobrantes=%d" % (target, len(missing), len(changed), len(extra)))
                for rel in missing[:10]:
                    print("  falta: %s" % rel)
                for rel in changed[:10]:
                    print("  distinto: %s" % rel)
                for rel in extra[:10]:
                    print("  sobrante: %s" % rel)
            else:
                print("OK: %s al dia" % target)
            continue
        copied, removed, n_missing, n_changed, n_extra = sync_target(source, target)
        print(
            "SYNC %s: copiados=%d (faltaban=%d, distintos=%d) eliminados=%d"
            % (target, copied, n_missing, n_changed, removed)
        )
    if args.check and drift:
        print("Hay drift: corre sync_skill.py --repo . para resincronizar.")
        return 1
    if args.check:
        print("OK: todas las copias estan sincronizadas con la canonica.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
