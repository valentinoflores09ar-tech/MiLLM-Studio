#!/usr/bin/env python3
"""Crea una receta nueva training_scripts/NN_<slug>.py desde assets/recipe_template.py.

- Elige el siguiente numero NN libre (despues del maximo existente) sin renumerar
  ni sobrescribir recetas existentes.
- Reemplaza los marcadores __NN__, __TITLE__ y __FILE__ de la plantilla.
- Valida sintaxis en memoria (sin escribir .pyc) y corre la receta con --dry_run.

Uso:
    python -B new_training_recipe.py <slug> [--repo RUTA] [--title "Titulo"] [--dry-run]
"""
import argparse
import glob
import os
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
TEMPLATE = os.path.join(SKILL_DIR, "assets", "recipe_template.py")
SLUG_RE = re.compile(r"^[a-z][a-z0-9_]*$")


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
    raise SystemExit(
        "ERROR: no se encontro la raiz del repo (millm_studio/cli.py). "
        "Pasa --repo RUTA o define MILLM_REPO."
    )


def next_number(scripts_dir):
    numbers = []
    for path in glob.glob(os.path.join(scripts_dir, "[0-9][0-9]_*.py")):
        base = os.path.basename(path)
        numbers.append(int(base[:2]))
    return (max(numbers) + 1) if numbers else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Crea la siguiente receta NN_<slug>.py en training_scripts/."
    )
    parser.add_argument("slug", help="Slug en snake_case (minusculas, digitos, guion bajo).")
    parser.add_argument("--repo", default=None, help="Raiz del repo (default: MILLM_REPO o cwd).")
    parser.add_argument("--title", default=None, help="Titulo legible (default: derivado del slug).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra la ruta y el numero que usaria sin escribir ni ejecutar nada.",
    )
    args = parser.parse_args(argv)

    slug = args.slug.strip()
    if not SLUG_RE.match(slug):
        print(
            "ERROR: slug invalido %r. Usa minusculas, digitos y guion bajo, "
            "empezando por letra (ejemplo: sft_dominio)." % slug,
            file=sys.stderr,
        )
        return 2
    repo = find_repo(args.repo)
    scripts_dir = os.path.join(repo, "training_scripts")
    if not os.path.isdir(scripts_dir):
        print("ERROR: no existe %s" % scripts_dir, file=sys.stderr)
        return 2
    if not os.path.isfile(os.path.join(scripts_dir, "_common.py")):
        print(
            "ERROR: falta training_scripts/_common.py (corre las recetas sobre el repo MiLLM-Studio).",
            file=sys.stderr,
        )
        return 2
    if not os.path.isfile(TEMPLATE):
        print("ERROR: falta la plantilla %s" % TEMPLATE, file=sys.stderr)
        return 2

    number = next_number(scripts_dir)
    if number > 99:
        print("ERROR: ya se usaron los numeros 01..99.", file=sys.stderr)
        return 2
    nn = "%02d" % number
    filename = "%s_%s.py" % (nn, slug)
    out_path = os.path.join(scripts_dir, filename)
    if os.path.exists(out_path):
        print("ERROR: ya existe %s; no se sobrescribe." % out_path, file=sys.stderr)
        return 2

    title = args.title.strip() if args.title else slug.replace("_", " ").capitalize()
    with open(TEMPLATE, "r", encoding="utf-8") as fh:
        template = fh.read()
    content = (
        template.replace("__NN__", nn)
        .replace("__TITLE__", title)
        .replace("__FILE__", filename)
    )
    # Validacion de sintaxis en memoria (no deja __pycache__).
    compile(content, out_path, "exec")

    if args.dry_run:
        print("[dry-run] crearia %s con titulo %r (sin escribir ni ejecutar)." % (out_path, title))
        return 0

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    print("Creada receta: %s (%s)" % (out_path, title))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    print("")
    print("--- dry_run de la receta nueva ---")
    proc = subprocess.run(
        [sys.executable, "-B", out_path, "--dry_run"],
        cwd=repo,
        env=env,
        timeout=180,
    )
    if proc.returncode != 0:
        print(
            "ERROR: la receta creada fallo el --dry_run (exit %d); editala antes de usarla."
            % proc.returncode,
            file=sys.stderr,
        )
        return 1
    print("")
    print("OK: sintaxis valida y --dry_run exit 0. Siguiente paso: editar docstring, comandos,")
    print("defaults y luego correr validate_training_scripts.py y actualizar la tabla de recetas del README.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
