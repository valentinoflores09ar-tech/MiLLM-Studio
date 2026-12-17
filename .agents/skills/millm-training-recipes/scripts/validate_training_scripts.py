#!/usr/bin/env python3
"""Valida las recetas training_scripts/NN_*.py contra la CLI real de millm_studio.

Para cada receta:
  1. Corre ``python -B <receta> --dry_run`` y exige exit 0.
  2. Extrae cada comando ``python -m millm_studio <subcomando> ...`` impreso.
  3. Verifica que el subcomando exista (``--help`` exit 0) y que cada flag
     ``--...`` aparezca en el ``--help`` real de ese subcomando.
  4. Verifica valores de flags con choices (``--flag {a,b}`` en el help),
     que los flags con argumento lo tengan y reglas de merge (slerp = 2 ckpts,
     task_arithmetic requiere --base, cantidades de --weights/--scales).

Las recetas que legitimamente no llaman a la CLI (diagnostico o generacion de
datos) se informan como ``sin_comandos_cli`` y no son error.

Solo usa la biblioteca estandar. Salida en ASCII para evitar problemas de
codificacion en consolas Windows.

Uso:
    python -B validate_training_scripts.py [--repo RUTA] [--scripts-dir RUTA]
"""
import argparse
import glob
import os
import re
import shlex
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DEFAULTS = ("MILLM_REPO",)
FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z0-9][A-Za-z0-9_-]*")


def find_repo(explicit):
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("MILLM_REPO", "").strip()
    if env:
        candidates.append(env)
    candidates.append(os.getcwd())
    # skill/scripts/ -> skill -> .agents/skills -> .agents -> repo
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


def help_text(repo, subcmd, cache):
    if subcmd not in cache:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "millm_studio", subcmd, "--help"],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        cache[subcmd] = (proc.returncode, (proc.stdout or "") + (proc.stderr or ""))
    return cache[subcmd]


def split_cmd(line):
    # shlex posix=False conserva comillas simples de shlex.join; las quitamos.
    parts = shlex.split(line, posix=False)
    return [
        p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "'\"" else p
        for p in parts
    ]


def expand_inline_values(tokens):
    """Convierte --flag=valor en ['--flag', 'valor']."""
    out = []
    for tok in tokens:
        if tok.startswith("--") and "=" in tok:
            flag, value = tok.split("=", 1)
            out.append(flag)
            out.append(value)
        else:
            out.append(tok)
    return out


def parse_option_arities(helptext):
    """Devuelve el conjunto de flags que requieren al menos un argumento."""
    takes_arg = set()
    for raw in helptext.splitlines():
        if not raw.startswith("  -"):
            continue
        content = raw[2:]
        spec = re.split(r"\s{2,}", content, maxsplit=1)[0].strip()
        if not spec:
            continue
        flags = FLAG_RE.findall(spec)
        if not flags:
            continue
        rest = spec
        for flag in flags:
            rest = rest.replace(flag, " ")
        has_metavar = bool(re.search(r"[A-Z][A-Z0-9_]*|\{[^}]+\}|\[[^\]]+\]", rest))
        if has_metavar:
            takes_arg.update(flags)
    return takes_arg


def parse_choices(helptext):
    """Extrae {a,b,c} que sigue a cada flag en el texto de ayuda."""
    norm = re.sub(r"\s+", " ", helptext)
    choices = {}
    for match in re.finditer(r"(--[A-Za-z0-9][A-Za-z0-9_-]*)\s*\{([^}]+)\}", norm):
        flag = match.group(1)
        values = [item.strip() for item in match.group(2).split(",") if item.strip()]
        if values and flag not in choices:
            choices[flag] = values
    return choices


def values_after(tokens, flag):
    """Valores que siguen a ``flag`` hasta el proximo token que empieza con '--'."""
    if flag not in tokens:
        return None
    idx = tokens.index(flag)
    vals = []
    for tok in tokens[idx + 1:]:
        if tok.startswith("--"):
            break
        vals.append(tok)
    return vals


def validate_command(cmd_tokens, repo, cache):
    """Valida un comando ya dividido en tokens. Devuelve (sub, errores, n_flags)."""
    errors = []
    try:
        idx = cmd_tokens.index("millm_studio")
    except ValueError:
        return None, ["no se encontro 'millm_studio' en el comando"], 0
    if idx == 0 or cmd_tokens[idx - 1] != "-m":
        return None, ["'millm_studio' no se invoca con -m"], 0
    if idx + 1 >= len(cmd_tokens):
        return None, ["falta el subcomando de millm_studio"], 0
    sub = cmd_tokens[idx + 1]
    if sub.startswith("-"):
        return sub, [f"subcomando invalido: {sub}"], 0
    tokens = expand_inline_values(cmd_tokens[idx + 2:])

    code, helptext = help_text(repo, sub, cache)
    if code != 0:
        return sub, [f"el subcomando '{sub}' no responde --help (exit {code})"], 0
    takes_arg = parse_option_arities(helptext)
    choices = parse_choices(helptext)

    n_flags = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            n_flags += 1
            flag = tok.split("=", 1)[0]
            if not re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", helptext):
                errors.append(f"[{sub}] flag inexistente: {flag}")
                i += 1
                continue
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if flag in takes_arg:
                if nxt is None or nxt.startswith("--"):
                    errors.append(f"[{sub}] falta valor para {flag}")
                    i += 1
                    continue
            if nxt is not None and flag in choices and not nxt.startswith("--"):
                if nxt not in choices[flag]:
                    errors.append(
                        f"[{sub}] valor invalido para {flag}: {nxt!r} "
                        f"(permitidos: {', '.join(choices[flag])})"
                    )
            i += 1
        else:
            i += 1

    if sub == "merge":
        method_vals = values_after(tokens, "--method")
        method = method_vals[0] if method_vals else "linear"
        ckpts = values_after(tokens, "--ckpts") or []
        if len(ckpts) < 1:
            errors.append("[merge] falta --ckpts")
        if method == "slerp" and len(ckpts) != 2:
            errors.append(f"[merge] slerp exige exactamente 2 --ckpts (recibidos {len(ckpts)})")
        if method in ("task_arithmetic", "ties", "dare_ties"):
            base = values_after(tokens, "--base")
            if not base or not base[0]:
                errors.append(f"[merge] {method} requiere --base")
            scales = values_after(tokens, "--scales")
            if scales is not None and len(scales) != len(ckpts):
                errors.append(
                    f"[merge] --scales tiene {len(scales)} valores y --ckpts {len(ckpts)}"
                )
        weights = values_after(tokens, "--weights")
        if weights is not None and len(weights) != len(ckpts):
            errors.append(f"[merge] --weights tiene {len(weights)} valores y --ckpts {len(ckpts)}")
    return sub, errors, n_flags


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Valida las recetas training_scripts/NN_*.py contra el --help real de millm_studio."
    )
    parser.add_argument("--repo", default=None, help="Raiz del repo (default: MILLM_REPO o cwd).")
    parser.add_argument(
        "--scripts-dir",
        default=None,
        help="Carpeta de recetas (default: <repo>/training_scripts).",
    )
    parser.add_argument("--timeout", type=int, default=300, help="Timeout por receta en segundos.")
    args = parser.parse_args(argv)

    repo = find_repo(args.repo)
    scripts_dir = os.path.abspath(args.scripts_dir or os.path.join(repo, "training_scripts"))
    scripts = sorted(glob.glob(os.path.join(scripts_dir, "[0-9][0-9]_*.py")))
    if not scripts:
        print(f"ERROR: no hay recetas [0-9][0-9]_*.py en {scripts_dir}")
        return 1

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    errors = []
    checked_commands = 0
    checked_flags = 0
    no_cli = []
    cache = {}
    started = time.time()

    for script in scripts:
        name = os.path.basename(script)
        try:
            proc = subprocess.run(
                [sys.executable, "-B", script, "--dry_run"],
                cwd=repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"{name}: --dry_run excedio el timeout de {args.timeout}s")
            continue
        if proc.returncode != 0:
            tail = ((proc.stderr or "") + (proc.stdout or ""))[-400:].strip()
            errors.append(f"{name}: --dry_run termino con exit {proc.returncode}: {tail}")
            continue
        commands = 0
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith(">>> ") or "-m millm_studio " not in line:
                continue
            try:
                parts = split_cmd(line[4:])
            except ValueError as exc:
                errors.append(f"{name}: no se pudo parsear el comando impreso ({exc}): {line}")
                continue
            sub, errs, n_flags = validate_command(parts, repo, cache)
            if sub is None and not errs:
                continue
            commands += 1
            checked_flags += n_flags
            errors.extend(f"{name}: {err}" for err in errs)
        if commands == 0:
            no_cli.append(name)
        else:
            checked_commands += commands

    elapsed = time.time() - started
    print(
        f"scripts={len(scripts)} comandos_validados={checked_commands} "
        f"flags_revisados={checked_flags} sin_comandos_cli={len(no_cli)} "
        f"tiempo={elapsed:.1f}s"
    )
    if no_cli:
        print("Recetas sin llamadas a millm_studio (datos/diagnostico): " + ", ".join(no_cli))
    if errors:
        print("ERRORES:")
        for item in errors:
            print("  - " + item)
        return 1
    print("OK: todos los comandos emitidos usan subcomandos y flags reales de la CLI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
