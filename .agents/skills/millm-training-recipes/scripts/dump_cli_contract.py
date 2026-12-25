#!/usr/bin/env python3
"""Genera references/cli-contract.md desde el --help real de millm_studio.

El archivo generado no lleva fecha ni rutas absolutas, asi que es determinista
entre maquinas. Con ``--check`` compara sin escribir y devuelve exit 1 si hay
diferencias (drift entre la CLI real y la referencia de la skill).

Uso:
    python -B dump_cli_contract.py --repo .
    python -B dump_cli_contract.py --repo . --check
"""
import argparse
import os
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
DEFAULT_OUT = os.path.join(SKILL_DIR, "references", "cli-contract.md")

SUBCOMMANDS = [
    "info",
    "check",
    "colab-status",
    "colab-stop",
    "data",
    "data-factory",
    "feedback-datasets",
    "tokenizer",
    "pretrain",
    "sft",
    "dpo",
    "grpo",
    "reason",
    "merge",
    "expand",
    "steer",
    "export-gguf",
    "export-safetensors",
    "eval",
    "watch",
    "chat",
    "ui",
]
FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9_-]*")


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


def run_help(repo, args):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "millm_studio"] + args + ["--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )
    output = ((proc.stdout or "") + (proc.stderr or "")).replace("\r\n", "\n").rstrip()
    if proc.returncode != 0:
        raise SystemExit(
            f"ERROR: 'millm_studio {' '.join(args)} --help' termino con exit {proc.returncode}:\n{output}"
        )
    return output


def extract_flags(helptext):
    seen = []
    for flag in FLAG_RE.findall(helptext):
        if flag == "--help":
            continue
        if flag not in seen:
            seen.append(flag)
    return seen


def build_markdown(repo):
    top_help = run_help(repo, [])
    helps = [(sub, run_help(repo, [sub])) for sub in SUBCOMMANDS]

    lines = []
    lines.append("# Contrato CLI real de `millm_studio`")
    lines.append("")
    lines.append("Generado automaticamente desde `--help`; no editar a mano. Para regenerar:")
    lines.append("")
    lines.append("```powershell")
    lines.append(r"python -B .agents\skills\millm-training-recipes\scripts\dump_cli_contract.py --repo .")
    lines.append("```")
    lines.append("")
    lines.append("`--check` compara sin escribir y falla si la CLI real y este archivo difieren.")
    lines.append("")
    lines.append("Uso general: `python -m millm_studio <subcomando> [opciones]`.")
    lines.append("Cada modulo tiene su propio parser (`parse_known_args`): los flags de abajo son")
    lines.append("los unicos validos para ese subcomando. Defaults y semantica: ver el codigo del")
    lines.append("modulo correspondiente en `millm_studio/` y `references/fusion-y-eval.md`.")
    lines.append("")
    lines.append("## Resumen de flags por subcomando")
    lines.append("")
    lines.append("| Subcomando | Flags reales detectados en `--help` |")
    lines.append("|---|---|")
    for sub, text in helps:
        flags = extract_flags(text)
        cells = " ".join("`%s`" % flag for flag in flags) if flags else "(sin flags)"
        lines.append("| `%s` | %s |" % (sub, cells))
    lines.append("")
    lines.append("Notas de flags:")
    lines.append("")
    lines.append("- `--out_md` tambien acepta el alias `--out-md` (solo en `eval`).")
    lines.append("- `--chunk_mb` existe en `pretrain`, `sft`, `dpo`, `reason`, `grpo` y `merge`.")
    lines.append("- `--verifier_timeout` existe solo en `grpo`.")
    lines.append("- `--perfil` NO es flag de la CLI: es de la receta `16_eval_comparativo.py`, que lo")
    lines.append("  traduce a `--prompts`.")
    lines.append("- `python -m millm_studio.colab_runner` es un modulo de funciones sin parser.")
    lines.append("")
    lines.append("## `python -m millm_studio --help`")
    lines.append("")
    lines.append("```text")
    lines.append(top_help)
    lines.append("```")
    lines.append("")
    for sub, text in helps:
        lines.append("## `millm_studio %s --help`" % sub)
        lines.append("")
        lines.append("```text")
        lines.append(text)
        lines.append("```")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Genera references/cli-contract.md desde el --help real de millm_studio."
    )
    parser.add_argument("--repo", default=None, help="Raiz del repo (default: MILLM_REPO o cwd).")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Archivo Markdown de salida.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="No escribe: compara el archivo actual contra el generado y falla si difiere.",
    )
    args = parser.parse_args(argv)

    repo = find_repo(args.repo)
    out_path = os.path.abspath(args.out)
    content = build_markdown(repo)
    data = content.encode("utf-8")

    if args.check:
        if not os.path.exists(out_path):
            print(f"DRIFT: falta {out_path}; regeneralo con dump_cli_contract.py")
            return 1
        with open(out_path, "rb") as fh:
            current = fh.read()
        if current != data:
            print(f"DRIFT: {out_path} no coincide con el --help real; regeneralo con dump_cli_contract.py")
            return 1
        print(f"OK: {out_path} esta al dia con la CLI real.")
        return 0

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    print(f"OK: generado {out_path} ({len(data)} bytes, {len(SUBCOMMANDS)} subcomandos).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
