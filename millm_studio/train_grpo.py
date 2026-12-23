"""Auto-práctica RL (GRPO) con verificador real de soluciones Python mediante tests unitarios."""

import argparse
import ast
from dataclasses import dataclass
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

from .grpo_tasks import CodingTask, EVAL_TASKS, GRPO_TASKS, TRAIN_TASKS
from .metrics import append_metric_jsonl
from .train_pretrain import export_fp16_with_chunks

CODING_TASKS = GRPO_TASKS
DEFAULT_VERIFIER_TIMEOUT = 10.0

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Módulos de solo cálculo que el código generado puede importar.
_ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "__future__",
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "random",
        "re",
        "statistics",
        "string",
        "textwrap",
        "typing",
        "unicodedata",
    }
)

# Nombres y atributos que permiten escapar del sandbox o tocar el sistema.
_FORBIDDEN_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__file__",
        "__package__",
        "__cached__",
        "attrgetter",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "input",
        "itemgetter",
        "locals",
        "memoryview",
        "methodcaller",
        "open",
        "quit",
        "setattr",
        "type",
        "vars",
    }
)
_FORBIDDEN_ATTR_NAMES = frozenset(
    {
        "ag_code",
        "ag_frame",
        "attrgetter",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "func_closure",
        "func_code",
        "func_globals",
        "gi_code",
        "gi_frame",
        "itemgetter",
        "methodcaller",
        "tb_frame",
        "tb_next",
    }
)

_CHILD_RUNNER = r'''
import builtins
import json
import sys


def _main():
    payload = json.load(sys.stdin)
    code = payload["code"]
    tests = payload["tests"]
    token = payload["token"]
    result_path = payload["result_path"]

    raw = builtins.__dict__
    allowed_builtin_names = [
        "True", "False", "None", "NotImplemented", "Ellipsis",
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "callable", "chr", "classmethod", "complex", "dict", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hash", "hex",
        "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max",
        "min", "next", "oct", "ord", "pow", "print", "property", "range",
        "repr", "reversed", "round", "set", "slice", "sorted", "staticmethod",
        "str", "sum", "super", "tuple", "zip",
        "ArithmeticError", "AssertionError", "AttributeError", "EOFError",
        "FloatingPointError", "GeneratorExit", "IndexError", "KeyError",
        "LookupError", "MemoryError", "NameError", "NotImplementedError",
        "OverflowError", "RecursionError", "RuntimeError", "StopIteration",
        "SyntaxError", "TypeError", "UnicodeError", "ValueError",
        "ZeroDivisionError", "Exception", "BaseException",
    ]
    safe_builtins = {name: raw[name] for name in allowed_builtin_names if name in raw}
    safe_builtins["__build_class__"] = raw["__build_class__"]

    namespace = {"__builtins__": safe_builtins, "__name__": "__millm_solution__"}
    passed = 0
    errs = []
    status = "ok"
    try:
        compiled = compile(code, "<solucion>", "exec")
        exec(compiled, namespace, namespace)
    except BaseException as exc:
        status = "error_solucion"
        errs.append(type(exc).__name__)

    if status == "ok":
        for test in tests:
            try:
                exec(compile(test, "<test>", "exec"), namespace, namespace)
                passed += 1
            except BaseException as exc:
                errs.append(type(exc).__name__)

    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "token": token,
                "passed": passed,
                "total": len(tests),
                "errs": errs,
                "status": status,
            },
            fh,
        )


_main()
'''


def extract_python_code(text: str) -> str:
    """Extrae código Python limpio desde bloques Markdown o definiciones def."""
    match = CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()

    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[idx:]).strip()
    return text.strip()


def _validate_solution_ast(code: str) -> Optional[str]:
    """Rechaza sintaxis inválida, imports fuera de allowlist y accesos peligrosos."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"sintaxis: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORT_ROOTS:
                    return f"import_no_permitido: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "import_no_permitido: relativo"
            module = node.module or ""
            root = module.split(".")[0]
            if not module or root not in _ALLOWED_IMPORT_ROOTS:
                return f"import_no_permitido: {module or '.'}"
            for alias in node.names:
                if alias.name == "*":
                    return "import_no_permitido: *"
        elif isinstance(node, ast.Name):
            name = node.id
            if name in _FORBIDDEN_NAMES or (name.startswith("__") and name != "__name__"):
                return f"ast_inseguro: {name}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in _FORBIDDEN_ATTR_NAMES or (attr.startswith("__") and attr != "__init__"):
                return f"ast_inseguro: .{attr}"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                if name in _FORBIDDEN_NAMES or (name.startswith("__") and name != "__name__"):
                    return f"ast_inseguro: {name}"
    return None


def _run_solution_isolated(
    code: str,
    tests: Tuple[str, ...],
    timeout_s: float,
) -> Tuple[Optional[int], Optional[List[str]], Optional[str]]:
    """Ejecuta el código en un subproceso aislado y lee el resultado de un archivo privado."""
    with tempfile.TemporaryDirectory(prefix="millm_grpo_ctrl_") as ctrl_tmp, tempfile.TemporaryDirectory(
        prefix="millm_grpo_work_"
    ) as work_tmp:
        runner_path = os.path.join(ctrl_tmp, "runner.py")
        token = secrets.token_hex(16)
        result_path = os.path.join(ctrl_tmp, f"result_{secrets.token_hex(8)}.json")
        with open(runner_path, "w", encoding="utf-8") as fh:
            fh.write(_CHILD_RUNNER)
        payload_json = json.dumps(
            {
                "code": code,
                "tests": list(tests),
                "token": token,
                "result_path": result_path,
            },
            ensure_ascii=False,
        )

        try:
            subprocess.run(
                [sys.executable, "-I", runner_path],
                input=payload_json,
                cwd=work_tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(0.05, float(timeout_s)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, "timeout"
        except OSError:
            return None, None, "error_ejecucion"

        if not os.path.isfile(result_path):
            return None, None, "error_ejecucion"
        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None, None, "error_ejecucion"

    if not isinstance(data, dict) or data.get("token") != token:
        return None, None, "error_ejecucion"
    if data.get("status") != "ok":
        return None, None, "error_ejecucion"
    if data.get("total") != len(tests):
        return None, None, "error_ejecucion"
    try:
        passed = int(data.get("passed", -1))
    except (TypeError, ValueError):
        return None, None, "error_ejecucion"
    if not 0 <= passed <= len(tests):
        return None, None, "error_ejecucion"
    raw_errs = data.get("errs", [])
    errs = [str(item) for item in raw_errs[:10]] if isinstance(raw_errs, list) else []
    return passed, errs, None


def verify_python_solution(
    raw_text: str,
    tests: Tuple[str, ...],
    timeout_s: float = DEFAULT_VERIFIER_TIMEOUT,
) -> Tuple[float, int, int, str]:
    """Ejecuta pruebas unitarias en un subproceso aislado y devuelve (recompensa, pasados, total, motivo).

    La recompensa es exactamente la fracción de tests aprobados (0.0 si no pasa ninguno).
    No se confía en la salida estándar del código generado: el resultado se escribe en un
    archivo temporal privado con un token aleatorio que el código generado no puede leer.
    """
    code = extract_python_code(raw_text)
    tests = tuple(tests)
    total = len(tests)
    if not code:
        return 0.0, 0, total, "vacio"
    if total == 0:
        return 0.0, 0, 0, "sin_tests"

    ast_error = _validate_solution_ast(code)
    if ast_error:
        return 0.0, 0, total, ast_error

    passed, errs, error = _run_solution_isolated(code, tests, timeout_s)
    if error is not None or passed is None:
        return 0.0, 0, total, (error or "error_ejecucion")

    reward = round(passed / total, 4)
    if passed == total:
        return 1.0, passed, total, "ok"
    reason = ",".join(errs[:3]) if errs else "fallo_test"
    return reward, passed, total, reason


def run_grpo(args):
    import copy
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from .model import MiLLM

    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(os.path.join(args.work_dir, "tokenizer.json"))
    sft_ckpt = os.path.join(args.work_dir, "out", "millm_sft_fp16.pt")
    out_pt = os.path.join(args.work_dir, "out", "millm_grpo_fp16.pt")
    verifier_timeout = float(getattr(args, "verifier_timeout", DEFAULT_VERIFIER_TIMEOUT))
    chunk_mb = int(getattr(args, "chunk_mb", 50))

    model, cfg = MiLLM.from_checkpoint(sft_ckpt, device=device)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    train_tasks = TRAIN_TASKS
    eval_tasks = EVAL_TASKS

    ckpt_path = os.path.join(args.work_dir, "checkpoints", "grpo_resume.pt")
    if getattr(args, "reset_resume", False) and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    start_step = 0
    resumed = False
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        resumed = True
        print(f">>> Reanudando GRPO en paso {start_step}/{args.steps}", flush=True)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    def save_resume(step_done: int) -> None:
        tmp = ckpt_path + ".tmp"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step_done,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    save_every = int(getattr(args, "save_every", 5))
    metrics_path = os.fspath(
        getattr(args, "metrics_out", None)
        or os.path.join(args.work_dir, "out", "grpo_metrics.jsonl")
    )
    last_saved_step = start_step if resumed else -1

    def measure_pass1(tasks: Tuple[CodingTask, ...]) -> float:
        model.eval()
        ok = 0
        for task in tasks:
            prompt_str = f"<|user|>\n{task.prompt}\n<|assistant|>\n"
            ids = tok.encode(prompt_str).ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out = model.generate(inp, max_new_tokens=160, temperature=0.0)
            txt = tok.decode(out[0][len(ids) :].tolist(), skip_special_tokens=True)
            _, passed, total, _ = verify_python_solution(txt, task.tests, timeout_s=verifier_timeout)
            if total > 0 and passed == total:
                ok += 1
        return ok / max(1, len(tasks))

    before_p1 = measure_pass1(eval_tasks)
    print(f">>> Benchmark GRPO ANTES de auto-práctica: pass@1 = {before_p1 * 100:.1f}%", flush=True)

    final_step = start_step
    for step in range(start_step + 1, args.steps + 1):
        final_step = step
        task = train_tasks[(step - 1) % len(train_tasks)]
        prompt_str = f"<|user|>\n{task.prompt}\n<|assistant|>\n"
        prompt_ids = tok.encode(prompt_str).ids
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        candidates = []
        rewards = []
        model.eval()
        for _ in range(args.group_size):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out = model.generate(inp, max_new_tokens=160, temperature=0.8, top_p=0.95)
            comp_ids = out[0][len(prompt_ids) :].tolist()
            txt = tok.decode(comp_ids, skip_special_tokens=True)
            rew, _, _, _ = verify_python_solution(txt, task.tests, timeout_s=verifier_timeout)
            candidates.append(out[0])
            rewards.append(rew)

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        std = r_tensor.std(unbiased=False)
        if float(std) < 1e-6:
            if step % 10 == 0:
                print(f"GRPO Step [{step}/{args.steps}] | mean_reward: {float(r_tensor.mean()):.3f} (sin varianza)", flush=True)
            if save_every > 0 and step % save_every == 0:
                save_resume(step)
                last_saved_step = step
            continue

        advs = (r_tensor - r_tensor.mean()) / (std + 1e-6)
        model.train()
        opt.zero_grad(set_to_none=True)
        total_pg_loss = 0.0

        for seq, adv in zip(candidates, advs):
            if seq.numel() <= len(prompt_ids) + 1:
                continue
            seq_b = seq.unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits, _, _ = model(seq_b)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                ref_logits, _, _ = ref_model(seq_b)

            p_len = len(prompt_ids)
            target = seq_b[:, p_len:]
            logp = F.log_softmax(logits[:, p_len - 1 : -1, :].float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            ref_logp = F.log_softmax(ref_logits[:, p_len - 1 : -1, :].float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1.0
            pg_loss = (-(logp * adv) + args.kl_beta * kl).mean() / len(candidates)
            pg_loss.backward()
            total_pg_loss += float(pg_loss.detach().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 5 == 0 or step == args.steps:
            print(
                f"GRPO Step [{step}/{args.steps}] | mean_reward: {float(r_tensor.mean()):.3f} | "
                f"max_reward: {float(r_tensor.max()):.3f} | pg_loss: {total_pg_loss:.4f}",
                flush=True,
            )
            append_metric_jsonl(
                metrics_path,
                {
                    "event": "train_grpo",
                    "step": step,
                    "steps": args.steps,
                    "mean_reward": round(float(r_tensor.mean()), 6),
                    "max_reward": round(float(r_tensor.max()), 6),
                    "pg_loss": round(total_pg_loss, 6),
                },
            )

        if save_every > 0 and step % save_every == 0:
            save_resume(step)
            last_saved_step = step

    if last_saved_step != final_step:
        save_resume(final_step)
    after_p1 = measure_pass1(eval_tasks)
    print(f">>> Benchmark GRPO DESPUÉS de auto-práctica: pass@1 = {after_p1 * 100:.1f}%", flush=True)
    export_fp16_with_chunks(model, cfg, out_pt, final_step, chunk_mb=chunk_mb)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Auto-práctica GRPO con verificador Python real.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42, help="Semilla de entrenamiento (default 42).")
    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="Guardar checkpoint reanudable cada N pasos (0 = solo al final).",
    )
    parser.add_argument(
        "--reset_resume",
        action="store_true",
        help="Ignora y borra checkpoints/grpo_resume.pt antes de entrenar.",
    )
    parser.add_argument(
        "--metrics_out",
        default=None,
        help="JSONL de métricas (default: <work_dir>/out/grpo_metrics.jsonl).",
    )
    parser.add_argument(
        "--verifier_timeout",
        type=float,
        default=DEFAULT_VERIFIER_TIMEOUT,
        help="Timeout en segundos por ejecución del verificador de tests (default 10.0).",
    )
    parser.add_argument(
        "--chunk_mb",
        type=int,
        default=50,
        help="Tamaño máximo en MB de cada .partN al exportar (0 = no generar partes).",
    )
    args, _ = parser.parse_known_args(argv)
    run_grpo(args)


if __name__ == "__main__":
    main()
