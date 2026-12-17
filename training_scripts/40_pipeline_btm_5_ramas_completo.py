#!/usr/bin/env python3
"""40 - Orquestador maestro Branch-Train-Merge (5 ramas) de principio a fin.

Objetivo:
    Ejecutar el pipeline completo BTM de 5 especialistas para presets exactos de
    `calc_millm_budget.py` (`53m`, `88m`, `120m`, `150m`):
      - data       : `millm_studio data --profile v2 --vocab_size 16384 --val_mb 2.0`
                     + generacion de JSONL de razonamiento (22) y DPO (33).
      - pretrain   : `millm_studio pretrain` con dimensiones exactas del preset,
                     `--eval_every`, `--metrics_out` y `--grad_checkpoint` cuando preset != '53m'.
      - specialists: 5 ramas en work_dirs aislados:
                       1) chat       -> SFT espanol general
                       2) code1      -> SFT codigo Python/JS/HTML
                       3) knowledge  -> SFT conocimiento general/ciencia ES
                       4) code2      -> SFT problemas + GRPO con verificador Python
                       5) reason     -> SFT R1 (<think>) desde chat SFT
      - merge      : `millm_studio merge` con `--method {ties,dare_ties}`, `--base`
                     y las 5 ramas con sus `--scales` 1-a-1.
      - dpo        : `millm_studio dpo` sobre el modelo fusionado.
      - eval       : `millm_studio eval --mode numpy --golden --val_bin ... --val_meta ...`
      - export     : `millm_studio export-safetensors` + `export-gguf` (q8_0 + Modelfile).

Base requerida:
    Paquete `millm_studio` y recetas 22, 33 en `training_scripts/`.

Salida:
    Work_dirs en --work_root (o --work_dir), checkpoint fusionado, DPO, reporte
    Release Gate (.md/.json) y paquete release (.safetensors, .gguf, Modelfile).

Costo aproximado (T4 / L4 / A100 en Colab Pro):
    53m: ~3-5 h total en T4. 88m-150m: ~4-10 h en L4/A100. Usar --stage por tramos.

Orden recomendado:
    Paso 40 de 40. Orquestador maestro completo; se puede correr etapa por etapa.

Uso:
    python3 training_scripts/40_pipeline_btm_5_ramas_completo.py --preset 150m --dry_run
    python3 training_scripts/40_pipeline_btm_5_ramas_completo.py --preset 88m --merge_method dare_ties --dry_run
"""

import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, List

import _common as common


PRESETS: Dict[str, Dict[str, Any]] = {
    "53m": {
        "vocab_size": 16384,
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1728,
        "seq_len": 512,
        "rope_theta": 10000.0,
        "batch_size": 16,
        "grad_accum": 4,
        "lr": 6e-4,
        "muon_lr": 0.02,
        "min_lr": 6e-5,
        "warmup_steps": 200,
    },
    "88m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 2048,
        "seq_len": 1024,
        "rope_theta": 100000.0,
        "batch_size": 8,
        "grad_accum": 8,
        "lr": 4.5e-4,
        "muon_lr": 0.018,
        "min_lr": 4.5e-5,
        "warmup_steps": 250,
    },
    "120m": {
        "vocab_size": 16384,
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
        "seq_len": 1024,
        "rope_theta": 100000.0,
        "batch_size": 8,
        "grad_accum": 8,
        "lr": 4e-4,
        "muon_lr": 0.015,
        "min_lr": 4e-5,
        "warmup_steps": 300,
    },
    "150m": {
        "vocab_size": 16384,
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
        "seq_len": 1024,
        "rope_theta": 100000.0,
        "batch_size": 8,
        "grad_accum": 8,
        "lr": 3.5e-4,
        "muon_lr": 0.015,
        "min_lr": 3.5e-5,
        "warmup_steps": 300,
    },
}

ALL_STAGES = ("data", "pretrain", "specialists", "merge", "dpo", "eval", "export")


def _count_unique_params(cfg: Dict[str, Any]) -> int:
    v = int(cfg["vocab_size"])
    h = int(cfg["hidden_size"])
    layers = int(cfg["num_layers"])
    nh = int(cfg["num_heads"])
    nkv = int(cfg["num_kv_heads"])
    ffn = int(cfg["intermediate_size"])
    hd = h // nh
    embed = v * h
    per_layer = (2 * h * h) + (2 * h * nkv * hd) + (2 * hd) + (2 * h) + (3 * h * ffn)
    return embed + (layers * per_layer) + h


def _filter_sft_subset(source_sft: str, out_jsonl: str, keywords: tuple, max_rows: int = 16000) -> int:
    """Filtra sft_chat.jsonl por palabras clave con fallback seguro si faltan coincidencias."""
    matched: List[Dict[str, Any]] = []
    fallback: List[Dict[str, Any]] = []
    with open(source_sft, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = (str(obj.get("user") or "") + " " + str(obj.get("assistant") or "")).lower()
            if not txt.strip():
                continue
            if any(k in txt for k in keywords):
                if len(matched) < max_rows:
                    matched.append(obj)
            elif len(fallback) < 1000:
                fallback.append(obj)
            if len(matched) >= max_rows:
                break
    if len(matched) < 200 and fallback:
        matched.extend(fallback[: max(0, 400 - len(matched))])
    return common.write_jsonl(out_jsonl, matched, dry_run=False)


def _run_helper_script(script_name: str, extra_args: List[str], dry_run: bool) -> None:
    script_path = os.path.join(common.SCRIPT_DIR, script_name)
    cmd = [sys.executable, "-B", script_path] + extra_args
    if dry_run:
        print(f"    [dry-run] helper: {' '.join(cmd)}", flush=True)
        return
    common.run_cmd(cmd, dry_run=False)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("40 - Orquestador maestro Branch-Train-Merge de 5 ramas.")
    parser.add_argument("--work_root", default="/content", help="Raiz donde se crean los work_dirs del pipeline (default /content).")
    parser.add_argument("--work_dir", default="", help="Work_dir base opcional (si se omite: <work_root>/mi_llm_<preset>).")
    parser.add_argument("--preset", choices=["53m", "88m", "120m", "150m"], default="53m")
    parser.add_argument("--merge_method", choices=["ties", "dare_ties"], default="ties")
    parser.add_argument("--stage", choices=["all"] + list(ALL_STAGES), default="all")
    parser.add_argument("--creator_name", default="Valentino")
    parser.add_argument("--target_steps", type=int, default=5000)
    parser.add_argument("--total_steps", type=int, default=15000)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--grpo_steps", type=int, default=60)
    parser.add_argument("--reason_steps", type=int, default=700)
    parser.add_argument("--dpo_steps", type=int, default=150)
    parser.add_argument("--density", type=float, default=0.5)
    parser.add_argument("--drop_rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45)
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile en pretrain/sft/reason.")
    parser.add_argument("--int8", action="store_true", help="Activa int8 en eval --mode numpy.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"40 - Pipeline Maestro BTM 5 Ramas ({args.preset} | merge={args.merge_method})")
    common.check_repo(args.dry_run)
    if args.target_steps < 1 or args.total_steps < args.target_steps:
        common.fail("--target_steps debe ser >= 1 y --total_steps >= --target_steps.")
    if args.sft_epochs < 1 or args.grpo_steps < 1 or args.reason_steps < 1 or args.dpo_steps < 1:
        common.fail("Los pasos/epocas de entrenamiento deben ser >= 1.")
    if not math.isfinite(args.density) or args.density <= 0.0 or args.density > 1.0:
        common.fail("--density debe estar en (0, 1].")
    if not math.isfinite(args.drop_rate) or args.drop_rate < 0.0 or args.drop_rate >= 1.0:
        common.fail("--drop_rate debe estar en [0, 1).")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    cfg = dict(PRESETS[args.preset])
    unique_params = _count_unique_params(cfg)
    use_grad_ckpt = args.preset != "53m"

    work_root = os.path.abspath(args.work_root)
    base_dir = os.path.abspath(args.work_dir) if args.work_dir else os.path.join(work_root, f"mi_llm_{args.preset}")
    code1_dir = f"{base_dir}_code"
    knowledge_dir = f"{base_dir}_knowledge"
    code2_dir = f"{base_dir}_code_grpo"
    reason_dir = f"{base_dir}_reason"
    eval_dir = f"{base_dir}_eval"
    release_dir = os.path.join(base_dir, "release")

    tokenizer = os.path.join(base_dir, "tokenizer.json")
    sft_base_jsonl = os.path.join(base_dir, "data", "sft_chat.jsonl")
    val_bin = os.path.join(base_dir, "data", "val_tokens.bin")
    val_meta = os.path.join(base_dir, "data", "val_meta.json")
    reason_jsonl = os.path.join(base_dir, "data", "sft_razonamiento_es_multiturno.jsonl")
    dpo_jsonl = os.path.join(base_dir, "data", "dpo_preferencias_es.jsonl")

    pretrain_ckpt = os.path.join(base_dir, "out", "millm_pretrain_fp16.pt")
    chat_ckpt = os.path.join(base_dir, "out", "millm_sft_fp16.pt")
    code1_ckpt = os.path.join(code1_dir, "out", "millm_sft_fp16.pt")
    knowledge_ckpt = os.path.join(knowledge_dir, "out", "millm_sft_fp16.pt")
    code2_ckpt = os.path.join(code2_dir, "out", "millm_grpo_fp16.pt")
    reason_out_name = "millm_reason_largo_fp16.pt"
    reason_ckpt = os.path.join(reason_dir, "out", reason_out_name)

    merged_ckpt = os.path.join(base_dir, "out", f"millm_btm_{args.merge_method}_fp16.pt")
    dpo_out_name = "millm_btm_dpo_fp16.pt"
    dpo_ckpt = os.path.join(base_dir, "out", dpo_out_name)
    report_md = os.path.join(base_dir, "reportes", f"release_gate_{args.preset}.md")
    report_json = os.path.join(base_dir, "reportes", f"release_gate_{args.preset}.json")
    model_name = f"MiLLM-ES-{args.preset.upper()}"
    model_slug = f"millm-es-{args.preset}"

    print(
        f"Preset '{args.preset}' ({unique_params:,} params unicos) | grad_checkpoint={'ON' if use_grad_ckpt else 'OFF'}\n"
        f"Arquitectura: hidden={cfg['hidden_size']} layers={cfg['num_layers']} "
        f"heads={cfg['num_heads']}:{cfg['num_kv_heads']} ffn={cfg['intermediate_size']} "
        f"seq={cfg['seq_len']} rope_theta={cfg['rope_theta']:g}\n"
        f"Base dir    : {base_dir}\n"
        f"Stage       : {args.stage}"
    )

    stages = list(ALL_STAGES) if args.stage == "all" else [args.stage]

    # 1) DATA
    if "data" in stages:
        common.print_header("Etapa 1/7: Data (profile v2 + held-out + razonamiento + DPO)")
        common.run_millm(
            [
                "data",
                "--work_dir", base_dir,
                "--profile", "v2",
                "--vocab_size", str(cfg["vocab_size"]),
                "--val_mb", "2.0",
            ],
            args.dry_run,
        )
        _run_helper_script(
            "22_datos_razonamiento_es.py",
            [
                "--work_dir", base_dir,
                "--out", reason_jsonl,
                "--creator_name", args.creator_name,
                "--model_name", model_name,
            ],
            args.dry_run,
        )
        _run_helper_script(
            "33_datos_preferencias_dpo_es.py",
            [
                "--work_dir", base_dir,
                "--out", dpo_jsonl,
                "--creator_name", args.creator_name,
                "--model_name", model_name,
            ],
            args.dry_run,
        )

    # 2) PRETRAIN
    if "pretrain" in stages:
        common.print_header("Etapa 2/7: Pretrain base")
        if args.stage == "pretrain":
            common.require_paths([os.path.join(base_dir, "data", "pretrain_tokens.bin"), tokenizer], args.dry_run)
        cmd_pre = [
            "pretrain",
            "--work_dir", base_dir,
            "--optimizer", "muon",
            "--use_qk_norm", "1",
            "--z_loss", "1e-4",
            "--vocab_size", str(cfg["vocab_size"]),
            "--hidden_size", str(cfg["hidden_size"]),
            "--num_layers", str(cfg["num_layers"]),
            "--num_heads", str(cfg["num_heads"]),
            "--num_kv_heads", str(cfg["num_kv_heads"]),
            "--intermediate_size", str(cfg["intermediate_size"]),
            "--target_steps", str(args.target_steps),
            "--total_steps", str(args.total_steps),
            "--batch_size", str(cfg["batch_size"]),
            "--grad_accum", str(cfg["grad_accum"]),
            "--seq_len", str(cfg["seq_len"]),
            "--rope_theta", str(cfg["rope_theta"]),
            "--lr", str(cfg["lr"]),
            "--muon_lr", str(cfg["muon_lr"]),
            "--min_lr", str(cfg["min_lr"]),
            "--warmup_steps", str(cfg["warmup_steps"]),
            "--save_every", "500",
            "--log_every", "100",
            "--eval_every", str(args.eval_every),
            "--metrics_out", os.path.join(base_dir, "out", "metrics.jsonl"),
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_pre.append("--grad_checkpoint")
        if args.compile:
            cmd_pre.append("--compile")
        common.run_millm(cmd_pre, args.dry_run)

    # 3) SPECIALISTS (5 ramas: chat, code1, knowledge, code2=SFT+GRPO, reason)
    if "specialists" in stages:
        common.print_header("Etapa 3/7: Especialistas BTM (5 ramas)")
        if args.stage == "specialists":
            common.require_paths([pretrain_ckpt, sft_base_jsonl, tokenizer], args.dry_run)

        sft_bs = 4 if use_grad_ckpt else 8
        sft_ga = 8 if use_grad_ckpt else 4

        # 3a) Chat SFT en base_dir
        cmd_chat = [
            "sft",
            "--work_dir", base_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(sft_bs),
            "--grad_accum", str(sft_ga),
            "--lr", "1e-4",
            "--muon_lr", "0.005",
            "--max_samples", "40000",
            "--save_every", "200",
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_chat.append("--grad_checkpoint")
        if args.compile:
            cmd_chat.append("--compile")
        common.run_millm(cmd_chat, args.dry_run)

        # Staging de los 4 work_dirs especialistas (solo cuando NO es --dry_run)
        if not args.dry_run:
            for sp_dir, link_pretrain in (
                (code1_dir, True),
                (knowledge_dir, True),
                (code2_dir, True),
                (reason_dir, False),
            ):
                common.prepare_specialist_work_dir(
                    sp_dir,
                    base_dir,
                    dry_run=False,
                    link_data=False,
                    link_pretrain=link_pretrain,
                )
            _filter_sft_subset(
                sft_base_jsonl,
                os.path.join(code1_dir, "data", "sft_chat.jsonl"),
                ("```", "def ", "python", "javascript", "<html", "funcion", "codigo"),
                max_rows=20000,
            )
            _filter_sft_subset(
                sft_base_jsonl,
                os.path.join(knowledge_dir, "data", "sft_chat.jsonl"),
                ("ciencia", "historia", "explica", "que es", "por que", "concepto", "energia"),
                max_rows=18000,
            )
            _filter_sft_subset(
                sft_base_jsonl,
                os.path.join(code2_dir, "data", "sft_chat.jsonl"),
                ("escribi", "implementa", "funcion", "algoritmo", "resuelve", "return "),
                max_rows=12000,
            )
            if not os.path.isfile(reason_jsonl):
                _run_helper_script(
                    "22_datos_razonamiento_es.py",
                    [
                        "--work_dir", base_dir,
                        "--out", reason_jsonl,
                        "--creator_name", args.creator_name,
                        "--model_name", model_name,
                    ],
                    dry_run=False,
                )
        else:
            print(f"[dry-run] En ejecucion real prepararia work_dirs especialistas con prepare_specialist_work_dir:")
            print(f"    - code1     : {code1_dir}")
            print(f"    - knowledge : {knowledge_dir}")
            print(f"    - code2     : {code2_dir}")
            print(f"    - reason    : {reason_dir}")

        # 3b) Code1 SFT
        cmd_code1 = [
            "sft",
            "--work_dir", code1_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(sft_bs),
            "--grad_accum", str(sft_ga),
            "--lr", "8e-5",
            "--muon_lr", "0.004",
            "--max_samples", "20000",
            "--save_every", "200",
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_code1.append("--grad_checkpoint")
        if args.compile:
            cmd_code1.append("--compile")
        common.run_millm(cmd_code1, args.dry_run)

        # 3c) Knowledge SFT
        cmd_know = [
            "sft",
            "--work_dir", knowledge_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(sft_bs),
            "--grad_accum", str(sft_ga),
            "--lr", "8e-5",
            "--muon_lr", "0.004",
            "--max_samples", "18000",
            "--save_every", "200",
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_know.append("--grad_checkpoint")
        if args.compile:
            cmd_know.append("--compile")
        common.run_millm(cmd_know, args.dry_run)

        # 3d) Code2: SFT problemas + GRPO con verificador Python
        cmd_code2_sft = [
            "sft",
            "--work_dir", code2_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(sft_bs),
            "--grad_accum", str(sft_ga),
            "--lr", "1e-4",
            "--muon_lr", "0.005",
            "--max_samples", "12000",
            "--save_every", "200",
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_code2_sft.append("--grad_checkpoint")
        if args.compile:
            cmd_code2_sft.append("--compile")
        common.run_millm(cmd_code2_sft, args.dry_run)

        common.run_millm(
            [
                "grpo",
                "--work_dir", code2_dir,
                "--steps", str(args.grpo_steps),
                "--group_size", "4",
                "--lr", "1e-5",
                "--kl_beta", "0.04",
                "--verifier_timeout", "10.0",
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

        # 3e) Reason R1 (<think>) desde chat_ckpt
        cmd_reason = [
            "reason",
            "--work_dir", reason_dir,
            "--base_ckpt", chat_ckpt,
            "--out_name", reason_out_name,
            "--data", reason_jsonl,
            "--steps", str(args.reason_steps),
            "--batch_size", "4",
            "--grad_accum", "4",
            "--lr", "4e-5",
            "--think_weight", "2.5",
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
        ]
        if use_grad_ckpt:
            cmd_reason.append("--grad_checkpoint")
        if args.compile:
            cmd_reason.append("--compile")
        common.run_millm(cmd_reason, args.dry_run)

    # 4) MERGE (TIES o DARE-TIES sobre las 5 ramas)
    if "merge" in stages:
        common.print_header(f"Etapa 4/7: Merge BTM 5 ramas ({args.merge_method})")
        if args.stage == "merge":
            common.require_paths(
                [pretrain_ckpt, chat_ckpt, code1_ckpt, knowledge_ckpt, code2_ckpt, reason_ckpt],
                args.dry_run,
            )
        merge_ckpts = [chat_ckpt, code1_ckpt, knowledge_ckpt, code2_ckpt, reason_ckpt]
        merge_scales = ["0.40", "0.30", "0.25", "0.30", "0.25"]
        cmd_merge = [
            "merge",
            "--method", str(args.merge_method),
            "--base", pretrain_ckpt,
            "--ckpts",
        ] + merge_ckpts + [
            "--scales",
        ] + merge_scales + [
            "--density", str(args.density),
        ]
        if args.merge_method == "dare_ties":
            cmd_merge.extend(["--drop_rate", str(args.drop_rate), "--seed", str(args.seed)])
        cmd_merge.extend(["--out", merged_ckpt, "--chunk_mb", str(args.chunk_mb)])
        common.run_millm(cmd_merge, args.dry_run)

    # 5) DPO
    if "dpo" in stages:
        common.print_header("Etapa 5/7: Alineacion DPO sobre modelo fusionado")
        if not args.dry_run and not os.path.isfile(dpo_jsonl):
            _run_helper_script(
                "33_datos_preferencias_dpo_es.py",
                [
                    "--work_dir", base_dir,
                    "--out", dpo_jsonl,
                    "--creator_name", args.creator_name,
                    "--model_name", model_name,
                ],
                dry_run=False,
            )
        if args.stage == "dpo":
            common.require_paths([tokenizer, merged_ckpt], args.dry_run)
        common.run_millm(
            [
                "dpo",
                "--work_dir", base_dir,
                "--base_ckpt", merged_ckpt,
                "--data", dpo_jsonl,
                "--steps", str(args.dpo_steps),
                "--lr", "5e-6",
                "--beta", "0.1",
                "--batch_size", "2",
                "--grad_accum", "4",
                "--dtype", str(args.dtype),
                "--out_name", dpo_out_name,
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

    # 6) EVAL (Release Gate)
    if "eval" in stages:
        common.print_header("Etapa 6/7: Evaluacion Release Gate (golden + val_bpb)")
        if args.stage == "eval":
            common.require_paths([tokenizer, dpo_ckpt], args.dry_run)
        if not args.dry_run:
            common.ensure_dir(eval_dir, dry_run=False)
            common.link_or_copy(tokenizer, os.path.join(eval_dir, "tokenizer.json"), dry_run=False)
            common.link_or_copy(dpo_ckpt, os.path.join(eval_dir, dpo_out_name), dry_run=False)
            common.ensure_dir(os.path.dirname(report_md), dry_run=False)
        cmd_eval = [
            "eval",
            "--mode", "numpy",
            "--model_dir", eval_dir,
            "--ckpts", dpo_out_name,
            "--golden",
            "--out_md", report_md,
            "--out_json", report_json,
            "--temperature", "0.45",
            "--max_new_tokens", "160",
            "--verifier_timeout", "5.0",
        ]
        if args.dry_run or os.path.isfile(val_bin):
            cmd_eval.extend(["--val_bin", val_bin])
            if args.dry_run or os.path.isfile(val_meta):
                cmd_eval.extend(["--val_meta", val_meta])
        if args.int8:
            cmd_eval.append("--int8")
        common.run_millm(cmd_eval, args.dry_run)

    # 7) EXPORT (Safetensors + GGUF Q8_0 + Modelfile)
    if "export" in stages:
        common.print_header("Etapa 7/7: Export Release (Safetensors + GGUF Q8_0 + Modelfile)")
        if args.stage == "export":
            common.require_paths([tokenizer, dpo_ckpt], args.dry_run)
        common.ensure_dir(release_dir, args.dry_run)
        common.link_or_copy(tokenizer, os.path.join(release_dir, "tokenizer.json"), args.dry_run)
        common.run_millm(
            [
                "export-safetensors",
                "--ckpt", dpo_ckpt,
                "--out", os.path.join(release_dir, f"{model_slug}.safetensors"),
                "--dtype", "f16",
            ],
            args.dry_run,
        )
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", dpo_ckpt,
                "--tokenizer", tokenizer,
                "--out", os.path.join(release_dir, f"{model_slug}-q8_0.gguf"),
                "--quant", "q8_0",
                "--name", model_name,
                "--modelfile", os.path.join(release_dir, "Modelfile"),
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
