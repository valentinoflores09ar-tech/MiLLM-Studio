#!/usr/bin/env python3
"""50 - Pipeline completo MiLLM-ES v3 500M (A100 40/80 GB) en espanol + codigo + razonamiento.

Objetivo:
    Orquestar el entrenamiento de extremo a extremo del modelo insignia MiLLM-ES v3 500M
    (501,093,888 parametros unicos con embeddings compartidos, GQA 20:4, QK-Norm,
    SwiGLU 3584, vocab 32000, seq_len 2048, rope_theta 100000):
      1) data     : corpus ES/codigo v2 deduplicado + BPE 32k + held-out + datos 22 y 33.
      2) pretrain : Muon + AdamW, QK-Norm, z-Loss 1e-4, bf16 + grad_checkpoint.
      3) cooldown : decaimiento WSD (Warmup-Stable-Decay) para bajar val_bpb antes de SFT.
      4) sft      : SFT limpio de 1 sola epoca para evitar memorizar frases ancla repetidas.
      5) dpo      : alineacion DPO de seguimiento contra muletillas y derrapes conversacionales.
      6) reason   : razonamiento multi-turno estilo R1 (<think>...</think>).
      7) eval     : Release Gate con 30 prompts golden + codigo AST + val_bpb held-out.
      8) gguf     : exportacion .safetensors (f16) + GGUF q8_0 y q4_0 + Modelfile Ollama.

Base requerida:
    GPU NVIDIA A100 (40/80 GB VRAM) en Colab Pro+/Cloud para entrenar (bf16 + --compile).
    Inferencia GGUF q4_0 (~277 MB) y q8_0 (~507 MB) corre en PCs de 4-64 GB RAM y MiLLM-Box.

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt
    <work_dir>/out/millm_sft_fp16.pt
    <work_dir>/out/millm_dpo_fp16.pt
    <work_dir>/out/millm_es_500m_v3_fp16.pt
    <work_dir>/out/release_gate_500m.{md,json}
    <work_dir>/out/millm-es-v3-500m.safetensors
    <work_dir>/out/millm-es-v3-500m-q8_0.gguf
    <work_dir>/out/millm-es-v3-500m-q4_0.gguf
    <work_dir>/out/Modelfile
    <work_dir>/checkpoints/{pretrain,sft,dpo,reason}_resume.pt

Costo aproximado (A100 40/80 GB, bf16 + --compile, sesiones reanudables en Drive):
    data: 40-75 min | pretrain (5k pasos/tramo): ~2.5-4 h | cooldown (500 pasos): ~20-35 min
    sft (1 epoca): ~25-45 min | dpo (150 pasos): ~12-22 min | reason (800 pasos): ~25-40 min
    eval + gguf: ~5-12 min.

Orden recomendado:
    Paso 50 de 50. Pipeline maestro insignia v3 500M (escala 47_pipeline_300m_a100_es.py).

Uso:
    python3 training_scripts/50_pipeline_500m_a100_es.py --work_dir /content/mi_llm_500m --stage all --dry_run
    python3 training_scripts/50_pipeline_500m_a100_es.py --work_dir /content/mi_llm_500m --stage pretrain --compile
"""

import os
import shutil
import sys
from typing import Dict

import _common as common

# Exacto contra millm_studio/model.py (tied embeddings + QK-Norm + GQA 20:4 + SwiGLU 3584):
#   embed: 32000 * 1280 = 40,960,000
#   capa : q(1280*1280) + k(1280*256) + v(1280*256) + o(1280*1280)
#          + qk_norm(2*64) + rms_norms(2*1280) + swiglu(3*1280*3584) = 17,697,408
#   26 capas: 26 * 17,697,408 = 460,132,608
#   norm final: 1,280
#   total unico = 501,093,888 (~501.1M parametros)
PARAMS_500M = 501_093_888

CFG: Dict[str, object] = {
    "vocab_size": 32000,
    "hidden_size": 1280,
    "num_layers": 26,
    "num_heads": 20,
    "num_kv_heads": 4,
    "intermediate_size": 3584,
    "seq_len": 2048,
    "rope_theta": 100000.0,
}

STAGES = ("data", "pretrain", "cooldown", "sft", "dpo", "reason", "eval", "gguf")


def compute_exact_params(cfg: Dict[str, object] = CFG, use_qk_norm: bool = True) -> int:
    """Calcula los parametros unicos exactos segun millm_studio/model.py."""
    vocab = int(cfg["vocab_size"])
    hidden = int(cfg["hidden_size"])
    layers = int(cfg["num_layers"])
    heads = int(cfg["num_heads"])
    kv_heads = int(cfg["num_kv_heads"])
    ffn = int(cfg["intermediate_size"])
    head_dim = hidden // heads
    embed = vocab * hidden
    per_layer = (
        hidden * hidden
        + 2 * hidden * (kv_heads * head_dim)
        + hidden * hidden
        + (2 * head_dim if use_qk_norm else 0)
        + 2 * hidden
        + 3 * hidden * ffn
    )
    return embed + layers * per_layer + hidden


def _stage_eval_bundle(eval_dir: str, tokenizer_path: str, ckpt_path: str, dry_run: bool) -> None:
    """Prepara <work_dir>/eval_bundle con tokenizer.json + ckpt (sin tocar disco en dry_run)."""
    if dry_run:
        print(f"[dry-run] stage {eval_dir} <- {tokenizer_path}, {ckpt_path}", flush=True)
        return
    os.makedirs(eval_dir, exist_ok=True)
    for src in (tokenizer_path, ckpt_path):
        dst = os.path.join(eval_dir, os.path.basename(src))
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser(
        "50 - Pipeline completo MiLLM-ES v3 500M (A100, WSD cooldown + SFT 1 epoca + DPO + R1 + Gate + GGUF)."
    )
    parser.add_argument(
        "--work_dir",
        default="/content/mi_llm_500m",
        help="Work_dir destino (default /content/mi_llm_500m).",
    )
    parser.add_argument(
        "--stage",
        choices=["all", *STAGES],
        default="all",
        help="Etapa a ejecutar (default all).",
    )
    parser.add_argument("--creator_name", default="Valentino", help="Nombre del creador en datos de identidad.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista (default 42).")
    parser.add_argument("--target_steps", type=int, default=5000, help="Pasos objetivo de esta corrida de pretrain.")
    parser.add_argument("--total_steps", type=int, default=60000, help="Horizonte total del schedule de pretrain.")
    parser.add_argument("--cooldown_steps", type=int, default=500, help="Pasos de decaimiento WSD (default 500).")
    parser.add_argument("--cooldown_lr", type=float, default=8e-5, help="LR inicial AdamW en cooldown WSD.")
    parser.add_argument("--cooldown_muon_lr", type=float, default=0.003, help="LR inicial Muon en cooldown WSD.")
    parser.add_argument("--cooldown_min_lr", type=float, default=1e-5, help="LR final en cooldown WSD.")
    parser.add_argument(
        "--cooldown_fresh",
        action="store_true",
        help="Limpia checkpoints/pretrain_resume.pt antes de iniciar el cooldown desde millm_pretrain_fp16.pt.",
    )
    parser.add_argument("--wiki_mb", type=int, default=500, help="MB de texto ES/codigo a construir en etapa data.")
    parser.add_argument("--shard_mb", type=int, default=256, help="MB por shard uint16 en data/shards/ (0 = sin shards).")
    parser.add_argument("--val_mb", type=float, default=4.0, help="MB reservados held-out (0 = desactivar).")
    parser.add_argument("--es_mb", type=int, default=60, help="MB maximos de espanol para entrenar el BPE 32k.")
    parser.add_argument("--code_mb", type=int, default=60, help="MB maximos de codigo para entrenar el BPE 32k.")
    parser.add_argument("--batch_size", type=int, default=2, help="Micro-batch de pretrain/cooldown (A100).")
    parser.add_argument("--grad_accum", type=int, default=16, help="Grad accum de pretrain/cooldown.")
    parser.add_argument("--lr", type=float, default=2e-4, help="LR AdamW de pretrain.")
    parser.add_argument("--muon_lr", type=float, default=0.008, help="LR Muon de pretrain.")
    parser.add_argument("--min_lr", type=float, default=2e-5, help="LR minimo de pretrain.")
    parser.add_argument("--warmup_steps", type=int, default=600, help="Pasos de warmup de pretrain.")
    parser.add_argument("--sft_epochs", type=int, default=1, help="Epocas de SFT (default 1, evita repeticion ancla).")
    parser.add_argument("--sft_batch_size", type=int, default=2)
    parser.add_argument("--sft_grad_accum", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=5e-5)
    parser.add_argument("--sft_muon_lr", type=float, default=0.0025)
    parser.add_argument("--sft_max_samples", type=int, default=50000)
    parser.add_argument("--dpo_steps", type=int, default=150, help="Pasos DPO de seguimiento tras SFT.")
    parser.add_argument("--dpo_lr", type=float, default=5e-6)
    parser.add_argument("--dpo_beta", type=float, default=0.1)
    parser.add_argument("--dpo_batch_size", type=int, default=2)
    parser.add_argument("--dpo_grad_accum", type=int, default=4)
    parser.add_argument("--dpo_data", default="", help="JSONL DPO opcional (default <work_dir>/data/dpo_preferencias_es.jsonl).")
    parser.add_argument("--reason_steps", type=int, default=800, help="Pasos de razonamiento multi-turno R1.")
    parser.add_argument("--reason_batch_size", type=int, default=2)
    parser.add_argument("--reason_grad_accum", type=int, default=8)
    parser.add_argument("--reason_lr", type=float, default=1.2e-5)
    parser.add_argument("--think_weight", type=float, default=2.0)
    parser.add_argument("--eval_mode", choices=["numpy", "local"], default="numpy")
    parser.add_argument("--eval_val_seq_len", type=int, default=512)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile (recomendado en A100).")
    parser.add_argument("--hf_mix", action="store_true", help="Suma dialogos ES abiertos de HF en receta 22.")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"50 - Pipeline MiLLM-ES v3 500M (A100, {PARAMS_500M:,} params)")
    common.check_repo(args.dry_run)

    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.cooldown_steps < 1:
        common.fail("--cooldown_steps debe ser >= 1.")
    if args.sft_epochs < 1 or args.sft_max_samples < 1:
        common.fail("--sft_epochs y --sft_max_samples deben ser >= 1.")
    if args.dpo_steps < 1 or args.dpo_beta <= 0.0:
        common.fail("--dpo_steps debe ser >= 1 y --dpo_beta > 0.")
    if args.reason_steps < 1:
        common.fail("--reason_steps debe ser >= 1.")
    if args.wiki_mb < 1 or args.es_mb < 1 or args.code_mb < 1:
        common.fail("--wiki_mb, --es_mb y --code_mb deben ser >= 1.")
    if args.val_mb < 0 or args.chunk_mb < 0:
        common.fail("--val_mb y --chunk_mb deben ser >= 0.")
    if args.eval_val_seq_len < 8:
        common.fail("--eval_val_seq_len debe ser >= 8.")
    if (
        min(
            args.batch_size,
            args.grad_accum,
            args.sft_batch_size,
            args.sft_grad_accum,
            args.dpo_batch_size,
            args.dpo_grad_accum,
            args.reason_batch_size,
            args.reason_grad_accum,
        )
        < 1
    ):
        common.fail("Los batch_size y grad_accum deben ser >= 1.")

    work_dir = os.path.abspath(args.work_dir)
    tokenizer_path = os.path.join(work_dir, "tokenizer.json")
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    val_bin = os.path.join(work_dir, "data", "val_tokens.bin")
    val_meta = os.path.join(work_dir, "data", "val_meta.json")
    sft_jsonl = os.path.join(work_dir, "data", "sft_chat.jsonl")
    reason_jsonl = os.path.join(work_dir, "data", "sft_razonamiento_es_multiturno.jsonl")
    dpo_jsonl = (
        os.path.abspath(args.dpo_data)
        if args.dpo_data
        else os.path.join(work_dir, "data", "dpo_preferencias_es.jsonl")
    )

    pretrain_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    sft_ckpt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    dpo_name = "millm_dpo_fp16.pt"
    dpo_ckpt = os.path.join(work_dir, "out", dpo_name)
    final_name = "millm_es_500m_v3_fp16.pt"
    final_ckpt = os.path.join(work_dir, "out", final_name)

    metrics_out = os.path.join(work_dir, "out", "metrics.jsonl")
    cooldown_metrics_out = os.path.join(work_dir, "out", "cooldown_metrics.jsonl")
    sft_metrics_out = os.path.join(work_dir, "out", "sft_metrics.jsonl")
    dpo_metrics_out = os.path.join(work_dir, "out", "dpo_metrics.jsonl")
    reason_metrics_out = os.path.join(work_dir, "out", "reason_metrics.jsonl")

    eval_dir = os.path.join(work_dir, "eval_bundle")
    eval_md = os.path.join(work_dir, "out", "release_gate_500m.md")
    eval_json = os.path.join(work_dir, "out", "release_gate_500m.json")

    sf_out = os.path.join(work_dir, "out", "millm-es-v3-500m.safetensors")
    gguf_q8_out = os.path.join(work_dir, "out", "millm-es-v3-500m-q8_0.gguf")
    gguf_q4_out = os.path.join(work_dir, "out", "millm-es-v3-500m-q4_0.gguf")
    modelfile_out = os.path.join(work_dir, "out", "Modelfile")

    print(
        f"Modelo MiLLM-ES v3 500M ({PARAMS_500M:,} params exactos): "
        f"vocab={CFG['vocab_size']} hidden={CFG['hidden_size']} capas={CFG['num_layers']} "
        f"heads={CFG['num_heads']}:{CFG['num_kv_heads']} ffn={CFG['intermediate_size']} "
        f"seq={CFG['seq_len']} theta={CFG['rope_theta']:g} dtype={args.dtype}"
    )
    print(
        "HARDWARE: Entrenamiento en NVIDIA A100 40/80 GB (bf16 + grad_checkpoint + Drive multi-sesion). "
        "Inferencia cuantizada GGUF q4_0 (~277 MB) / q8_0 (~507 MB) corre en PCs de 4-64 GB RAM y MiLLM-Box."
    )

    stages = list(STAGES) if args.stage == "all" else [args.stage]

    if "data" in stages:
        common.run_millm(
            [
                "data",
                "--work_dir", work_dir,
                "--vocab_size", str(CFG["vocab_size"]),
                "--profile", "v3",
                "--shard_mb", str(args.shard_mb),
                "--wiki_mb", str(args.wiki_mb),
                "--val_mb", str(args.val_mb),
                "--es_mb", str(args.es_mb),
                "--code_mb", str(args.code_mb),
            ],
            args.dry_run,
        )
        script_22 = os.path.join(common.SCRIPT_DIR, "22_datos_razonamiento_es.py")
        cmd_22 = [
            sys.executable,
            "-B",
            script_22,
            "--work_dir", work_dir,
            "--out", reason_jsonl,
            "--creator_name", args.creator_name,
            "--model_name", "MiLLM-ES v3 500M",
        ]
        if args.hf_mix:
            cmd_22.append("--hf_mix")
        common.run_cmd(cmd_22, dry_run=args.dry_run)

        script_33 = os.path.join(common.SCRIPT_DIR, "33_datos_preferencias_dpo_es.py")
        cmd_33 = [
            sys.executable,
            "-B",
            script_33,
            "--work_dir", work_dir,
            "--out", dpo_jsonl,
        ]
        common.run_cmd(cmd_33, dry_run=args.dry_run)

    if "pretrain" in stages:
        if args.stage == "pretrain":
            common.require_paths([tokens_bin, tokenizer_path], args.dry_run)
        cmd_pre = [
            "pretrain",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--use_qk_norm", "1",
            "--z_loss", "1e-4",
            "--vocab_size", str(CFG["vocab_size"]),
            "--hidden_size", str(CFG["hidden_size"]),
            "--num_layers", str(CFG["num_layers"]),
            "--num_heads", str(CFG["num_heads"]),
            "--num_kv_heads", str(CFG["num_kv_heads"]),
            "--intermediate_size", str(CFG["intermediate_size"]),
            "--target_steps", str(args.target_steps),
            "--total_steps", str(args.total_steps),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--seq_len", str(CFG["seq_len"]),
            "--rope_theta", str(CFG["rope_theta"]),
            "--lr", str(args.lr),
            "--muon_lr", str(args.muon_lr),
            "--min_lr", str(args.min_lr),
            "--warmup_steps", str(args.warmup_steps),
            "--save_every", "500",
            "--log_every", "100",
            "--eval_every", "500",
            "--eval_blocks", "32",
            "--metrics_out", metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_pre.append("--compile")
        common.run_millm(cmd_pre, args.dry_run)

    if "cooldown" in stages:
        if args.stage == "cooldown":
            common.require_paths([tokens_bin, tokenizer_path, pretrain_ckpt], args.dry_run)
        if args.cooldown_fresh:
            common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
        cmd_cd = [
            "pretrain",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--use_qk_norm", "1",
            "--z_loss", "1e-4",
            "--vocab_size", str(CFG["vocab_size"]),
            "--hidden_size", str(CFG["hidden_size"]),
            "--num_layers", str(CFG["num_layers"]),
            "--num_heads", str(CFG["num_heads"]),
            "--num_kv_heads", str(CFG["num_kv_heads"]),
            "--intermediate_size", str(CFG["intermediate_size"]),
            "--target_steps", str(args.cooldown_steps),
            "--total_steps", str(args.cooldown_steps),
            "--batch_size", str(args.batch_size),
            "--grad_accum", str(args.grad_accum),
            "--seq_len", str(CFG["seq_len"]),
            "--rope_theta", str(CFG["rope_theta"]),
            "--lr", str(args.cooldown_lr),
            "--muon_lr", str(args.cooldown_muon_lr),
            "--min_lr", str(args.cooldown_min_lr),
            "--warmup_steps", "20",
            "--save_every", "250",
            "--log_every", "50",
            "--eval_every", "100",
            "--eval_blocks", "32",
            "--metrics_out", cooldown_metrics_out,
            "--init_from", pretrain_ckpt,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_cd.append("--compile")
        common.run_millm(cmd_cd, args.dry_run)

    if "sft" in stages:
        if args.stage == "sft":
            common.require_paths([pretrain_ckpt, sft_jsonl, tokenizer_path], args.dry_run)
        cmd_sft = [
            "sft",
            "--work_dir", work_dir,
            "--optimizer", "muon",
            "--epochs", str(args.sft_epochs),
            "--batch_size", str(args.sft_batch_size),
            "--grad_accum", str(args.sft_grad_accum),
            "--lr", str(args.sft_lr),
            "--muon_lr", str(args.sft_muon_lr),
            "--max_samples", str(args.sft_max_samples),
            "--seed", str(args.seed),
            "--save_every", "200",
            "--metrics_out", sft_metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_sft.append("--compile")
        common.run_millm(cmd_sft, args.dry_run)

    if "dpo" in stages:
        if args.stage == "dpo":
            common.require_paths([sft_ckpt, dpo_jsonl, tokenizer_path], args.dry_run)
        cmd_dpo = [
            "dpo",
            "--work_dir", work_dir,
            "--base_ckpt", sft_ckpt,
            "--data", dpo_jsonl,
            "--steps", str(args.dpo_steps),
            "--lr", str(args.dpo_lr),
            "--beta", str(args.dpo_beta),
            "--batch_size", str(args.dpo_batch_size),
            "--grad_accum", str(args.dpo_grad_accum),
            "--seed", str(args.seed),
            "--save_every", "50",
            "--metrics_out", dpo_metrics_out,
            "--dtype", str(args.dtype),
            "--chunk_mb", str(args.chunk_mb),
            "--out_name", dpo_name,
        ]
        common.run_millm(cmd_dpo, args.dry_run)

    if "reason" in stages:
        if args.stage == "reason":
            common.require_paths([dpo_ckpt, reason_jsonl, tokenizer_path], args.dry_run)
        cmd_reason = [
            "reason",
            "--work_dir", work_dir,
            "--base_ckpt", dpo_ckpt,
            "--data", reason_jsonl,
            "--out_name", final_name,
            "--steps", str(args.reason_steps),
            "--batch_size", str(args.reason_batch_size),
            "--grad_accum", str(args.reason_grad_accum),
            "--lr", str(args.reason_lr),
            "--think_weight", str(args.think_weight),
            "--seed", str(args.seed),
            "--save_every", "100",
            "--metrics_out", reason_metrics_out,
            "--dtype", str(args.dtype),
            "--grad_checkpoint",
            "--chunk_mb", str(args.chunk_mb),
        ]
        if args.compile:
            cmd_reason.append("--compile")
        common.run_millm(cmd_reason, args.dry_run)

    if "eval" in stages:
        if args.stage == "eval":
            common.require_paths([final_ckpt, tokenizer_path], args.dry_run)
        _stage_eval_bundle(eval_dir, tokenizer_path, final_ckpt, args.dry_run)
        cmd_eval = [
            "eval",
            "--mode", str(args.eval_mode),
            "--model_dir", eval_dir,
            "--ckpts", final_name,
            "--golden",
            "--val_seq_len", str(args.eval_val_seq_len),
            "--out_md", eval_md,
            "--out_json", eval_json,
            "--temperature", "0.45",
            "--top_p", "0.9",
            "--max_new_tokens", "160",
            "--repetition_penalty", "1.15",
        ]
        if args.dry_run or os.path.isfile(val_bin):
            cmd_eval.extend(["--val_bin", val_bin])
            if args.dry_run or os.path.isfile(val_meta):
                cmd_eval.extend(["--val_meta", val_meta])
        common.run_millm(cmd_eval, args.dry_run)

    if "gguf" in stages:
        if args.stage == "gguf":
            common.require_paths([final_ckpt, tokenizer_path], args.dry_run)
        common.run_millm(
            [
                "export-safetensors",
                "--ckpt", final_ckpt,
                "--out", sf_out,
                "--dtype", "f16",
            ],
            args.dry_run,
        )
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", final_ckpt,
                "--tokenizer", tokenizer_path,
                "--out", gguf_q8_out,
                "--quant", "q8_0",
                "--name", "MiLLM-ES-v3-500M",
                "--modelfile", modelfile_out,
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", final_ckpt,
                "--tokenizer", tokenizer_path,
                "--out", gguf_q4_out,
                "--quant", "q4_0",
                "--name", "MiLLM-ES-v3-500M",
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )
        print(
            "Nota: para comprimir al formato propio .mia: "
            f"mia compress --input {sf_out} --output {os.path.join(work_dir, 'out', 'millm-es-v3-500m-ultra.mia')} "
            f"--profile ultra --tokenizer {tokenizer_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
