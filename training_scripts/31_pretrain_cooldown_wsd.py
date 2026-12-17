#!/usr/bin/env python3
"""31 - Fase corta de cooldown / decay WSD sobre un checkpoint preentrenado.

Objetivo:
    Ejecutar una fase corta de decaimiento final (Warmup-Stable-Decay / cooldown)
    partiendo desde --init_from con learning rate bajo y decaimiento coseno hacia
    --min_lr para estabilizar pesos y bajar val_bpb/val_ppl antes de SFT o fusion.

Base requerida:
    <work_dir>/data/pretrain_tokens.bin, <work_dir>/tokenizer.json y checkpoint previo
    en --init_from (default <work_dir>/out/millm_pretrain_fp16.pt).

Salida:
    <work_dir>/out/millm_pretrain_fp16.pt (+ .partN de <= --chunk_mb MB)
    <work_dir>/out/metrics.jsonl
    <work_dir>/checkpoints/pretrain_resume.pt

Costo aproximado T4:
    10-30 minutos (500 pasos segun tamano del modelo 53M..150M).

Orden recomendado:
    Paso 31 de 40. Despues de 05/06/21/28/30 (pretrain o extension de contexto).
    Antes de 07/32 (SFT).

Uso:
    python3 training_scripts/31_pretrain_cooldown_wsd.py --work_dir /content/mi_llm --preset 53m --fresh --dry_run
    python3 training_scripts/31_pretrain_cooldown_wsd.py --work_dir /content/mi_llm_88m --preset 88m --optimizer muon --fresh --dry_run
"""

import os
from typing import Any, Dict

import _common as common


PRESETS: Dict[str, Dict[str, Any]] = {
    "53m": {
        "hidden_size": 640,
        "num_layers": 10,
        "num_heads": 10,
        "num_kv_heads": 2,
        "intermediate_size": 1728,
        "seq_len": 512,
        "rope_theta": 10000.0,
    },
    "88m": {
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 2048,
        "seq_len": 1024,
        "rope_theta": 100000.0,
    },
    "120m": {
        "hidden_size": 768,
        "num_layers": 16,
        "num_heads": 12,
        "num_kv_heads": 4,
        "intermediate_size": 2304,
        "seq_len": 1024,
        "rope_theta": 100000.0,
    },
    "150m": {
        "hidden_size": 896,
        "num_layers": 16,
        "num_heads": 14,
        "num_kv_heads": 2,
        "intermediate_size": 2432,
        "seq_len": 1024,
        "rope_theta": 100000.0,
    },
}


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("31 - Fase corta de cooldown / decay WSD sobre checkpoint preentrenado.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir con data/ y tokenizer.json.")
    parser.add_argument("--preset", choices=["53m", "88m", "120m", "150m"], default="53m", help="Preset de arquitectura.")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--init_from", default="", help="Checkpoint .pt base (default <work_dir>/out/millm_pretrain_fp16.pt).")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--seq_len", type=int, default=None, help="Sobreescribe seq_len del preset.")
    parser.add_argument("--rope_theta", type=float, default=None, help="Sobreescribe rope_theta del preset.")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="LR inicial de cooldown AdamW (default 1.5e-4).")
    parser.add_argument("--muon_lr", type=float, default=0.005, help="LR inicial de cooldown Muon (default 0.005).")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="LR minimo final (default 1e-5).")
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--target_steps", type=int, default=500)
    parser.add_argument("--total_steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--eval_blocks", type=int, default=32)
    parser.add_argument("--metrics_out", default="", help="JSONL de metricas (default <work_dir>/out/metrics.jsonl).")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/pretrain_resume.pt antes de iniciar cooldown.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"31 - Cooldown / Decay WSD ({args.preset}, optimizer={args.optimizer})")
    common.check_repo(args.dry_run)
    if args.target_steps < 1:
        common.fail("--target_steps debe ser >= 1.")
    if args.total_steps < args.target_steps:
        common.fail("--total_steps debe ser >= --target_steps.")
    if args.eval_every < 0:
        common.fail("--eval_every debe ser >= 0.")
    if args.eval_blocks < 1:
        common.fail("--eval_blocks debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    tokens_bin = os.path.join(work_dir, "data", "pretrain_tokens.bin")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    init_from = os.path.abspath(args.init_from) if args.init_from else os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    out_pt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    metrics_out = os.path.abspath(args.metrics_out) if args.metrics_out else os.path.join(work_dir, "out", "metrics.jsonl")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_PRETRAIN)

    common.require_paths(
        [tokens_bin, tokenizer, init_from],
        args.dry_run,
        hint="Necesitas data/pretrain_tokens.bin, tokenizer.json y un checkpoint previo en --init_from.",
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_PRETRAIN, args.dry_run)
    elif os.path.exists(resume_path):
        common.warn(
            f"Existe {resume_path}; pretrain lo reanuda antes de leer --init_from. "
            "Para arrancar el cooldown limpio desde --init_from, pasa --fresh."
        )

    cfg = dict(PRESETS[args.preset])
    if args.seq_len is not None:
        cfg["seq_len"] = args.seq_len
    if args.rope_theta is not None:
        cfg["rope_theta"] = args.rope_theta

    print(
        f"Preset={args.preset} ({cfg['hidden_size']}/{cfg['num_layers']}/{cfg['num_heads']}/"
        f"{cfg['num_kv_heads']}/{cfg['intermediate_size']}) | seq_len={cfg['seq_len']} | "
        f"lr={args.lr:g} muon_lr={args.muon_lr:g} min_lr={args.min_lr:g}"
    )
    print(f"Checkpoint inicial: {init_from}")

    cmd = [
        "pretrain",
        "--work_dir", work_dir,
        "--optimizer", str(args.optimizer),
        "--use_qk_norm", "1",
        "--z_loss", "1e-4",
        "--vocab_size", str(args.vocab_size),
        "--hidden_size", str(cfg["hidden_size"]),
        "--num_layers", str(cfg["num_layers"]),
        "--num_heads", str(cfg["num_heads"]),
        "--num_kv_heads", str(cfg["num_kv_heads"]),
        "--intermediate_size", str(cfg["intermediate_size"]),
        "--rope_theta", str(cfg["rope_theta"]),
        "--target_steps", str(args.target_steps),
        "--total_steps", str(args.total_steps),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--seq_len", str(cfg["seq_len"]),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--min_lr", str(args.min_lr),
        "--warmup_steps", str(args.warmup_steps),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--eval_every", str(args.eval_every),
        "--eval_blocks", str(args.eval_blocks),
        "--metrics_out", metrics_out,
        "--init_from", init_from,
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_pretrain_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 07_sft_chat_es.py o 32_sft_lora_eficiente.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
