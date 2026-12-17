#!/usr/bin/env python3
"""32 - SFT eficiente en VRAM con adaptadores LoRA (rank 16, alpha 32, fusionado al exportar).

Objetivo:
    Ajustar un modelo base preentrenado (53M, 88M, 120M, 150M o 250M) con muy bajo
    consumo de VRAM usando adaptadores LoRA (--lora_rank 16 --lora_alpha 32) sobre
    proyecciones de atencion y MLP, junto con gradient checkpointing y AMP --dtype auto.
    Al terminar, `millm_studio sft` guarda el adaptador y fusiona LoRA en
    millm_sft_fp16.pt listo para inferencia o exportacion.

Base requerida:
    <work_dir>/data/sft_chat.jsonl, <work_dir>/tokenizer.json y
    <work_dir>/out/millm_pretrain_fp16.pt (recetas 02/25 + pretrain).

Salida:
    <work_dir>/out/millm_lora_adapter.pt (adaptadores LoRA livianos)
    <work_dir>/out/millm_sft_fp16.pt     (pesos fusionados + .partN <= --chunk_mb MB)
    <work_dir>/checkpoints/sft_resume.pt

Costo aproximado T4:
    20-40 minutos (2 epocas, menor VRAM pico que SFT completo).

Orden recomendado:
    Paso 32 de 40. Despues de 05/06/21/28/29/30/31. Antes de evaluar (16) o exportar GGUF/Safetensors.

Uso:
    python3 training_scripts/32_sft_lora_eficiente.py --work_dir /content/mi_llm [--fresh] [--dry_run]
"""

import math
import os

import _common as common


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("32 - SFT eficiente en VRAM con adaptadores LoRA.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir del modelo a ajustar.")
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw", help="Optimizador (default adamw).")
    parser.add_argument("--lora_rank", type=int, default=16, help="Rango LoRA (default 16).")
    parser.add_argument("--lora_alpha", type=float, default=32.0, help="Escala alpha LoRA (default 32).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4, help="LR para adaptadores LoRA (default 2e-4).")
    parser.add_argument("--muon_lr", type=float, default=0.005)
    parser.add_argument("--max_samples", type=int, default=40000)
    parser.add_argument("--target_steps", type=int, default=0, help="0 = recorrer --epochs completas.")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por .partN (0 = sin .partN).")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Desactiva gradient checkpointing.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de empezar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header(f"32 - SFT eficiente con LoRA (rank={args.lora_rank}, alpha={args.lora_alpha:g})")
    common.check_repo(args.dry_run)
    if args.lora_rank <= 0:
        common.fail("--lora_rank debe ser > 0 para esta receta LoRA.")
    if not math.isfinite(args.lora_alpha) or args.lora_alpha <= 0.0:
        common.fail("--lora_alpha debe ser finito y > 0.")
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.target_steps < 0:
        common.fail("--target_steps debe ser >= 0.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    data_path = os.path.join(work_dir, "data", "sft_chat.jsonl")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    base_ckpt = os.path.join(work_dir, "out", "millm_pretrain_fp16.pt")
    out_pt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    adapter_pt = os.path.join(work_dir, "out", "millm_lora_adapter.pt")
    resume_path = os.path.join(work_dir, "checkpoints", common.RESUME_SFT)

    common.require_paths(
        [data_path, tokenizer, base_ckpt],
        args.dry_run,
        hint="Necesitas data/sft_chat.jsonl, tokenizer.json y out/millm_pretrain_fp16.pt en --work_dir.",
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_SFT, args.dry_run)
    elif os.path.exists(resume_path):
        print(f"AVISO: existe {resume_path}; SFT reanuda automaticamente desde ahi. Pasa --fresh para reiniciar.")

    print(
        f"LoRA: rank={args.lora_rank} alpha={args.lora_alpha:g} | optimizer={args.optimizer} | "
        f"epochs={args.epochs} batch={args.batch_size}x{args.grad_accum} lr={args.lr:g} dtype={args.dtype}"
    )

    cmd = [
        "sft",
        "--work_dir", work_dir,
        "--optimizer", str(args.optimizer),
        "--lora_rank", str(args.lora_rank),
        "--lora_alpha", str(args.lora_alpha),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--max_samples", str(args.max_samples),
        "--target_steps", str(args.target_steps),
        "--log_every", str(args.log_every),
        "--save_every", str(args.save_every),
        "--dtype", str(args.dtype),
        "--chunk_mb", str(args.chunk_mb),
    ]
    if not args.no_grad_checkpoint:
        cmd.append("--grad_checkpoint")
    if args.compile:
        cmd.append("--compile")

    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        if os.path.isfile(adapter_pt):
            print(f"Adaptador LoRA: {adapter_pt} ({common.file_size_mb(adapter_pt):.2f} MB)")
        common.report_artifact(out_pt, "millm_sft_fp16.pt")
        print("")
        print("Siguiente paso recomendado: evaluar con 16_eval_comparativo.py o exportar a GGUF/Safetensors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
