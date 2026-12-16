#!/usr/bin/env python3
"""09 - Especialista de codigo 2 (parte 1): SFT de resolucion de problemas en /content/millm_code_grpo.

Objetivo:
    Preparar el work_dir aislado /content/millm_code_grpo y entrenar la rama code2
    con el subconjunto de problemas de codigo curado por 04
    (<code_work_dir>/data/sft_codigo_problemas.jsonl, copiado como data/sft_chat.jsonl
    del especialista). El entrenamiento parte del modelo base pre-entrenado
    out/millm_pretrain_fp16.pt, no del SFT de chat.

Base requerida:
    <code_work_dir>/data/sft_codigo_problemas.jsonl (receta 04),
    <source_work_dir>/tokenizer.json y <source_work_dir>/out/millm_pretrain_fp16.pt.

Salida:
    <work_dir>/out/millm_sft_fp16.pt (checkpoint para GRPO, + .partN)
    <work_dir>/tokenizer.json, data/sft_chat.jsonl y out/millm_pretrain_fp16.pt (enlaces o copias)
    <work_dir>/checkpoints/sft_resume.pt

Costo aproximado T4:
    20-35 minutos (3 epocas x ~375 pasos con batch efectivo 32).

Orden recomendado:
    Paso 9 de 20. Despues de 04 y 05. Antes de 10_grpo_codigo_verificador.py.

Uso:
    python3 /content/training_scripts/09_sft_codigo_problemas.py [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("09 - Especialista codigo 2 (SFT problemas) -> /content/millm_code_grpo.")
    parser.add_argument("--work_dir", default="/content/millm_code_grpo", help="Work_dir del especialista 2.")
    parser.add_argument("--source_work_dir", default="/content/mi_llm", help="Work_dir base (tokenizer + pretrain).")
    parser.add_argument("--code_work_dir", default="/content/millm_code", help="Work_dir del especialista 1 (sale el dataset de 04).")
    parser.add_argument("--problem_jsonl", default="", help="Opcional: ruta propia del JSONL de problemas (default <code_work_dir>/data/sft_codigo_problemas.jsonl).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4, help="LR de AdamW.")
    parser.add_argument("--muon_lr", type=float, default=0.005, help="LR de Muon.")
    parser.add_argument("--max_samples", type=int, default=12000)
    parser.add_argument("--target_steps", type=int, default=0, help="0 = recorrer --epochs completas.")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    parser.add_argument("--fresh", action="store_true", help="Borra checkpoints/sft_resume.pt antes de entrenar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("09 - Especialista codigo 2: SFT de problemas (rama code2)")
    common.check_repo(args.dry_run)
    if args.epochs < 1:
        common.fail("--epochs debe ser >= 1.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    source_work_dir = os.path.abspath(args.source_work_dir)
    code_work_dir = os.path.abspath(args.code_work_dir)
    problem_jsonl = (
        os.path.abspath(args.problem_jsonl)
        if args.problem_jsonl
        else os.path.join(code_work_dir, "data", "sft_codigo_problemas.jsonl")
    )
    tokenizer = os.path.join(source_work_dir, "tokenizer.json")
    pretrain = os.path.join(source_work_dir, "out", "millm_pretrain_fp16.pt")

    common.require_paths(
        [problem_jsonl, tokenizer, pretrain],
        args.dry_run,
        hint="Corre 04_curar_sft_codigo.py (genera el JSONL de problemas) y 05_pretrain_base_53m.py.",
    )

    if os.path.exists(problem_jsonl):
        print(f"Dataset de problemas: {problem_jsonl} ({common.file_size_mb(problem_jsonl):.1f} MB, {common.count_lines(problem_jsonl):,} pares)")

    # Staging: tokenizer + out/millm_pretrain_fp16.pt desde la base y el JSONL de problemas como data/sft_chat.jsonl.
    common.prepare_specialist_work_dir(
        work_dir,
        source_work_dir,
        dry_run=args.dry_run,
        data_files={"data/sft_chat.jsonl": problem_jsonl},
        link_data=True,
        link_pretrain=True,
    )

    if args.fresh:
        common.reset_checkpoint(work_dir, common.RESUME_SFT, args.dry_run)
    elif os.path.exists(os.path.join(work_dir, "checkpoints", common.RESUME_SFT)):
        print("AVISO: existe checkpoints/sft_resume.pt en el work_dir; SFT reanuda desde ahi. Usa --fresh para reiniciar.")

    out_pt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    print(f"Epocas: {args.epochs} | batch {args.batch_size} x grad_accum {args.grad_accum} | max_samples {args.max_samples} | lr {args.lr:g} (muon {args.muon_lr:g})")
    print(f"Export: out/millm_sft_fp16.pt (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "sft",
        "--work_dir", work_dir,
        "--optimizer", "muon",
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--muon_lr", str(args.muon_lr),
        "--max_samples", str(args.max_samples),
        "--target_steps", str(args.target_steps),
        "--log_every", str(args.log_every),
        "--save_every", str(args.save_every),
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_code_sft_fp16.pt (checkpoint intermedio para GRPO)")
        print("")
        print("Siguiente paso recomendado: 10_grpo_codigo_verificador.py (GRPO con verificador de tests).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
