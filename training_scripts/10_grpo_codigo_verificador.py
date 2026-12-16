#!/usr/bin/env python3
"""10 - Especialista de codigo 2 (parte 2): GRPO con verificador de tests en /content/millm_code_grpo.

Objetivo:
    Ajustar con GRPO (Group Relative Policy Optimization) el checkpoint SFT de
    problemas de codigo usando un verificador que ejecuta tests en un subproceso
    aislado. Cada paso genera group_size respuestas, las puntua con el verificador
    y actualiza con ventaja relativa al grupo y penalizacion KL. Antes y despues
    imprime pass@1 sobre las tareas de evaluacion (32 tareas de train + 8 de eval).

Base requerida:
    <work_dir>/out/millm_sft_fp16.pt y <work_dir>/tokenizer.json (receta 09).

Salida:
    <work_dir>/out/millm_grpo_fp16.pt (+ .partN de <= --chunk_mb MB) -> rama code2.

Costo aproximado T4:
    15-30 minutos (60 pasos x group_size 4 + evaluaciones pass@1).

Orden recomendado:
    Paso 10 de 20. Despues de 09. Antes de 16 (eval) y 18-20 (fusion).

Uso:
    python3 /content/training_scripts/10_grpo_codigo_verificador.py [--work_dir /content/millm_code_grpo] [--dry_run]
"""

import os

import _common as common


def main():
    common.utf8_stdout()
    parser = common.make_parser("10 - GRPO con verificador de codigo (/content/millm_code_grpo).")
    parser.add_argument("--work_dir", default="/content/millm_code_grpo", help="Work_dir del especialista 2.")
    parser.add_argument("--steps", type=int, default=60, help="Pasos de GRPO.")
    parser.add_argument("--group_size", type=int, default=4, help="Generaciones por prompt (tamano del grupo).")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate de GRPO.")
    parser.add_argument("--kl_beta", type=float, default=0.04, help="Peso de la penalizacion KL contra el modelo de referencia.")
    parser.add_argument("--verifier_timeout", type=float, default=10.0, help="Timeout en segundos del verificador de tests.")
    parser.add_argument("--chunk_mb", type=int, default=45, help="MB maximos por archivo .partN (0 = sin .partN).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("10 - GRPO con verificador de tests (rama code2)")
    common.check_repo(args.dry_run)
    if args.steps < 1:
        common.fail("--steps debe ser >= 1.")
    if args.group_size < 2:
        common.fail("--group_size debe ser >= 2 (hacen falta al menos 2 respuestas por grupo).")
    if args.verifier_timeout <= 0:
        common.fail("--verifier_timeout debe ser > 0.")
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    base_ckpt = os.path.join(work_dir, "out", "millm_sft_fp16.pt")
    tokenizer = os.path.join(work_dir, "tokenizer.json")
    out_pt = os.path.join(work_dir, "out", "millm_grpo_fp16.pt")

    common.require_paths(
        [base_ckpt, tokenizer],
        args.dry_run,
        hint="Corre 09_sft_codigo_problemas.py (deja out/millm_sft_fp16.pt y tokenizer.json en el work_dir).",
    )
    if os.path.exists(base_ckpt):
        print(f"Base SFT: {base_ckpt} ({common.file_size_mb(base_ckpt):.1f} MB)")
    print(f"GRPO: steps={args.steps} | group_size={args.group_size} | lr={args.lr:g} | kl_beta={args.kl_beta:g} | verifier_timeout={args.verifier_timeout:g}s")
    print("El verificador ejecuta el codigo generado en subprocesos aislados con timeout; no hay resume, cada corrida parte del SFT.")
    print(f"Export: out/millm_grpo_fp16.pt (fragmentos <= {args.chunk_mb} MB)")

    cmd = [
        "grpo",
        "--work_dir", work_dir,
        "--steps", str(args.steps),
        "--group_size", str(args.group_size),
        "--lr", str(args.lr),
        "--kl_beta", str(args.kl_beta),
        "--verifier_timeout", str(args.verifier_timeout),
        "--chunk_mb", str(args.chunk_mb),
    ]
    common.run_millm(cmd, args.dry_run)

    if not args.dry_run:
        common.report_artifact(out_pt, "millm_code_grpo_fp16.pt")
        print("")
        print("Siguiente paso recomendado: 16_eval_comparativo.py (perfil codigo) y luego 18-20 (fusion).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
