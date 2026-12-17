#!/usr/bin/env python3
"""39 - Empaquetado completo de release para Hugging Face y Ollama (safetensors + GGUF + paridad).

Objetivo:
    Exportar un checkpoint MiLLM (.pt o .safetensors) listo para distribuir en
    Hugging Face Hub y ejecutar en Ollama/llama.cpp:
      1) `millm_studio export-safetensors --dtype f16` -> <name>.safetensors
      2) `millm_studio export-gguf --quant q8_0 --modelfile .../Modelfile` -> <name>-q8_0.gguf
      3) Opcional `--also_f16`: `millm_studio export-gguf --quant f16` -> <name>-f16.gguf
      4) Verificacion de paridad numerica y arquitectura con `tools/verify_gguf_parity.py`
         (salvo `--skip_parity`).
    Imprime los comandos exactos de `ollama create`, cuantizacion opcional
    `llama-quantize ... Q4_K_M` y un checklist de Model Card honesta.

Base requerida:
    Checkpoint --ckpt (.pt o .safetensors) y --tokenizer (tokenizer.json).

Salida:
    <out_dir>/<slug>.safetensors
    <out_dir>/<slug>-q8_0.gguf (+ .partN si --chunk_mb > 0)
    <out_dir>/Modelfile
    <out_dir>/tokenizer.json (enlace o copia)
    <out_dir>/<slug>-f16.gguf (si --also_f16)

Costo aproximado:
    Receta LOCAL (CPU + NumPy, sin torch): ~10-45 segundos en 53.5M-150M.

Orden recomendado:
    Paso 39 de 40. Despues de pasar 38_eval_golden_y_val_bpb.py (Release Gate).

Uso:
    python3 training_scripts/39_exportar_release_hf_ollama.py --ckpt /content/mi_llm/out/millm_dpo_fp16.pt [--dry_run]
    python3 training_scripts/39_exportar_release_hf_ollama.py --work_dir ./mi_modelo --name millm-es --also_f16 --dry_run
"""

import os
import re
import sys

import _common as common


def _slugify_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name.strip()).strip("-")
    return cleaned.lower() or "millm-es"


def _infer_tokenizer(ckpt_path: str, work_dir: str) -> str:
    ckpt_dir = os.path.dirname(ckpt_path)
    candidates = [
        os.path.join(ckpt_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(ckpt_dir), "tokenizer.json"),
        os.path.join(work_dir, "tokenizer.json"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return candidates[-1]


def main() -> int:
    common.utf8_stdout()
    parser = common.make_parser("39 - Empaquetado completo de release HF + Ollama.")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Work_dir base de referencia.")
    parser.add_argument("--ckpt", default="", help="Checkpoint .pt/.safetensors a exportar (default <work_dir>/out/millm_dpo_fp16.pt).")
    parser.add_argument("--tokenizer", default="", help="Ruta a tokenizer.json (default inferido desde ckpt o <work_dir>/tokenizer.json).")
    parser.add_argument("--out_dir", default="", help="Carpeta destino del release (default <work_dir>/release).")
    parser.add_argument("--name", default="millm-es", help="Nombre del modelo para metadata GGUF y archivos (default millm-es).")
    parser.add_argument("--dtype", choices=["f16", "f32", "bf16", "keep"], default="f16", help="Precision para export-safetensors (default f16).")
    parser.add_argument("--chunk_mb", type=int, default=0, help="MB maximos por .partN en GGUF (default 0 = archivo unico).")
    parser.add_argument("--also_f16", action="store_true", help="Exporta ademas un GGUF f16 (util para re-cuantizar con llama-quantize).")
    parser.add_argument("--skip_parity", action="store_true", help="Omite tools/verify_gguf_parity.py al finalizar.")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("39 - Empaquetado Release Hugging Face + Ollama")
    common.check_repo(args.dry_run)
    if args.chunk_mb < 0:
        common.fail("--chunk_mb debe ser >= 0.")

    work_dir = os.path.abspath(args.work_dir)
    ckpt_path = os.path.abspath(args.ckpt) if args.ckpt else os.path.join(work_dir, "out", "millm_dpo_fp16.pt")
    tokenizer_path = os.path.abspath(args.tokenizer) if args.tokenizer else _infer_tokenizer(ckpt_path, work_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(work_dir, "release")

    slug = _slugify_name(args.name)
    sf_out = os.path.join(out_dir, f"{slug}.safetensors")
    q8_gguf = os.path.join(out_dir, f"{slug}-q8_0.gguf")
    f16_gguf = os.path.join(out_dir, f"{slug}-f16.gguf")
    modelfile_out = os.path.join(out_dir, "Modelfile")
    parity_script = os.path.join(common.REPO_ROOT, "tools", "verify_gguf_parity.py")

    required = [ckpt_path, tokenizer_path]
    if not args.skip_parity:
        required.append(parity_script)
    common.require_paths(
        required,
        args.dry_run,
        hint="Pasa --ckpt y --tokenizer validos (o corre antes 34/36/37).",
    )

    print(f"Checkpoint fuente : {ckpt_path}")
    print(f"Tokenizador       : {tokenizer_path}")
    print(f"Carpeta release   : {out_dir}")
    print(f"Nombre / slug     : {args.name} ({slug})")

    common.ensure_dir(out_dir, args.dry_run)
    common.link_or_copy(tokenizer_path, os.path.join(out_dir, "tokenizer.json"), args.dry_run)

    # 1) Safetensors (HF Hub / carga segura sin pickle)
    common.run_millm(
        [
            "export-safetensors",
            "--ckpt", ckpt_path,
            "--out", sf_out,
            "--dtype", str(args.dtype),
        ],
        args.dry_run,
    )

    # 2) GGUF Q8_0 + Modelfile Ollama
    common.run_millm(
        [
            "export-gguf",
            "--ckpt", ckpt_path,
            "--tokenizer", tokenizer_path,
            "--out", q8_gguf,
            "--quant", "q8_0",
            "--name", str(args.name),
            "--modelfile", modelfile_out,
            "--chunk_mb", str(args.chunk_mb),
        ],
        args.dry_run,
    )

    # 3) GGUF F16 opcional (para distribucion full-precision o llama-quantize)
    if args.also_f16:
        common.run_millm(
            [
                "export-gguf",
                "--ckpt", ckpt_path,
                "--tokenizer", tokenizer_path,
                "--out", f16_gguf,
                "--quant", "f16",
                "--name", str(args.name),
                "--chunk_mb", str(args.chunk_mb),
            ],
            args.dry_run,
        )

    # 4) Verificacion de paridad GGUF vs checkpoint
    if not args.skip_parity:
        common.run_cmd(
            [
                sys.executable,
                "-B",
                parity_script,
                "--ckpt", ckpt_path,
                "--tokenizer", tokenizer_path,
                "--gguf", q8_gguf,
                "--quant", "q8_0",
            ],
            dry_run=args.dry_run,
        )

    if not args.dry_run:
        common.report_artifact(sf_out, os.path.basename(sf_out))
        common.report_artifact(q8_gguf, os.path.basename(q8_gguf))
        if args.also_f16:
            common.report_artifact(f16_gguf, os.path.basename(f16_gguf))

    common.print_header("Guia de publicacion Ollama + llama.cpp + Model Card")
    print("1) Crear y probar modelo en Ollama:")
    print(f"   cd {out_dir}")
    print(f"   ollama create {slug} -f Modelfile")
    print(f"   ollama run {slug}")
    print("")
    print("2) Cuantizacion opcional Q4_K_M con llama.cpp (desde GGUF f16):")
    if not args.also_f16:
        print(f"   (Si no exportaste f16 todavia, re-corre con --also_f16)")
    print(f"   llama-quantize {os.path.basename(f16_gguf)} {slug}-q4_k_m.gguf Q4_K_M")
    print("")
    print("3) Checklist de Model Card honesta (README.md en Hugging Face):")
    print("   - [ ] Arquitectura exacta y parametros unicos reales (sin inflar ni confundir con Qwen/Llama).")
    print("   - [ ] Idioma principal (espanol + codigo Python) y tamano de vocabulario BPE propio (16.384).")
    print("   - [ ] Fuentes y licencias reales segun DATASETS_LICENSES.md (pretrain, SFT, GRPO, DPO).")
    print("   - [ ] Metricas reproducibles medidas con 38_eval_golden_y_val_bpb.py (val_bpb, val_ppl, golden/20).")
    print("   - [ ] Verificacion de paridad GGUF pasada (tools/verify_gguf_parity.py).")
    print("   - [ ] Limitaciones explicitas: modelo compacto local, sin internet ni datos en tiempo real.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
