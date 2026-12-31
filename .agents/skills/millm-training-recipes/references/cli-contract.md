# Contrato CLI real de `millm_studio`

Generado automaticamente desde `--help`; no editar a mano. Para regenerar:

```powershell
python -B .agents\skills\millm-training-recipes\scripts\dump_cli_contract.py --repo .
```

`--check` compara sin escribir y falla si la CLI real y este archivo difieren.

Uso general: `python -m millm_studio <subcomando> [opciones]`.
Cada modulo tiene su propio parser (`parse_known_args`): los flags de abajo son
los unicos validos para ese subcomando. Defaults y semantica: ver el codigo del
modulo correspondiente en `millm_studio/` y `references/fusion-y-eval.md`.

## Resumen de flags por subcomando

| Subcomando | Flags reales detectados en `--help` |
|---|---|
| `info` | (sin flags) |
| `check` | (sin flags) |
| `colab-status` | `--session` |
| `colab-stop` | `--session` |
| `data` | `--work_dir` `--wiki_mb` `--vocab_size` `--custom_jsonl` `--profile` `--shard_mb` `--val_mb` `--es_mb` `--code_mb` `--sft_per_source` `--oasst_max` `--casual_max` `--code_sft_max` `--no_dedup` |
| `data-factory` | `--work_dir` `--out_dir` `--input` `--seed` `--minhash_bands` `--minhash_rows` `--ngram` `--max_anchor_share` `--max_loop_ratio` `--max_word_share` `--with_synthetic` `--with_followups` |
| `feedback-datasets` | `--work_dir` `--out_dir` `--arena` `--sft` `--dpo` `--messages` `--corrections` `--seed` `--minhash_bands` `--minhash_rows` |
| `tokenizer` | `--inputs` `--output` `--vocab_size` `--min_frequency` |
| `pretrain` | `--work_dir` `--optimizer` `--use_qk_norm` `--z_loss` `--vocab_size` `--hidden_size` `--num_layers` `--num_heads` `--num_kv_heads` `--intermediate_size` `--rope_theta` `--grad_checkpoint` `--target_steps` `--total_steps` `--batch_size` `--grad_accum` `--seq_len` `--lr` `--muon_lr` `--min_lr` `--warmup_steps` `--save_every` `--log_every` `--eval_every` `--eval_blocks` `--metrics_out` `--init_from` `--dtype` `--compile` `--rope_scaling_factor` `--rope_scaling_type` `--original_max_position_embeddings` `--num_experts` `--num_experts_per_tok` `--moe_aux_loss_weight` `--chunk_mb` |
| `sft` | `--work_dir` `--optimizer` `--epochs` `--batch_size` `--grad_accum` `--lr` `--muon_lr` `--max_samples` `--target_steps` `--log_every` `--seed` `--metrics_out` `--reset_resume` `--save_every` `--lora_rank` `--lora_alpha` `--dtype` `--compile` `--grad_checkpoint` `--chunk_mb` |
| `dpo` | `--work_dir` `--base_ckpt` `--data` `--steps` `--lr` `--beta` `--batch_size` `--grad_accum` `--seed` `--save_every` `--reset_resume` `--metrics_out` `--chunk_mb` `--dtype` `--out_name` |
| `grpo` | `--work_dir` `--steps` `--group_size` `--lr` `--kl_beta` `--seed` `--save_every` `--reset_resume` `--metrics_out` `--verifier_timeout` `--chunk_mb` |
| `reason` | `--work_dir` `--base_ckpt` `--out_name` `--data` `--steps` `--batch_size` `--grad_accum` `--lr` `--think_weight` `--seed` `--save_every` `--log_every` `--metrics_out` `--repeat_tasks` `--repeat_handcrafted` `--reset_resume` `--dtype` `--grad_checkpoint` `--compile` `--chunk_mb` |
| `merge` | `--method` `--ckpts` `--out` `--base` `--weights` `--scales` `--t` `--density` `--drop_rate` `--seed` `--chunk_mb` |
| `expand` | `--base_model` `--strategy` `--add_params_m` `--add_layers` `--num_experts` `--moe_top_k` `--domain` `--goal` `--extra_jsonl` `--steps` `--dtype` `--out_dir` `--seed` |
| `steer` | `--ckpt` `--hf_model` `--tokenizer` `--preset` `--pos_file` `--neg_file` `--alpha` `--rank` `--layer_start` `--layer_end` `--save_directions` `--dtype` `--out` |
| `export-gguf` | `--ckpt` `--tokenizer` `--out` `--quant` `--name` `--modelfile` `--chunk_mb` |
| `export-safetensors` | `--ckpt` `--out` `--dtype` |
| `eval` | `--mode` `--session` `--remote_dir` `--model_dir` `--ckpts` `--out_md` `--out_json` `--golden` `--rubric_file` `--val_bin` `--val_meta` `--val_text` `--val_seq_len` `--val_max_blocks` `--verifier_timeout` `--temperature` `--top_p` `--max_new_tokens` `--repetition_penalty` `--int8` `--prompts` `--out-md` `--out-json` |
| `watch` | `--log` `--follow` `--interval` `--title` |
| `chat` | `--mode` `--session` `--remote_dir` `--model_dir` `--ckpt` `--int8` `--kv-int8` `--temperature` `--top_p` `--max_new_tokens` `--no-think` `--force-think` `--debug` |
| `ui` | `--host` `--port` `--model_dir` `--ckpt` `--int8` `--no-browser` |

Notas de flags:

- `--out_md` tambien acepta el alias `--out-md` (solo en `eval`).
- `--chunk_mb` existe en `pretrain`, `sft`, `dpo`, `reason`, `grpo` y `merge`.
- `--verifier_timeout` existe solo en `grpo`.
- `--perfil` NO es flag de la CLI: es de la receta `16_eval_comparativo.py`, que lo
  traduce a `--prompts`.
- `python -m millm_studio.colab_runner` es un modulo de funciones sin parser.

## `python -m millm_studio --help`

```text
usage: millm_studio [-h]
                    {info,check,colab-status,colab-stop,data,tokenizer,pretrain,sft,dpo,grpo,reason,merge,export-gguf,export-safetensors,eval,watch,chat,ui,data-factory,feedback-datasets,expand,steer}
                    ...

MiLLM-Studio CLI

positional arguments:
  {info,check,colab-status,colab-stop,data,tokenizer,pretrain,sft,dpo,grpo,reason,merge,export-gguf,export-safetensors,eval,watch,chat,ui,data-factory,feedback-datasets,expand,steer}
    info                Muestra las mejoras y arquitectura de MiLLM-Studio
    check               Verifica entorno local, paquetes y modelos guardados
    colab-status        Estado de la sesión de Colab
    colab-stop          Apaga la sesión de Colab
    data                Ejecuta módulo data (usa --help tras el subcomando)
    tokenizer           Ejecuta módulo tokenizer (usa --help tras el
                        subcomando)
    pretrain            Ejecuta módulo pretrain (usa --help tras el
                        subcomando)
    sft                 Ejecuta módulo sft (usa --help tras el subcomando)
    dpo                 Ejecuta módulo dpo (usa --help tras el subcomando)
    grpo                Ejecuta módulo grpo (usa --help tras el subcomando)
    reason              Ejecuta módulo reason (usa --help tras el subcomando)
    merge               Ejecuta módulo merge (usa --help tras el subcomando)
    export-gguf         Ejecuta módulo export-gguf (usa --help tras el
                        subcomando)
    export-safetensors  Ejecuta módulo export-safetensors (usa --help tras el
                        subcomando)
    eval                Ejecuta módulo eval (usa --help tras el subcomando)
    watch               Ejecuta módulo watch (usa --help tras el subcomando)
    chat                Ejecuta módulo chat (usa --help tras el subcomando)
    ui                  Ejecuta módulo ui (usa --help tras el subcomando)
    data-factory        Ejecuta módulo data-factory (usa --help tras el
                        subcomando)
    feedback-datasets   Ejecuta módulo feedback-datasets (usa --help tras el
                        subcomando)
    expand              Ejecuta módulo expand (usa --help tras el subcomando)
    steer               Ejecuta módulo steer (usa --help tras el subcomando)

options:
  -h, --help            show this help message and exit
```

## `millm_studio info --help`

```text
usage: millm_studio info [-h]

options:
  -h, --help  show this help message and exit
```

## `millm_studio check --help`

```text
usage: millm_studio check [-h]

options:
  -h, --help  show this help message and exit
```

## `millm_studio colab-status --help`

```text
usage: millm_studio colab-status [-h] [--session SESSION]

options:
  -h, --help         show this help message and exit
  --session SESSION
```

## `millm_studio colab-stop --help`

```text
usage: millm_studio colab-stop [-h] [--session SESSION]

options:
  -h, --help         show this help message and exit
  --session SESSION
```

## `millm_studio data --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--wiki_mb WIKI_MB]
                   [--vocab_size VOCAB_SIZE] [--custom_jsonl CUSTOM_JSONL]
                   [--profile {v1,v2,v3}] [--shard_mb SHARD_MB]
                   [--val_mb VAL_MB] [--es_mb ES_MB] [--code_mb CODE_MB]
                   [--sft_per_source SFT_PER_SOURCE] [--oasst_max OASST_MAX]
                   [--casual_max CASUAL_MAX] [--code_sft_max CODE_SFT_MAX]
                   [--no_dedup]

Construye datasets y tokenizador BPE para MiLLM-Studio.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --wiki_mb WIKI_MB
  --vocab_size VOCAB_SIZE
  --custom_jsonl CUSTOM_JSONL
  --profile {v1,v2,v3}  Perfil de fuentes (v1 clásico, v2 ampliado o v3
                        auditado anti-corrupción/anti-toxicidad con
                        data_audit_report.json).
  --shard_mb SHARD_MB   Divide pretrain_tokens.bin en shards uint16 de hasta N
                        MB en data/shards/ (0 = desactivar).
  --val_mb VAL_MB       MB reservados como split held-out (val_tokens.bin +
                        val_heldout.txt; 0 = desactivar).
  --es_mb ES_MB         MB máximos de texto español para entrenar el
                        tokenizador BPE (default 60).
  --code_mb CODE_MB     MB máximos de código para entrenar el tokenizador BPE
                        (default 60).
  --sft_per_source SFT_PER_SOURCE
                        Tope de pares SFT por fuente de chat
                        (UltraChat/SmolTalk; default 30000).
  --oasst_max OASST_MAX
                        Tope de pares SFT por OASST1/2 (default 12000).
  --casual_max CASUAL_MAX
                        Tope de pares de SpanishCasualChat (default 6000).
  --code_sft_max CODE_SFT_MAX
                        Tope total de ejemplos SFT de código, repartido
                        proporcionalmente (default 60000).
  --no_dedup            Desactiva la deduplicación por SHA-1 de documentos
                        externos y pares SFT.
```

## `millm_studio data-factory --help`

```text
usage: millm_studio data-factory [-h] [--work_dir WORK_DIR]
                                 [--out_dir OUT_DIR] [--input TIPO:RUTA]
                                 [--seed SEED] [--minhash_bands MINHASH_BANDS]
                                 [--minhash_rows MINHASH_ROWS] [--ngram NGRAM]
                                 [--max_anchor_share MAX_ANCHOR_SHARE]
                                 [--max_loop_ratio MAX_LOOP_RATIO]
                                 [--max_word_share MAX_WORD_SHARE]
                                 [--with_synthetic] [--with_followups]

Fase 7 - Data Factory: dedup MinHash/LSH, naturalidad ES, sinteticos
verificados y seguimiento.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR   Work_dir base (default /content/mi_llm).
  --out_dir OUT_DIR     Carpeta de salida (default <work_dir>/data/factory).
  --input TIPO:RUTA     JSONL de entrada repetible, ej.
                        sft:data/curriculum_estrecho_sft.jsonl.
  --seed SEED           Semilla determinista (default 42).
  --minhash_bands MINHASH_BANDS
                        Bandas LSH (default 16).
  --minhash_rows MINHASH_ROWS
                        Filas por banda LSH (default 8).
  --ngram NGRAM         Tamano de shingle en palabras (default 5).
  --max_anchor_share MAX_ANCHOR_SHARE
                        Fraccion maxima de respuestas con una misma frase
                        ancla (default 0.02).
  --max_loop_ratio MAX_LOOP_RATIO
                        Fraccion maxima de 4-gramas repetidos (default 0.45).
  --max_word_share MAX_WORD_SHARE
                        Fraccion maxima de una misma palabra en respuestas
                        largas (default 0.35).
  --with_synthetic      Agrega pares sinteticos ES y Python verificados.
  --with_followups      Genera preguntas de seguimiento multi-turno derivadas
                        de los pares aceptados.
```

## `millm_studio feedback-datasets --help`

```text
usage: millm_studio feedback-datasets [-h] [--work_dir WORK_DIR]
                                      [--out_dir OUT_DIR] [--arena ARENA]
                                      [--sft SFT] [--dpo DPO]
                                      [--messages MESSAGES]
                                      [--corrections CORRECTIONS]
                                      [--seed SEED]
                                      [--minhash_bands MINHASH_BANDS]
                                      [--minhash_rows MINHASH_ROWS]

Fase 6b - Datasets propios curados ES + codigo desde Arena, SFT curado, DPO,
mensajes y correcciones.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR   Work_dir base (default /content/mi_llm).
  --out_dir OUT_DIR     Carpeta de salida (default <work_dir>/data/propios).
  --arena ARENA         JSONL de preferencias_arena_dpo.jsonl.
  --sft SFT             JSONL de sft_curado_es.jsonl.
  --dpo DPO             JSONL DPO de la receta 33.
  --messages MESSAGES   JSONL de mensajes (recetas 22/26).
  --corrections CORRECTIONS
                        JSONL de correcciones humanas (contrato futuro).
  --seed SEED           Semilla determinista (default 42).
  --minhash_bands MINHASH_BANDS
                        Bandas LSH (default 16).
  --minhash_rows MINHASH_ROWS
                        Filas por banda LSH (default 8).
```

## `millm_studio tokenizer --help`

```text
usage: __main__.py [-h] --inputs INPUTS [INPUTS ...] --output OUTPUT
                   [--vocab_size VOCAB_SIZE] [--min_frequency MIN_FREQUENCY]

Entrena tokenizador Byte-Level BPE propio.

options:
  -h, --help            show this help message and exit
  --inputs INPUTS [INPUTS ...]
                        Archivos UTF-8 de entrenamiento
  --output OUTPUT       Ruta de salida tokenizer.json
  --vocab_size VOCAB_SIZE
  --min_frequency MIN_FREQUENCY
```

## `millm_studio pretrain --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--optimizer {muon,adamw}]
                   [--use_qk_norm {0,1}] [--z_loss Z_LOSS]
                   [--vocab_size VOCAB_SIZE] [--hidden_size HIDDEN_SIZE]
                   [--num_layers NUM_LAYERS] [--num_heads NUM_HEADS]
                   [--num_kv_heads NUM_KV_HEADS]
                   [--intermediate_size INTERMEDIATE_SIZE]
                   [--rope_theta ROPE_THETA] [--grad_checkpoint]
                   [--target_steps TARGET_STEPS] [--total_steps TOTAL_STEPS]
                   [--batch_size BATCH_SIZE] [--grad_accum GRAD_ACCUM]
                   [--seq_len SEQ_LEN] [--lr LR] [--muon_lr MUON_LR]
                   [--min_lr MIN_LR] [--warmup_steps WARMUP_STEPS]
                   [--save_every SAVE_EVERY] [--log_every LOG_EVERY]
                   [--eval_every EVAL_EVERY] [--eval_blocks EVAL_BLOCKS]
                   [--metrics_out METRICS_OUT] [--init_from INIT_FROM]
                   [--dtype {auto,fp16,bf16}] [--compile]
                   [--rope_scaling_factor ROPE_SCALING_FACTOR]
                   [--rope_scaling_type {linear,yarn}]
                   [--original_max_position_embeddings ORIGINAL_MAX_POSITION_EMBEDDINGS]
                   [--num_experts NUM_EXPERTS]
                   [--num_experts_per_tok NUM_EXPERTS_PER_TOK]
                   [--moe_aux_loss_weight MOE_AUX_LOSS_WEIGHT]
                   [--chunk_mb CHUNK_MB]

Pre-entrenamiento MiLLM desde cero.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --optimizer {muon,adamw}
  --use_qk_norm {0,1}
  --z_loss Z_LOSS
  --vocab_size VOCAB_SIZE
  --hidden_size HIDDEN_SIZE
  --num_layers NUM_LAYERS
  --num_heads NUM_HEADS
                        Cabezas de atención Query (default 10 para 53.5M; 12
                        para 120M).
  --num_kv_heads NUM_KV_HEADS
                        Cabezas Key/Value para GQA (default 2; 4 para 120M).
  --intermediate_size INTERMEDIATE_SIZE
                        Dimensión oculta SwiGLU MLP (default 1728 para 53.5M;
                        2304 para 120M).
  --rope_theta ROPE_THETA
                        Base de frecuencias RoPE (10000.0 para 512; 100000.0
                        para 1024-2048).
  --grad_checkpoint     Activa gradient checkpointing por bloque para ahorrar
                        VRAM en 120M o contextos largos.
  --target_steps TARGET_STEPS
  --total_steps TOTAL_STEPS
  --batch_size BATCH_SIZE
  --grad_accum GRAD_ACCUM
  --seq_len SEQ_LEN
  --lr LR
  --muon_lr MUON_LR
  --min_lr MIN_LR
  --warmup_steps WARMUP_STEPS
  --save_every SAVE_EVERY
  --log_every LOG_EVERY
  --eval_every EVAL_EVERY
                        Cada cuántos pasos evaluar val_loss/val_ppl/val_bpb
                        sobre data/val_tokens.bin (0 = desactivar).
  --eval_blocks EVAL_BLOCKS
                        Cantidad máxima de bloques held-out por evaluación
                        (default 32).
  --metrics_out METRICS_OUT
                        Archivo JSONL para métricas de
                        entrenamiento/validación (default:
                        <work_dir>/out/metrics.jsonl).
  --init_from INIT_FROM
                        Checkpoint .pt opcional para inicializar pesos (sin
                        reanudar optimizer/step).
  --dtype {auto,fp16,bf16}
                        Precisión AMP en CUDA (auto elige bf16 si hay soporte
                        y desactiva GradScaler).
  --compile             Compila el modelo con torch.compile si está
                        disponible.
  --rope_scaling_factor ROPE_SCALING_FACTOR
                        Factor de escalado de RoPE para contexto largo (>=
                        1.0).
  --rope_scaling_type {linear,yarn}
                        Tipo de escalado RoPE para contexto largo ('linear' o
                        'yarn').
  --original_max_position_embeddings ORIGINAL_MAX_POSITION_EMBEDDINGS
                        Contexto original para el cálculo YaRN (default:
                        seq_len / rope_scaling_factor).
  --num_experts NUM_EXPERTS
                        Cantidad de expertos en SparseMoE por bloque (0 = MLP
                        SwiGLU denso).
  --num_experts_per_tok NUM_EXPERTS_PER_TOK
                        Top-k expertos activos por token cuando --num_experts
                        > 0 (default 2).
  --moe_aux_loss_weight MOE_AUX_LOSS_WEIGHT
                        Peso de la perdida auxiliar Switch de balance de carga
                        MoE (default 0.01).
  --chunk_mb CHUNK_MB   Tamaño máximo en MB de cada .partN al exportar (0 =
                        solo .pt, sin partes).
```

## `millm_studio sft --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--optimizer {muon,adamw}]
                   [--epochs EPOCHS] [--batch_size BATCH_SIZE]
                   [--grad_accum GRAD_ACCUM] [--lr LR] [--muon_lr MUON_LR]
                   [--max_samples MAX_SAMPLES] [--target_steps TARGET_STEPS]
                   [--log_every LOG_EVERY] [--seed SEED]
                   [--metrics_out METRICS_OUT] [--reset_resume]
                   [--save_every SAVE_EVERY] [--lora_rank LORA_RANK]
                   [--lora_alpha LORA_ALPHA] [--dtype {auto,fp16,bf16}]
                   [--compile] [--grad_checkpoint] [--chunk_mb CHUNK_MB]

Ajuste fino supervisado (SFT) para MiLLM.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --optimizer {muon,adamw}
  --epochs EPOCHS
  --batch_size BATCH_SIZE
  --grad_accum GRAD_ACCUM
  --lr LR
  --muon_lr MUON_LR
  --max_samples MAX_SAMPLES
  --target_steps TARGET_STEPS
  --log_every LOG_EVERY
  --seed SEED           Semilla de entrenamiento (default 42).
  --metrics_out METRICS_OUT
                        JSONL de métricas (default:
                        <work_dir>/out/sft_metrics.jsonl).
  --reset_resume        Ignora y borra checkpoints/sft_resume.pt antes de
                        entrenar.
  --save_every SAVE_EVERY
                        Guardar checkpoint reanudable cada N pasos (0 = solo
                        al final).
  --lora_rank LORA_RANK
                        Rango LoRA (0 = desactivado; >0 entrena solo
                        adaptadores y fusiona al exportar).
  --lora_alpha LORA_ALPHA
                        Escala alpha de LoRA.
  --dtype {auto,fp16,bf16}
                        Precisión AMP en CUDA (auto elige bf16 si hay soporte
                        y desactiva GradScaler).
  --compile             Compila el modelo con torch.compile si está
                        disponible.
  --grad_checkpoint     Activa gradient checkpointing en SFT para ahorrar
                        VRAM.
  --chunk_mb CHUNK_MB   Tamaño máximo en MB de cada .partN al exportar (0 =
                        solo .pt, sin partes).
```

## `millm_studio dpo --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--base_ckpt BASE_CKPT]
                   [--data DATA] [--steps STEPS] [--lr LR] [--beta BETA]
                   [--batch_size BATCH_SIZE] [--grad_accum GRAD_ACCUM]
                   [--seed SEED] [--save_every SAVE_EVERY] [--reset_resume]
                   [--metrics_out METRICS_OUT] [--chunk_mb CHUNK_MB]
                   [--dtype {auto,fp16,bf16}] [--out_name OUT_NAME]

Alineación DPO (Direct Preference Optimization) para MiLLM.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --base_ckpt BASE_CKPT
                        Checkpoint base .pt (default:
                        <work_dir>/out/millm_sft_fp16.pt).
  --data DATA           JSONL opcional con pares {prompt, chosen, rejected}.
  --steps STEPS
  --lr LR
  --beta BETA
  --batch_size BATCH_SIZE
  --grad_accum GRAD_ACCUM
  --seed SEED           Semilla de entrenamiento (default 42).
  --save_every SAVE_EVERY
                        Guardar checkpoint reanudable cada N pasos (0 = solo
                        al final).
  --reset_resume        Ignora y borra checkpoints/dpo_resume.pt antes de
                        entrenar.
  --metrics_out METRICS_OUT
                        JSONL de métricas (default:
                        <work_dir>/out/dpo_metrics.jsonl).
  --chunk_mb CHUNK_MB   Tamaño máximo en MB de cada .partN al exportar (0 =
                        solo .pt, sin partes).
  --dtype {auto,fp16,bf16}
                        Precisión AMP en CUDA (auto elige bf16 si hay soporte
                        y desactiva GradScaler).
  --out_name OUT_NAME   Nombre de salida dentro de out/.
```

## `millm_studio grpo --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--steps STEPS]
                   [--group_size GROUP_SIZE] [--lr LR] [--kl_beta KL_BETA]
                   [--seed SEED] [--save_every SAVE_EVERY] [--reset_resume]
                   [--metrics_out METRICS_OUT]
                   [--verifier_timeout VERIFIER_TIMEOUT] [--chunk_mb CHUNK_MB]

Auto-práctica GRPO con verificador Python real.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --steps STEPS
  --group_size GROUP_SIZE
  --lr LR
  --kl_beta KL_BETA
  --seed SEED           Semilla de entrenamiento (default 42).
  --save_every SAVE_EVERY
                        Guardar checkpoint reanudable cada N pasos (0 = solo
                        al final).
  --reset_resume        Ignora y borra checkpoints/grpo_resume.pt antes de
                        entrenar.
  --metrics_out METRICS_OUT
                        JSONL de métricas (default:
                        <work_dir>/out/grpo_metrics.jsonl).
  --verifier_timeout VERIFIER_TIMEOUT
                        Timeout en segundos por ejecución del verificador de
                        tests (default 10.0).
  --chunk_mb CHUNK_MB   Tamaño máximo en MB de cada .partN al exportar (0 = no
                        generar partes).
```

## `millm_studio reason --help`

```text
usage: __main__.py [-h] [--work_dir WORK_DIR] [--base_ckpt BASE_CKPT]
                   [--out_name OUT_NAME] [--data DATA] [--steps STEPS]
                   [--batch_size BATCH_SIZE] [--grad_accum GRAD_ACCUM]
                   [--lr LR] [--think_weight THINK_WEIGHT] [--seed SEED]
                   [--save_every SAVE_EVERY] [--log_every LOG_EVERY]
                   [--metrics_out METRICS_OUT] [--repeat_tasks REPEAT_TASKS]
                   [--repeat_handcrafted REPEAT_HANDCRAFTED] [--reset_resume]
                   [--dtype {auto,fp16,bf16}] [--grad_checkpoint] [--compile]
                   [--chunk_mb CHUNK_MB]

Entrenamiento estilo R1 ( thinking...</think>) para MiLLM-ES.

options:
  -h, --help            show this help message and exit
  --work_dir WORK_DIR
  --base_ckpt BASE_CKPT
  --out_name OUT_NAME
  --data DATA           JSONL opcional con trazas thinking (single-turn o
                        messages multi-turno). Si se omite, genera
                        sft_reasoning.jsonl por defecto.
  --steps STEPS
  --batch_size BATCH_SIZE
  --grad_accum GRAD_ACCUM
  --lr LR
  --think_weight THINK_WEIGHT
  --seed SEED           Semilla de entrenamiento (default 42).
  --save_every SAVE_EVERY
                        Guardar checkpoint reanudable cada N pasos (0 = solo
                        al final).
  --log_every LOG_EVERY
                        Loggear pérdida cada N pasos.
  --metrics_out METRICS_OUT
                        JSONL de métricas (default:
                        <work_dir>/out/reason_metrics.jsonl).
  --repeat_tasks REPEAT_TASKS
                        Repeticiones por tarea del set integrado cuando no se
                        pasa --data (default 3).
  --repeat_handcrafted REPEAT_HANDCRAFTED
                        Repeticiones de los ejemplos curados en español cuando
                        no se pasa --data (default 2).
  --reset_resume        Ignora y borra checkpoints/reason_resume.pt antes de
                        entrenar.
  --dtype {auto,fp16,bf16}
                        Precisión AMP en CUDA.
  --grad_checkpoint     Activa gradient checkpointing para ahorrar VRAM en
                        120M-150M.
  --compile             Compila el modelo con torch.compile si está
                        disponible.
  --chunk_mb CHUNK_MB   Tamaño máximo en MB de cada .partN al exportar (0 =
                        solo .pt, sin partes).
```

## `millm_studio merge --help`

```text
usage: __main__.py [-h]
                   [--method {linear,slerp,task_arithmetic,ties,dare_ties}]
                   --ckpts CKPTS [CKPTS ...] --out OUT [--base BASE]
                   [--weights WEIGHTS [WEIGHTS ...]]
                   [--scales SCALES [SCALES ...]] [--t T] [--density DENSITY]
                   [--drop_rate DROP_RATE] [--seed SEED] [--chunk_mb CHUNK_MB]

Fusión de modelos MiLLM (Linear Soup, SLERP, Task Arithmetic, TIES, DARE-
TIES).

options:
  -h, --help            show this help message and exit
  --method {linear,slerp,task_arithmetic,ties,dare_ties}
                        Método de fusión de pesos.
  --ckpts CKPTS [CKPTS ...]
                        Checkpoints a fusionar (o especialistas en
                        task_arithmetic/ties/dare_ties).
  --out OUT             Ruta de salida para el checkpoint fusionado (.pt).
  --base BASE           Checkpoint base (requerido para task_arithmetic, ties
                        y dare_ties).
  --weights WEIGHTS [WEIGHTS ...]
                        Pesos para linear merge (se normalizan a suma 1.0).
  --scales SCALES [SCALES ...]
                        Escalas para especialistas: en task_arithmetic escala
                        la suma de task vectors; en ties/dare_ties pondera
                        tanto el voto de signo como la media disjunta (>= 0).
  --t T                 Factor de interpolación SLERP (0.0 = primer ckpt, 1.0
                        = segundo ckpt).
  --density DENSITY     Fracción top-k de magnitud a conservar en TIES/DARE-
                        TIES (0 < density <= 1).
  --drop_rate DROP_RATE
                        Tasa de descarte Bernoulli en DARE-TIES antes de
                        reescalar (0 <= drop_rate < 1).
  --seed SEED           Semilla RNG para DARE-TIES.
  --chunk_mb CHUNK_MB   Tamaño máximo en MB para los fragmentos .partN (0 =
                        solo .pt, sin partes).
```

## `millm_studio expand --help`

```text
usage: millm_studio expand [-h] --base_model BASE_MODEL
                           [--strategy {block_expansion,moe_upcycling,lora,continual_sft}]
                           [--add_params_m ADD_PARAMS_M]
                           [--add_layers ADD_LAYERS]
                           [--num_experts NUM_EXPERTS] [--moe_top_k MOE_TOP_K]
                           [--domain DOMAIN] [--goal GOAL]
                           [--extra_jsonl EXTRA_JSONL] [--steps STEPS]
                           [--dtype {keep,f16,f32,bf16}] --out_dir OUT_DIR
                           [--seed SEED]

Expande parámetros (Block Expansion / Sparse MoE Upcycling) y especializa
modelos MiLLM o Hugging Face (Qwen/Llama).

options:
  -h, --help            show this help message and exit
  --base_model BASE_MODEL
                        Ruta local (.safetensors / .pt) o ID de Hugging Face
                        (ej. Qwen/Qwen2.5-1.5B-Instruct).
  --strategy {block_expansion,moe_upcycling,lora,continual_sft}
                        Técnica de expansión: block_expansion (+capas
                        identidad), moe_upcycling (+expertos), lora o
                        continual_sft.
  --add_params_m ADD_PARAMS_M
                        Parámetros nuevos objetivo a sumar en millones (ej.
                        500 o 2000 para +2B; default: 250).
  --add_layers ADD_LAYERS
                        Cantidad exacta de bloques nuevos a insertar (0 =
                        calcular automáticamente desde --add_params_m).
  --num_experts NUM_EXPERTS
                        Cantidad de expertos cuando --strategy=moe_upcycling
                        (default: 4).
  --moe_top_k MOE_TOP_K
                        Expertos activos por token en moe_upcycling (default:
                        2).
  --domain DOMAIN       Dominio objetivo para el dataset semilla de
                        especialización.
  --goal GOAL           Descripción en lenguaje natural de lo que debe
                        aprender el modelo expandido.
  --extra_jsonl EXTRA_JSONL
                        Ruta opcional a un archivo .jsonl propio de pares
                        user/assistant.
  --steps STEPS         Pasos objetivo recomendados para registrar en el plan
                        de entrenamiento.
  --dtype {keep,f16,f32,bf16}
                        Precisión al guardar .safetensors expandido (default:
                        f16).
  --out_dir OUT_DIR     Carpeta de salida para el checkpoint expandido,
                        dataset semilla y reporte.
  --seed SEED           Semilla determinística (default: 42).
```

## `millm_studio steer --help`

```text
usage: millm_studio steer [-h] [--ckpt CKPT] [--hf_model HF_MODEL]
                          [--tokenizer TOKENIZER]
                          [--preset {abliterate,anti_slop,anti_sycophancy,concise}]
                          [--pos_file POS_FILE] [--neg_file NEG_FILE]
                          [--alpha ALPHA] [--rank RANK]
                          [--layer_start LAYER_START] [--layer_end LAYER_END]
                          [--save_directions SAVE_DIRECTIONS]
                          [--dtype {keep,f16,f32,bf16}] --out OUT

Abliteración Direccional Multi-Rango (ARA) y Steering de pesos sin entrenar
(100 % MIT).

options:
  -h, --help            show this help message and exit
  --ckpt CKPT           Ruta a un checkpoint local MiLLM (.safetensors o .pt)
                        para procesar en NumPy sin PyTorch.
  --hf_model HF_MODEL   ID o carpeta de un modelo Hugging Face (ej.
                        Qwen/Qwen2.5-1.5B-Instruct) para procesar en
                        PyTorch/GPU.
  --tokenizer TOKENIZER
                        Ruta opcional a tokenizer.json al procesar un
                        checkpoint local --ckpt.
  --preset {abliterate,anti_slop,anti_sycophancy,concise}
                        Preset de modificación de comportamiento (default:
                        abliterate).
  --pos_file POS_FILE   Archivo .txt/.jsonl propio con ejemplos del
                        comportamiento a eliminar (+).
  --neg_file NEG_FILE   Archivo .txt/.jsonl propio con ejemplos del
                        comportamiento deseado (-).
  --alpha ALPHA         Intensidad de proyección (1.0 = abliteración ortogonal
                        exacta; default: 1.0).
  --rank RANK           Rango SVD / ARA de direcciones ortonormales por capa
                        (default: 2).
  --layer_start LAYER_START
                        Fracción inicial de capas a modificar (default: 0.15).
  --layer_end LAYER_END
                        Fracción final de capas a modificar (default: 0.92).
  --save_directions SAVE_DIRECTIONS
                        Ruta opcional .safetensors donde exportar los vectores
                        U_l extraídos (para millm.exe steer).
  --dtype {keep,f16,f32,bf16}
                        Precisión de salida al guardar .safetensors local
                        (default: f16).
  --out OUT             Ruta de salida (.safetensors para --ckpt o carpeta
                        para --hf_model).
```

## `millm_studio export-gguf --help`

```text
usage: __main__.py [-h] --ckpt CKPT --tokenizer TOKENIZER --out OUT
                   [--quant {f32,f16,q8_0,q4_0}] [--name NAME]
                   [--modelfile MODELFILE] [--chunk_mb CHUNK_MB]

Exporta checkpoints .pt de MiLLM a formato binario GGUF v3 (puro
Python/NumPy).

options:
  -h, --help            show this help message and exit
  --ckpt CKPT           Ruta al checkpoint .pt de MiLLM.
  --tokenizer TOKENIZER
                        Ruta al archivo tokenizer.json.
  --out OUT             Ruta de salida para el archivo .gguf.
  --quant {f32,f16,q8_0,q4_0}
                        Formato de pesos en GGUF (default: q8_0).
  --name NAME           Nombre opcional en metadata general.name.
  --modelfile MODELFILE
                        Ruta opcional donde guardar un Modelfile de Ollama
                        apuntando al .gguf.
  --chunk_mb CHUNK_MB   Tamaño máximo en MB por fragmento .partN del .gguf (0
                        = sin dividir).
```

## `millm_studio export-safetensors --help`

```text
usage: __main__.py [-h] --ckpt CKPT --out OUT [--dtype {f16,f32,bf16,keep}]

Exporta checkpoints .pt de MiLLM a formato seguro .safetensors (sin PyTorch).

options:
  -h, --help            show this help message and exit
  --ckpt CKPT           Ruta al checkpoint .pt de entrada.
  --out OUT             Ruta de salida .safetensors.
  --dtype {f16,f32,bf16,keep}
                        Precisión de tensores flotantes de salida (default:
                        f16).
```

## `millm_studio eval --help`

```text
usage: __main__.py [-h] [--mode {colab,local,numpy}] [--session SESSION]
                   [--remote_dir REMOTE_DIR] [--model_dir MODEL_DIR]
                   [--ckpts CKPTS [CKPTS ...]] [--out_md OUT_MD]
                   [--out_json OUT_JSON] [--golden]
                   [--rubric_file RUBRIC_FILE] [--val_bin VAL_BIN]
                   [--val_meta VAL_META] [--val_text VAL_TEXT]
                   [--val_seq_len VAL_SEQ_LEN]
                   [--val_max_blocks VAL_MAX_BLOCKS]
                   [--verifier_timeout VERIFIER_TIMEOUT]
                   [--temperature TEMPERATURE] [--top_p TOP_P]
                   [--max_new_tokens MAX_NEW_TOKENS]
                   [--repetition_penalty REPETITION_PENALTY] [--int8]
                   [--prompts PROMPTS [PROMPTS ...]]

Benchmark comparativo de checkpoints MiLLM-ES.

options:
  -h, --help            show this help message and exit
  --mode {colab,local,numpy}
  --session SESSION
  --remote_dir REMOTE_DIR
  --model_dir MODEL_DIR
  --ckpts CKPTS [CKPTS ...]
                        Checkpoints a evaluar (nombres en
                        model_dir/.pt/.safetensors o 'auto').
  --out_md OUT_MD, --out-md OUT_MD
                        Archivo Markdown de salida.
  --out_json OUT_JSON, --out-json OUT_JSON
                        Reporte JSON completo.
  --golden              Evalúa los prompts fijos versionados en
                        eval/golden_prompts.json con rúbrica y pass@1.
  --rubric_file RUBRIC_FILE
                        JSON alternativo de prompts con rúbrica.
  --val_bin VAL_BIN     Split held-out val_tokens.bin para medir
                        val_bpb/val_ppl.
  --val_meta VAL_META   Archivo val_meta.json opcional asociado a --val_bin.
  --val_text VAL_TEXT   Archivo held-out val_heldout.txt para comparar vocabs.
  --val_seq_len VAL_SEQ_LEN
  --val_max_blocks VAL_MAX_BLOCKS
  --verifier_timeout VERIFIER_TIMEOUT
  --temperature TEMPERATURE
  --top_p TOP_P
  --max_new_tokens MAX_NEW_TOKENS
  --repetition_penalty REPETITION_PENALTY
  --int8                Cuantización dinámica int8 en CPU local.
  --prompts PROMPTS [PROMPTS ...]
                        Prompts personalizados opcionales.
```

## `millm_studio watch --help`

```text
usage: __main__.py [-h] [--log LOG] [--follow] [--interval INTERVAL]
                   [--title TITLE]

Monitor en vivo de entrenamiento MiLLM-ES.

options:
  -h, --help           show this help message and exit
  --log LOG            Ruta al archivo de log de entrenamiento.
  --follow             Permanece escuchando nuevas líneas.
  --interval INTERVAL  Intervalo de refresco en segundos.
  --title TITLE        Título del panel.
```

## `millm_studio chat --help`

```text
usage: __main__.py [-h] [--mode {auto,numpy,local,colab}] [--session SESSION]
                   [--remote_dir REMOTE_DIR] [--model_dir MODEL_DIR]
                   [--ckpt CKPT] [--int8] [--kv-int8]
                   [--temperature TEMPERATURE] [--top_p TOP_P]
                   [--max_new_tokens MAX_NEW_TOKENS] [--no-think]
                   [--force-think] [--debug]

Chat interactivo por terminal con MiLLM-ES.

options:
  -h, --help            show this help message and exit
  --mode {auto,numpy,local,colab}
  --session SESSION
  --remote_dir REMOTE_DIR
  --model_dir MODEL_DIR
  --ckpt CKPT
  --int8                Cuantización dinámica int8 en CPU local
  --kv-int8             Cuantiza el KV-cache a int8 en inferencia NumPy
  --temperature TEMPERATURE
  --top_p TOP_P
  --max_new_tokens MAX_NEW_TOKENS
  --no-think            Oculta el bloque <think> al mostrar respuestas
  --force-think         Fuerza el prefijo <think> al inicio de la respuesta
  --debug               Activa el inspector de probabilidades token por token
```

## `millm_studio ui --help`

```text
usage: __main__.py [-h] [--host HOST] [--port PORT] [--model_dir MODEL_DIR]
                   [--ckpt CKPT] [--int8] [--no-browser]

Interfaz web local offline para MiLLM-Studio (estilo nanochat).

options:
  -h, --help            show this help message and exit
  --host HOST
  --port PORT
  --model_dir MODEL_DIR
  --ckpt CKPT
  --int8
  --no-browser
```
