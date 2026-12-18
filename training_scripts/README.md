# training_scripts — Recetas de entrenamiento MiLLM-ES 53M / 88M / 120M / 150M / 250M

Carpeta con **42 scripts numerados** (`01_…` a `42_…`), un helper `_common.py` y este índice.
Cada script es autónomo, usa **solo stdlib** en arranque y `--dry_run` (excepto `01`, que consulta `torch`/`tokenizers`/`datasets` si están instalados) y ejecuta la CLI real:

```bash
python -m millm_studio <data|tokenizer|pretrain|sft|dpo|grpo|reason|merge|export-gguf|export-safetensors|eval|watch|chat|ui|check|info|colab-status|colab-stop> ...
```

mediante `subprocess.run([sys.executable, "-m", "millm_studio", ...], check=True)` con `PYTHONPATH` apuntando a la raíz del repo (`MILLM_REPO`, carpeta padre de `training_scripts/` o cwd).

## Convenciones

- **Modo simulación**: todos aceptan `--dry_run` (imprime los comandos y acciones sin ejecutar ni escribir archivos). En `--dry_run` los chequeos de archivos faltantes solo avisan.
- **Argumentos extra tolerados**: usan `parse_known_args()`, así que `-f kernel.json` de Colab no rompe nada.
- **`--work_dir`**: todos lo aceptan. En `18`/`19`/`20`/`36`/`37` es la carpeta de checkpoints locales y también se puede pasar como `--models_dir`.
- **`--chunk_mb`** (default 50 en la CLI; los scripts usan **45** en entrenamientos y **0** en ablaciones/smoke/merges): tamaño máximo de cada fragmento `.partN` al exportar; con `0` se exporta sin `.partN`. Se pasa a `pretrain`, `sft`, `dpo`, `reason`, `grpo`, `merge` y `export-gguf`.
- **`--verifier_timeout`** (default `10.0`, script `10`; `5.0` en script `38`): timeout en segundos por test del verificador aislado AST.
- **`--fresh`** (en `05`, `07`, `08`, `09`, `28`, `29`, `31`, `32`): borra el checkpoint de reanudación (`checkpoints/pretrain_resume.pt` o `sft_resume.pt`) antes de entrenar. `grpo`, `dpo` y `reason` no tienen resume.
- **UTF-8**: salida forzada a UTF-8, sin emojis, mensajes en español.

---

## Tabla de los 42 scripts (por categoría)

### 1. Preparación, Datos y Tokenizador (`01`–`04`, `22`, `25`–`27`, `33`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 01 | `01_preparar_entorno.py` | Diagnóstico: Python, paquetes, GPU/VRAM, disco, repo. Con `--install` instala `tokenizers` y `datasets`. | Ninguna (repo subido) | Diagnóstico por pantalla | 1–2 min |
| 02 | `02_datos_base_es.py` | `millm_studio data`: descarga Wikipedia ES + Alpaca/bertin/alpaca ES + código, entrena tokenizer BPE 16.384 y arma dataset v1. | Ninguna (opcional `--custom_jsonl`) | `<work_dir>/tokenizer.json`, `pretrain_tokens.bin`, `sft_chat.jsonl` | 25–50 min |
| 03 | `03_datos_codigo_jsonl.py` | Genera JSONL propio en español: Python, JS, HTML/CSS y depuración (explicaciones, problemas y fixes). | Ninguna | `<work_dir>/data/code_sft_extra.jsonl` | < 1 min |
| 04 | `04_curar_sft_codigo.py` | Filtra pares de código de `sft_chat.jsonl`, deduplica, suma extras de `03` y hace staging de `/content/millm_code`. | `sft_chat.jsonl`, `tokenizer.json`, `pretrain` (`05`/`06`), extras (`03`) | `/content/millm_code/data/sft_chat.jsonl`, `sft_codigo_problemas.jsonl`, `code_curation.json` | 2–5 min |
| 22 | `22_datos_razonamiento_es.py` | Genera `sft_razonamiento_es_multiturno.jsonl`: matemática y lógica con `<think>`, `TRAIN_TASKS` Python sin fuga y diálogos multi-turno. | Ninguna (`datasets` opcional con `--hf_mix`) | `<work_dir>/data/sft_razonamiento_es_multiturno.jsonl` | < 1 min (`2–4 min` con `--hf_mix`) |
| 25 | `25_datos_v2_heldout_es.py` | `data --profile v2 --val_mb 2.0`: FineWeb-2 (`spa_Latn`), UltraChat/SmolTalk ES, OASST1/2, código + split held-out (`val_tokens.bin`, `val_heldout.txt`). | Ninguna (opcional `--custom_jsonl`) | `<work_dir>/tokenizer.json`, `pretrain_tokens.bin`, `val_tokens.bin`, `val_meta.json`, `val_heldout.txt` | 30–60 min |
| 26 | `26_datos_curriculum_estrecho_es.py` | Generador 100 % stdlib de currículum estrecho estilo *TinyStories* en ES (micro-relatos, diálogos, lógica y Python) con personajes disjuntos en held-out. | Ninguna (opcional `--train_tokenizer`) | `data/curriculum_estrecho_es.txt`, `curriculum_estrecho_sft.jsonl`, `curriculum_val_heldout.txt` | < 2 s CPU local |
| 27 | `27_tokenizer_bpe_custom.py` | Entrena tokenizador Byte-Level BPE propio (`--preset 8k|12k|16k|32k`) y mide compresión `bytes/token` en español y código. | Archivos UTF-8 `--inputs` (autodetecta `data/*.txt`) | `<work_dir>/tokenizer.json` + reporte compresión | 1–5 min |
| 33 | `33_datos_preferencias_dpo_es.py` | Generador stdlib de 150 pares DPO `{"prompt","chosen","rejected"}` anti-bucles, identidad honesta, código seguro y `<think>` genuino. | Ninguna | `<work_dir>/data/dpo_preferencias_es.jsonl` | < 1 s CPU local |

### 2. Pre-entrenamiento y Escalado (`05`–`06`, `21`, `28`–`31`, `41`–`42`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 05 | `05_pretrain_base_53m.py` | Pretrain base **53.5M** desde cero: Muon+AdamW, QK-Norm, z-Loss, 2.500 pasos de 7.500. | `pretrain_tokens.bin` (`02`/`25`) | `out/millm_pretrain_fp16.pt` + `checkpoints/pretrain_resume.pt` | 50–75 min (T4) |
| 06 | `06_pretrain_continuacion.py` | Continúa el pretrain `53.5M` desde `pretrain_resume.pt` hasta el paso 5.000. | `checkpoints/pretrain_resume.pt` (`05`) | `out/millm_pretrain_fp16.pt` actualizado | 50–75 min (T4) |
| 21 | `21_pretrain_120m_es.py` | Pretrain **MiLLM-ES 120M** (`122.7M` params: `768 / 16 / 12:4 / 2304`, `seq=1024`, `bf16` + `--grad_checkpoint`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + `checkpoints/pretrain_resume.pt` | 45–70 min (A100) / 2.5–3.5 h (L4) |
| 28 | `28_pretrain_88m_es.py` | Pretrain **MiLLM-ES 88M** (`85.7M` params: `768 / 12 / 12:2 / 2048`, `seq=1024`, `rope_theta=100000`, `--eval_every` + `metrics.jsonl`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + `out/metrics.jsonl` | 30–50 min (A100) / 1.5–2.5 h (L4) |
| 29 | `29_pretrain_250m_es.py` | Pretrain **MiLLM-ES 250M** (`247.0M` params: `1024 / 19 / 16:4 / 2816 / 32k`, `seq=2048`, `bf16` + `--grad_checkpoint` + `--compile`). | Corpus extenso + `tokenizer.json` (`32k`) | `out/millm_pretrain_fp16.pt` + `out/metrics.jsonl` | A100 recomendado (merge `fp32` requiere 8–16 GB RAM) |
| 30 | `30_contexto_largo_rope.py` | Extiende el contexto de `512`/`1024` a `2048+` desde `--init_from` usando `--rope_scaling_factor` (default `2.0`), `--rope_theta 100000` y LR suave (`--preset 53m|88m|120m|150m`). | Checkpoint pretrain `--init_from` + `pretrain_tokens.bin` | `out/millm_pretrain_fp16.pt` | 20–45 min (L4/A100) |
| 31 | `31_pretrain_cooldown_wsd.py` | Fase corta de **cooldown / decay WSD** desde `--init_from` (`--lr 1.5e-4 -> 1e-5`, `--eval_every 100`) para exprimir convergencia antes de SFT (`--preset 53m|88m|120m|150m`). | Checkpoint pretrain `--init_from` | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | 15–30 min |
| 41 | `41_pretrain_moe_compacto_es.py` | Pre-entrenamiento **SparseMoE** v3.0 (`--preset compacto|400m`, 8 expertos top-2 SwiGLU + balance Switch-style `--moe_aux_loss_weight`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + `out/metrics.jsonl` | 1.5–4 h (T4/L4/A100) |
| 42 | `42_contexto_largo_yarn_16k.py` | Extensión progresiva de contexto largo hasta **16K** (`--seq_len 16384`, `--rope_scaling_type yarn`, `--rope_scaling_factor 16.0`) desde `--init_from`. | Checkpoint pretrain `--init_from` + `pretrain_tokens.bin` | `out/millm_pretrain_fp16.pt` + `out/metrics.jsonl` | 40–120 min (L4/A100) |

### 3. Post-entrenamiento: SFT, LoRA, Especialistas, Razonamiento, GRPO y DPO (`07`–`12`, `32`, `34`–`35`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 07 | `07_sft_chat_es.py` | SFT de chat en español (rama `chat`). | `sft_chat.jsonl` (`02`) + `millm_pretrain_fp16.pt` | `out/millm_sft_fp16.pt` + `checkpoints/sft_resume.pt` | 40–60 min (T4) |
| 08 | `08_sft_codigo_especialista.py` | **Especialista código 1** (Python/JS/HTML, rama `code1`) en `/content/millm_code`. | `code_curation.json` y `sft_chat.jsonl` (`04`) + pretrain | `/content/millm_code/out/millm_sft_fp16.pt` | 30–50 min (T4) |
| 09 | `09_sft_codigo_problemas.py` | **Especialista código 2 (parte 1)**: SFT de problemas Python (`code2`). | `sft_codigo_problemas.jsonl` (`04`) + pretrain | `/content/millm_code_grpo/out/millm_sft_fp16.pt` | 20–35 min (T4) |
| 10 | `10_grpo_codigo_verificador.py` | **Especialista código 2 (parte 2)**: GRPO con verificador AST de tests (60 pasos, grupo 4, KL 0.04, timeout 10 s). | `millm_sft_fp16.pt` (`09`) + `tokenizer.json` | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 15–30 min (T4) |
| 11 | `11_reason_r1_corto.py` | Razonamiento R1 corto (250 pasos, `think_weight=2.0`). | Chat SFT (`/content/mi_llm/out/millm_sft_fp16.pt`) | `/content/millm_reason/out/millm_reason_corto_fp16.pt` | 10–25 min (T4) |
| 12 | `12_reason_r1_largo.py` | Razonamiento R1 largo (700 pasos, `think_weight=2.5`). Rama `reason` recomendada. | Chat SFT (`/content/mi_llm/out/millm_sft_fp16.pt`) | `/content/millm_reason/out/millm_reason_largo_fp16.pt` | 30–55 min (T4) |
| 32 | `32_sft_lora_eficiente.py` | SFT eficiente con **LoRA** (`--lora_rank 16`, `--lora_alpha 32`, `--grad_checkpoint`, fusiona al exportar). | `sft_chat.jsonl` + `millm_pretrain_fp16.pt` | `out/millm_lora_adapter.pt` + `out/millm_sft_fp16.pt` | 15–30 min (baja VRAM) |
| 34 | `34_dpo_alineacion_es.py` | Alineación **DPO** (`--beta 0.1`, `--lr 5e-6`, `--steps 150`) sobre chat SFT o modelo fusionado usando `33` (`--use_builtin` opcional). | `--base_ckpt` + `data/dpo_preferencias_es.jsonl` | `out/millm_dpo_fp16.pt` | 10–20 min |
| 35 | `35_sft_especialistas_conocimiento_y_redaccion.py` | Prepara y entrena especialistas `knowledge` (`/content/millm_knowledge`) y `writing` (`/content/millm_writing`) filtrando `sft_chat.jsonl`. | `sft_chat.jsonl` + `millm_pretrain_fp16.pt` | `.../out/millm_sft_fp16.pt` (`--domain conocimiento|redaccion|ambos`) | 25–45 min por rama |

### 4. Ablaciones y Smoke Test (`13`–`15`, `17`, `24`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 13 | `13_ablacion_adamw.py` | Control `Muon+AdamW` en `/content/millm_abl_muon` vs `AdamW` puro en `/content/millm_abl_adamw` (800 pasos). | `pretrain_tokens.bin` + `tokenizer.json` | `…/out/millm_pretrain_fp16.pt` | 15–25 min/corrida |
| 14 | `14_ablacion_sin_qknorm_zloss.py` | Ablación de arquitectura: `use_qk_norm=0` y `z_loss=0` (800 pasos) vs control de `13`. | Datos base / control de `13` | `/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt` | 15–25 min |
| 15 | `15_ablacion_lr.py` | Barrido de learning rate (`3e-4`, `6e-4`, `1.2e-3`, 400 pasos c/u). | Datos base | `/content/millm_abl_lr/lr_<tag>/out/millm_pretrain_fp16.pt` | 10–15 min/corrida |
| 17 | `17_smoke_test_pipeline.py` | Smoke test end-to-end chico (`256 / 4 capas / seq 128`): pretrain 30 → sft 10 → reason 10 → grpo 2 → eval. | Datos de `02` | `/content/millm_smoke/out/*_fp16.pt` + `reporte_smoke.md` | 10–20 min |
| 24 | `24_ablacion_vocab_y_baseline.py` | Compara `AdamW` baseline (`use_qk_norm=0, z_loss=0`) vs `Muon+QK-Norm+z-Loss`, y vocabularios (`--compare_vocabs 8192 12288 16384`) por `val_bpb` sobre los mismos bytes held-out. | Datos de `25`/`02` (`val_tokens.bin`, `val_heldout.txt`) | `millm_abl_adamw_base/`, `millm_abl_muon_qknorm/`, `millm_abl_vocab_<V>/`, `reportes/eval_abl_*.json` | 15–25 min/corrida |

### 5. Fusión Branch-Train-Merge (`18`–`20`, `36`–`37`)

| N° | Archivo | Qué hace / fusiona | Entrada / base | Salida | Notas RAM |
|----|---------|--------------------|----------------|--------|-----------|
| 18 | `18_merge_linear.py` | Fusión Linear Soup (chat `0.40`, code1 `0.25`, code2 `0.20`, reason `0.15`). | Checkpoints `.pt`/`.safetensors` en `--work_dir` | `millm_final_linear_fp16.pt` (+ `.partN`) | `53.5M` entra en **4 GB** |
| 19 | `19_merge_slerp.py` | Fusión SLERP entre 2 ramas (`chat` + `code1`, `t=0.45`). | 2 checkpoints en `--work_dir` | `millm_slerp_chat_code_fp16.pt` (+ `.partN`) | `53.5M` entra en **4 GB** |
| 20 | `20_merge_task_arithmetic.py` | Task Arithmetic (`base + Σ scales*(rama - base)`). | `base` + ramas en `--work_dir` | `millm_final_ta_fp16.pt` (+ `.partN`) | `53.5M` entra en **4 GB** |
| 36 | `36_merge_ties_especialistas.py` | Fusión **TIES-Merging** (`--method ties --density 0.5`) sobre `base` + especialistas (incluye `knowledge` y `writing`). | `base` + ramas en `--work_dir` | `millm_final_ties_fp16.pt` | `>= 120M`: correr en Colab / 8–16 GB |
| 37 | `37_merge_dare_ties_especialistas.py` | Fusión **DARE-TIES** (`--method dare_ties --density 0.5 --drop_rate 0.3 --seed 42`). | `base` + ramas en `--work_dir` | `millm_final_dare_ties_fp16.pt` | `>= 120M`: correr en Colab / 8–16 GB |

### 6. Evaluación, Release y Pipelines Maestros (`16`, `23`, `38`–`40`)

| N° | Archivo | Qué hace / orquesta | Entrada / base | Salida | Costo / Notas |
|----|---------|---------------------|----------------|--------|---------------|
| 16 | `16_eval_comparativo.py` | `eval --mode local` comparando múltiples ramas con perfiles `general`, `codigo` y `razonamiento`. | `tokenizer.json` + checkpoints | `/content/reportes/eval_comparativo.md` | 5–15 min |
| 23 | `23_pipeline_razonamiento_es_150m.py` | Pipeline integral con tope **<= 150M** (`148.7M` params: `896/16/14:2/2432`): `data → pretrain → sft → reason → export-gguf`. | `22_datos_razonamiento_es.py` | `millm_es_150m_reason_fp16.pt` + `.gguf` (`q8_0`) | 1.5–2 h (A100) / 4–5 h (L4) |
| 38 | `38_eval_golden_y_val_bpb.py` | **Release Gate v1.4.0**: `eval --mode numpy --golden` (20 prompts con rúbrica + `pass@1`) + `val_bpb`/`val_ppl` sobre `val_tokens.bin` o `--val_text`. | `--model_dir`, `--ckpts`, `val_tokens.bin`/`val_meta.json` | `release_gate.md` + `release_gate.json` (todas las salidas literales) | 1–5 min CPU (`--int8` opcional) |
| 39 | `39_exportar_release_hf_ollama.py` | Empaquetado completo HF + Ollama: `export-safetensors` (`f16`), `export-gguf` (`q8_0` + `Modelfile`, `--also_f16` opcional) y `tools/verify_gguf_parity.py`. | Checkpoint `.pt`/`.safetensors` + `tokenizer.json` | `.safetensors`, `-q8_0.gguf`, `Modelfile`, comando `llama-quantize Q4_K_M` | < 1 min CPU |
| 40 | `40_pipeline_btm_5_ramas_completo.py` | **Orquestador maestro BTM 5 ramas** (`--preset 53m|88m|120m|150m`, `--merge_method ties|dare_ties`, `--stage all|data|pretrain|specialists|merge|dpo|eval|export`). | `millm_studio` + recetas `22`, `33` | Pipeline completo hasta `.safetensors`, `.gguf`, `Modelfile` y Release Gate | Por etapas en T4/L4/A100 |

---

## Orden recomendado `1 → 42`

1. **Entorno y datos**: `01` → `25` (perfil `v2` + held-out) o `02` (v1) → opcional `26` (currículum estrecho estilo TinyStories) / `27` (BPE custom) / `03` → `17` (smoke test).
2. **Ablaciones rápidas (opcional antes de gastar GPU larga)**: `24` (AdamW baseline y vocabularios `8k/12k/16k` con `val_bpb`) o `13` → `14`, `15`.
3. **Pre-entrenamiento base**: elegí tamaño según presupuesto: `05` (+ `06`) para `53.5M`, `28` (`88M`), `21` (`120M`), `23` (`150M` todo-en-uno), `29` (`250M`) o `41` (`SparseMoE` compacto/400M). Opcional: `31` (cooldown WSD), `30` (contexto largo lineal `2048+`) y `42` (contexto largo YaRN `16K`).
4. **Especialistas y alineación**: `07` (`chat` SFT, o `32` con LoRA) → `04` + `08` (`code1`) → `09` + `10` (`code2` + GRPO) → `22` + `11`/`12` (`reason` `<think>`) → `35` (`knowledge` y `writing`).
5. **Fusión BTM**: `36` (`ties`) o `37` (`dare_ties`), o clásicas `18`/`19`/`20` (`53.5M` corre en 4 GB; `120M–250M` correr en Colab o equipo de 8–16 GB).
6. **DPO final**: `33` (150 pares preferencias ES) → `34` (DPO sobre modelo fusionado).
7. **Evaluación y Release**: `38` (Release Gate: 20 prompts golden + `val_bpb`) → `39` (`.safetensors` + `.gguf` + `Modelfile` + verificación de paridad GGUF). *(O ejecutá todo el flujo BTM por etapas con `40`.)*

### Mapa de fusión (Branch-Train-Merge ampliado)

```
base  (/content/mi_llm/out/millm_pretrain_fp16.pt)
 ├─ chat       (/content/mi_llm/out/millm_sft_fp16.pt)               <- 07 (o 32 LoRA)
 │    └─ reason_corto (/content/millm_reason/out/millm_reason_corto_fp16.pt) <- 11
 │    └─ reason_largo (/content/millm_reason/out/millm_reason_largo_fp16.pt) <- 12 (= "reason")
 ├─ code1      (/content/millm_code/out/millm_sft_fp16.pt)           <- 08 (Python/JS/HTML)
 ├─ code2      (/content/millm_code_grpo/out/millm_grpo_fp16.pt)     <- 09 + 10 (problemas + GRPO)
 ├─ knowledge  (/content/millm_knowledge/out/millm_sft_fp16.pt)      <- 35 (conocimiento ES)
 ├─ writing    (/content/millm_writing/out/millm_sft_fp16.pt)        <- 35 (redacción/tutoría ES)
 └─ merge (18/19/20/36 TIES/37 DARE-TIES) -> DPO (33 + 34) -> Release Gate (38) -> HF/Ollama (39)
```

Nombres planos sugeridos al descargar los `.pt` a la PC (los tokens de `18`/`19`/`20`/`36`/`37` los resuelven contra `--work_dir`):

| Token | Nombre local |
|-------|--------------|
| `base` | `millm_pretrain_fp16.pt` |
| `chat` | `millm_sft_fp16.pt` |
| `code1` | `millm_code_sft_fp16.pt` |
| `code2` | `millm_code_grpo_fp16.pt` |
| `knowledge` | `millm_knowledge_sft_fp16.pt` |
| `writing` | `millm_writing_sft_fp16.pt` |
| `reason` / `reason_largo` | `millm_reason_largo_fp16.pt` |
| `reason_corto` | `millm_reason_corto_fp16.pt` |

## Subir y ejecutar en Colab

`colab_runner` (`millm_studio/colab_runner.py`) es un **módulo de funciones** (`exec_streaming`, `exec_code`, `download_chunked`, `reassemble_chunks`, `status`, `stop_session`), no un subcomando de la CLI. La ruta oficial recomendada es abrir [notebooks/MiLLM_Studio_Colab.ipynb](../notebooks/MiLLM_Studio_Colab.ipynb) directamente en Colab o clonar el repo en una celda:

```bash
!cd /content && python3 training_scripts/25_datos_v2_heldout_es.py --work_dir /content/mi_llm --dry_run
!cd /content && python3 training_scripts/40_pipeline_btm_5_ramas_completo.py --preset 150m --dry_run
```

*(Si usás el CLI experimental `colab` en Windows, recordá que `colab exec` no soporta `-c`: enviá el código Python por `stdin` en ASCII llamando a `runpy.run_path(...)` y subí `.py` en UTF-8.)*

## Otras notas y verificación

- **`04_curar_sft_codigo.py`** y **`35_sft_especialistas_conocimiento_y_redaccion.py`** hacen staging seguro (`_common.prepare_specialist_work_dir` usa symlinks o copias sin escribir a través de symlinks).
- **`26`** y **`33`** son 100 % determinísticos sin internet y no filtran ejemplos de validación ni `EVAL_TASKS`.
- **Verificación local** (Windows, PowerShell):
  - `python -B -m compileall -q millm_studio tests training_scripts tools`
  - `python -B .agents\skills\millm-training-recipes\scripts\validate_training_scripts.py --repo .` (valida los **42** scripts `01`..`42` contra el `--help` real de la CLI; debe terminar en `exit 0`).
