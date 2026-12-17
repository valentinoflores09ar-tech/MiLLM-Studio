# training_scripts — Recetas de entrenamiento MiLLM-ES 53M / 120M / 150M (Colab)

Carpeta con **24 scripts numerados** (`01_…` a `24_…`), un helper `_common.py` y este índice.
Cada script es autónomo, usa **solo stdlib** (excepto `01`, que consulta `torch`/`tokenizers`/`datasets` si están instalados) y ejecuta la CLI real:

```bash
python -m millm_studio <data|tokenizer|pretrain|sft|grpo|reason|merge|eval|watch|chat|ui|check|info|colab-status|colab-stop> ...
```

mediante `subprocess.run([sys.executable, "-m", "millm_studio", ...], check=True)` con `PYTHONPATH` apuntando a la raíz del repo (`MILLM_REPO`, carpeta padre de `training_scripts/` o cwd).

## Convenciones

- **Modo simulación**: todos aceptan `--dry_run` (imprime los comandos y acciones sin ejecutar ni escribir). En `--dry_run` los chequeos de archivos faltantes solo avisan.
- **Argumentos extra tolerados**: usan `parse_known_args()`, así que `-f kernel.json` de Colab no rompe nada.
- **`--work_dir`**: todos lo aceptan. En `18`/`19`/`20` es la carpeta de `.pt` locales y también se puede pasar como `--models_dir`.
- **`--chunk_mb`** (default 50 en la CLI; los scripts usan **45** en entrenamientos y **0** en ablaciones/smoke): tamaño máximo de cada fragmento `.partN` al exportar `.pt`; con `0` se exporta sin `.partN`. Se pasa a `pretrain`, `sft`, `reason`, `grpo` y `merge`.
- **`--verifier_timeout`** (default `10.0`, script `10`): timeout en segundos por test del verificador aislado de GRPO.
- **`--fresh`** (en `05`, `07`, `08`, `09`): borra el checkpoint de reanudación (`checkpoints/pretrain_resume.pt` o `sft_resume.pt`) antes de entrenar. `grpo` y `reason` no tienen resume.
- **UTF-8**: salida forzada a UTF-8, sin emojis, mensajes en español.

## Tabla de los 24 scripts

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | T4 aprox | Cuándo usarlo |
|----|---------|--------------------|----------------|--------|----------|---------------|
| 01 | `01_preparar_entorno.py` | Diagnóstico: Python, paquetes, GPU/VRAM, disco, repo. Con `--install` instala `tokenizers` y `datasets`. | Ninguna (repo subido) | Diagnóstico por pantalla | 1–2 min | Siempre primero |
| 02 | `02_datos_base_es.py` | `millm_studio data`: descarga Wikipedia ES + Alpaca/bertin/alpaca ES + datasets de código, entrena tokenizer BPE 16.384 y arma el dataset. | Ninguna (opcional `--custom_jsonl`) | `<work_dir>/tokenizer.json`, `data/pretrain_tokens.bin`, `data/sft_chat.jsonl` | 25–50 min | Después de 01 |
| 03 | `03_datos_codigo_jsonl.py` | Genera JSONL propio en español: Python, JS, HTML/CSS y depuración (explicaciones, problemas con bloque de razonamiento y fixes). | Ninguna | `<work_dir>/data/code_sft_extra.jsonl` | < 1 min | Después de 02, antes de 04 |
| 04 | `04_curar_sft_codigo.py` | Filtra pares de código del `sft_chat.jsonl` base, deduplica, suma los extras de 03 y hace staging de `/content/millm_code`. | `sft_chat.jsonl`, `tokenizer.json` de la base; `pretrain` de 05/06; `code_sft_extra.jsonl` de 03 | `/content/millm_code/data/sft_chat.jsonl`, `sft_codigo_problemas.jsonl`, `code_curation.json` | 2–5 min | Después de 03 y del pretrain de 05/06 |
| 05 | `05_pretrain_base_53m.py` | Pretrain base 53M desde cero: Muon+AdamW, QK-Norm, z-Loss, 2.500 pasos de 7.500. | `data/pretrain_tokens.bin` (02) | `out/millm_pretrain_fp16.pt` + `checkpoints/pretrain_resume.pt` | 50–75 min | Tras 01/02 |
| 06 | `06_pretrain_continuacion.py` | Continúa el pretrain desde el resume de 05 hasta el paso 5.000 (mismo cosine a 7.500). | `checkpoints/pretrain_resume.pt` de 05 | `out/millm_pretrain_fp16.pt` actualizado (pisa el de 2.500) | 50–75 min | Después de 05 |
| 07 | `07_sft_chat_es.py` | SFT de chat en español (rama `chat`). | `data/sft_chat.jsonl` (02) + `out/millm_pretrain_fp16.pt` (05/06) | `out/millm_sft_fp16.pt` + `checkpoints/sft_resume.pt` | 40–60 min | Después de 05/06 |
| 08 | `08_sft_codigo_especialista.py` | **Especialista código 1** (Python/JS/HTML, rama `code1`) en `/content/millm_code`. | `data/code_curation.json` y `data/sft_chat.jsonl` curados por 04 + tokenizer/pretrain enlazados | `/content/millm_code/out/millm_sft_fp16.pt` | 30–50 min | Después de 04 y 05 |
| 09 | `09_sft_codigo_problemas.py` | **Especialista código 2 (parte 1)**: SFT de resolución de problemas, rama `code2`, en `/content/millm_code_grpo`. | `sft_codigo_problemas.jsonl` de 04 + tokenizer y pretrain de la base | `/content/millm_code_grpo/out/millm_sft_fp16.pt` | 20–35 min | Después de 04 y 05 |
| 10 | `10_grpo_codigo_verificador.py` | **Especialista código 2 (parte 2)**: GRPO con verificador de tests (60 pasos, grupo 4, KL 0.04, timeout 10 s). | `/content/millm_code_grpo/out/millm_sft_fp16.pt` + `tokenizer.json` (09) | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 15–30 min | Después de 09 |
| 11 | `11_reason_r1_corto.py` | Razonamiento R1 corto (250 pasos, `think_weight=2.0`). | Chat SFT (`/content/mi_llm/out/millm_sft_fp16.pt`) + tokenizer | `/content/millm_reason/out/millm_reason_corto_fp16.pt` y `data/sft_reasoning.jsonl` | 10–25 min | Después de 07 |
| 12 | `12_reason_r1_largo.py` | Razonamiento R1 largo (700 pasos, `think_weight=2.5`). Rama `reason` recomendada. | Chat SFT (`/content/mi_llm/out/millm_sft_fp16.pt`) + tokenizer | `/content/millm_reason/out/millm_reason_largo_fp16.pt` y `data/sft_reasoning.jsonl` | 30–55 min | Después de 07 (alternativa o complemento de 11) |
| 13 | `13_ablacion_adamw.py` | Ablación de optimizador: control Muon+AdamW en `/content/millm_abl_muon` vs AdamW puro en `/content/millm_abl_adamw` (800 pasos c/u). | `pretrain_tokens.bin` + tokenizer de la base | `…/out/millm_pretrain_fp16.pt` en ambos work_dirs | 15–25 min por corrida | Cuando quieras medir el aporte de Muon |
| 14 | `14_ablacion_sin_qknorm_zloss.py` | Ablación de arquitectura: `use_qk_norm=0` y `z_loss=0` (800 pasos) vs el control Muon de 13. | Datos base; reutiliza o entrena el control `/content/millm_abl_muon` | `/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt` | 15–25 min | Después de 13 (o en su lugar) |
| 15 | `15_ablacion_lr.py` | Barrido de learning rate: 3e-4, 6e-4 y 1.2e-3 (400 pasos c/u, `muon_lr` escalado y `min_lr=lr/10`). | Datos base | `/content/millm_abl_lr/lr_<tag>/out/millm_pretrain_fp16.pt` | 10–15 min por corrida | Cuando quieras calibrar LR |
| 16 | `16_eval_comparativo.py` | `millm_studio eval --mode local` sobre varias ramas/checkpoints y perfiles `general`, `codigo`, `razonamiento`. | Tokenizer en `/content/mi_llm` y checkpoints (tokens `base/chat/code1/code2/reason_corto/reason_largo` o rutas `.pt`) | `/content/reportes/eval_comparativo.md` | 5–15 min | Después de 07–12 y de cada ablación |
| 17 | `17_smoke_test_pipeline.py` | Smoke test completo con modelo chico (hidden 256, 4 capas, seq 128): pretrain 30 → sft 10 → reason 10 → grpo 2 → eval 40 tokens. | Tokenizer, tokens y SFT de la base (02) | `/content/millm_smoke/out/*_fp16.pt` y `reporte_smoke.md` | 10–20 min | Después de 02, antes de gastar horas en T4 |
| 18 | `18_merge_linear.py` | Fusión linear ponderada (default chat 0.40, code1 0.25, code2 0.20, reason 0.15). **Local/PC con NumPy**. | `.pt` locales en `--work_dir` (tokens o rutas) | `<work_dir>/millm_final_linear_fp16.pt` (+ `.partN`) | 10–30 s | Después de descargar los checkpoints a la PC |
| 19 | `19_merge_slerp.py` | Fusión SLERP de 2 ramas (default chat + code1, `t=0.45`). **Local/PC con NumPy**. | `.pt` locales en `--work_dir` | `<work_dir>/millm_slerp_chat_code_fp16.pt` (+ `.partN`) | 10–30 s | Alternativa/complemento a 18 y 20 |
| 20 | `20_merge_task_arithmetic.py` | Fusión task arithmetic: `base + Σ scales[i]·(rama_i − base)` (default base=base, ramas chat/code1/code2/reason, escalas 0.50/0.40/0.40/0.25). **Local/PC con NumPy**. | `.pt` locales en `--work_dir` | `<work_dir>/millm_final_ta_fp16.pt` (+ `.partN`) | 10–30 s | Última receta; comparar con 18 y 19 |
| 21 | `21_pretrain_120m_es.py` | Pretrain **MiLLM-ES 120M** (`122.7M` params: `hidden=768`, `16` capas, `12/4` GQA, `ffn=2304`, `seq=1024`, `rope_theta=100000`, `bf16` + `--grad_checkpoint`). | `data/pretrain_tokens.bin` + `tokenizer.json` en `/content/mi_llm_120m` | `out/millm_pretrain_fp16.pt` + `checkpoints/pretrain_resume.pt` | 45–70 min (A100) / 2.5–3.5 h (L4) | Nuevo ciclo nocturno 120M |
| 22 | `22_datos_razonamiento_es.py` | Genera `sft_razonamiento_es_multiturno.jsonl`: matemática verbal y lógica verificadas con `<think>...</think>`, `TRAIN_TASKS` Python sin fuga y diálogos multi-turno en español (`--creator_name`, `--hf_mix` opcional). | Ninguna (`datasets` opcional solo con `--hf_mix`) | `<work_dir>/data/sft_razonamiento_es_multiturno.jsonl` | < 1 min (`2–4 min` con `--hf_mix`) | Antes de `millm_studio reason --data ...` o vía receta 23 |
| 23 | `23_pipeline_razonamiento_es_150m.py` | Pipeline completo con tope estricto **<= 150M** (`148.7M` params por defecto: `hidden=896`, `16` capas, `14/2` GQA, `ffn=2432`, `seq=1024`, `bf16` + `--grad_checkpoint`): `data → pretrain → sft → reason → export-gguf`. | `22_datos_razonamiento_es.py` + repo `millm_studio` | `millm_es_150m_reason_fp16.pt` + `.gguf` (`q8_0`) | 1.5–2 h (A100) / 4–5 h (L4) por tramo | Corrida integral español + razonamiento <= 150M |
| 24 | `24_ablacion_vocab_y_baseline.py` | Ablación en 2 partes: (1) línea base `AdamW` sin QK-Norm/z-Loss vs `Muon+QK-Norm+z-Loss` con `eval --mode numpy --val_bin`, y (2) comparación justa de vocabularios (`--compare_vocabs 8192 12288 16384`) sobre los mismos bytes held-out (`val_bpb`). | `data/pretrain_tokens.bin`, `tokenizer.json` y split held-out (`val_tokens.bin` / `val_heldout.txt`) de 02 | `millm_abl_adamw_base/`, `millm_abl_muon_qknorm/`, `millm_abl_vocab_<V>/` y `reportes/eval_abl_*.json` | 15–25 min por corrida | Para medir aporte real de Muon+QK-Norm y calibrar vocabulario por `val_bpb` |

## Orden recomendado 1 → 24

1. **Preparación**: `01` → `02` → `03` → `17` (smoke test opcional pero recomendado antes de entrenar en serio).
2. **Base**: `05` (2.500 pasos) → `06` (opcional, hasta 5.000 de 7.500). Descargá el export de 2.500 antes de `06` si lo querés conservar: `06` reescribe `out/millm_pretrain_fp16.pt`.
3. **Curaduría de código**: `04` (requiere `sft_chat.jsonl` de 02, extras de 03 y el pretrain de 05/06).
4. **Rama chat**: `07` (SFT chat ES).
5. **Especialista código 1**: `08` sobre `/content/millm_code`.
6. **Especialista código 2**: `09` (SFT problemas) → `10` (GRPO con verificador) sobre `/content/millm_code_grpo`.
7. **Razonamiento**: `11` (corto) y/o `12` (largo) sobre `/content/millm_reason`, partiendo del chat SFT.
8. **Ablaciones** (en cualquier momento tras `02`): `13` → `14`, `15` y `24` (línea base AdamW vs Muon+QK-Norm y vocabularios por `val_bpb`); evaluar con `16` o `eval --mode numpy`.
9. **Evaluación**: `16` con perfiles `general`, `codigo` y `razonamiento`.
10. **Fusión (en la PC)**: descargar los checkpoints y correr `18`, `19` y `20`; comparar con `16`.

### Mapa de fusión (Branch-Train-Merge)

```
base  (/content/mi_llm/out/millm_pretrain_fp16.pt)
 ├─ chat   (/content/mi_llm/out/millm_sft_fp16.pt)              <- 07
 │    └─ reason_corto (/content/millm_reason/out/millm_reason_corto_fp16.pt)  <- 11
 │    └─ reason_largo (/content/millm_reason/out/millm_reason_largo_fp16.pt)  <- 12  (= "reason" en 18-20)
 ├─ code1  (/content/millm_code/out/millm_sft_fp16.pt)          <- 08 (Python/JS/HTML)
 ├─ code2  (/content/millm_code_grpo/out/millm_grpo_fp16.pt)    <- 09 + 10 (problemas + GRPO)
 └─ ablaciones (/content/millm_abl_*/out/millm_pretrain_fp16.pt) <- 13, 14, 15 (solo eval, no a la fusión final)
```

Nombres planos sugeridos al descargar los `.pt` a la PC (los tokens de `18`/`19`/`20` los resuelven contra `--work_dir`):

| Token | Nombre local |
|-------|--------------|
| `base` | `millm_pretrain_fp16.pt` |
| `chat` | `millm_sft_fp16.pt` |
| `code1` | `millm_code_sft_fp16.pt` |
| `code2` | `millm_code_grpo_fp16.pt` |
| `reason` / `reason_largo` | `millm_reason_largo_fp16.pt` |
| `reason_corto` | `millm_reason_corto_fp16.pt` |

## Subir y ejecutar en Colab

`colab_runner` (`millm_studio/colab_runner.py`) es un **módulo de funciones** (`exec_streaming`, `exec_code`, `download_chunked`, `reassemble_chunks`, `status`, `stop_session`), no un subcomando de la CLI: se invoca con `python -m millm_studio.colab_runner` solo como módulo Python (no tiene parser de argumentos) y se usa desde Python o indirectamente vía `python -m millm_studio benchmark --mode colab --session <sesión>` y los subcomandos `colab-status --session <sesión>` / `colab-stop --session <sesión>`. Los scripts de esta carpeta no llaman a `colab_runner`: se suben y ejecutan con el CLI externo `colab` (google-colab-cli), o se corren directo en la celda de Colab.

```powershell
# En la PC (PowerShell). <sesion> = nombre de la sesión, por ejemplo millm-pro
$colab = "<ruta-al-colab.exe>"   # o el comando colab si está en PATH

# Subir paquete y scripts (rutas genéricas)
& $colab upload .\millm_studio content/millm_studio -s <sesion>
& $colab upload .\training_scripts content/training_scripts -s <sesion>

# Ejecutar una receta en la sesión (los scripts toleran -f kernel.json)
"import runpy, sys; sys.argv = ['script', '--work_dir', '/content/mi_llm']; runpy.run_path('/content/training_scripts/02_datos_base_es.py', run_name='__main__')" | & $colab exec -s <sesion> --timeout 0

# Dry-run remoto antes de lanzar
"import runpy, sys; sys.argv = ['script', '--dry_run']; runpy.run_path('/content/training_scripts/05_pretrain_base_53m.py', run_name='__main__')" | & $colab exec -s <sesion> --timeout 0

# Descargar artefactos por fragmentos (helper del repo)
python -m millm_studio colab-status --session <sesion>
python -c "from millm_studio.colab_runner import download_chunked; download_chunked('<sesion>', 'content/mi_llm/out/millm_pretrain_fp16.pt', r'C:\ruta\millm_pretrain_fp16.pt', num_parts=3)"
```

Alternativa más simple: en una celda de Colab, subir `millm_studio/` y `training_scripts/` a `/content` y ejecutar:

```bash
!cd /content && python3 training_scripts/02_datos_base_es.py --work_dir /content/mi_llm --dry_run
!cd /content && python3 training_scripts/05_pretrain_base_53m.py --work_dir /content/mi_llm
```

Notas de Colab:
- `colab exec` no soporta `-c`: mandá el código Python por `stdin` como en el ejemplo.
- Subí los `.py` en UTF-8.
- Si el runner no encuentra `colab.exe`, definí `COLAB_EXE=<ruta>` (lo usa `colab_runner.find_colab_exe`).
- Si descargás un `.md` desde Colab y se abre como notebook, renombralo a `.txt` o `.md`.

## Fusión y evaluación (ejemplos en la PC)

Los scripts `18`, `19` y `20` son **locales**: funcionan con Python + NumPy (sin torch/GPU); `merge_models.py` hace fallback a NumPy. Podés correrlos también en Colab pasando `--work_dir /content` y rutas/planos, pero lo habitual es descargar los `.pt` y fusionar en la PC.

```powershell
# 18 - linear ponderada (default: chat 0.40, code1 0.25, code2 0.20, reason 0.15)
python training_scripts\18_merge_linear.py --work_dir .\modelos_locales
# Equivalente directo con la CLI:
python -m millm_studio merge --method linear --ckpts millm_sft_fp16.pt millm_code_sft_fp16.pt millm_code_grpo_fp16.pt millm_reason_largo_fp16.pt --weights 0.40 0.25 0.20 0.15 --out millm_final_linear_fp16.pt --chunk_mb 45

# 19 - slerp entre 2 ramas (default chat + code1, t=0.45)
python training_scripts\19_merge_slerp.py --work_dir .\modelos_locales
python -m millm_studio merge --method slerp --ckpts millm_sft_fp16.pt millm_code_sft_fp16.pt --t 0.45 --out millm_slerp_chat_code_fp16.pt --chunk_mb 45

# 20 - task arithmetic (base + sum scales*(rama - base)); base obligatorio
python training_scripts\20_merge_task_arithmetic.py --work_dir .\modelos_locales
python -m millm_studio merge --method task_arithmetic --base millm_pretrain_fp16.pt --ckpts millm_sft_fp16.pt millm_code_sft_fp16.pt millm_code_grpo_fp16.pt millm_reason_largo_fp16.pt --scales 0.50 0.40 0.40 0.25 --out millm_final_ta_fp16.pt --chunk_mb 45
```

En `task_arithmetic`, `reason_largo` se entrenó desde `chat` SFT: su delta ya incluye parte del cambio de chat (doble conteo intencional). Por eso la escala de chat (0.50) es mayor que la de razón (0.25); ajustalas si notas sobre-ajuste o querés más razonamiento.

### Evaluación comparativa

```powershell
# Perfil general (prompts por defecto de la CLI): 6 ramas
python training_scripts\16_eval_comparativo.py --work_dir /content/mi_llm --perfil general --out_md /content/reportes/eval_general.md

# Perfil codigo y razonamiento
python training_scripts\16_eval_comparativo.py --perfil codigo --out_md /content/reportes/eval_codigo.md
python training_scripts\16_eval_comparativo.py --perfil razonamiento --out_md /content/reportes/eval_razonamiento.md

# Ablaciones: rutas absolutas en --ckpts
python training_scripts\16_eval_comparativo.py --ckpts /content/millm_abl_muon/out/millm_pretrain_fp16.pt /content/millm_abl_adamw/out/millm_pretrain_fp16.pt --out_md /content/reportes/eval_abl_adamw.md

# Equivalente directo con la CLI (eval local)
python -m millm_studio eval --mode local --model_dir C:\ruta\con\tokenizer --ckpts millm_sft_fp16.pt millm_code_sft_fp16.pt --out_md reporte.md --temperature 0.7 --top_p 0.9 --max_new_tokens 160 --repetition_penalty 1.15
```

`eval --mode local` usa `--model_dir` como carpeta del tokenizer (`tokenizer.json`) y resuelve los nombres de `--ckpts` relativos a esa carpeta (o rutas absolutas). `16_eval_comparativo.py` arma `/content/millm_eval` con enlaces/copias de `tokenizer.json` y de cada checkpoint (con etiquetas como `chat_sft.pt`, `code1_sft_codigo.pt`, etc.) para poder evaluarlos todos juntos.

## Otras notas

- **`04_curar_sft_codigo.py`** hace el staging de `/content/millm_code` (symlinks o copias si falla `os.symlink`) y escribe el marcador `data/code_curation.json`; `08` lo exige. `09` hace su propio staging de `/content/millm_code_grpo` usando `sft_codigo_problemas.jsonl` como `data/sft_chat.jsonl`.
- **`reason`** no tiene resume y regenera `data/sft_reasoning.jsonl` en cada corrida. Su base debe ser el **chat SFT** (`/content/mi_llm/out/millm_sft_fp16.pt`), no el pretrain base.
- **`grpo`** no tiene resume; parte siempre de `<work_dir>/out/millm_sft_fp16.pt` y exporta `<work_dir>/out/millm_grpo_fp16.pt`.
- **Staging seguro**: `_common.prepare_specialist_work_dir` nunca escribe a través de symlinks (los JSONL se escriben con `tmp + os.replace`) ni pisa archivos existentes; si `os.symlink` falla (Windows sin privilegios) copia.
- **Evaluar/entrenar**: si te falta el paquete `millm_studio`, los scripts reales abortan con mensaje; en `--dry_run` solo avisan. Definí `MILLM_REPO=/ruta/al/repo` si `training_scripts/` no está dentro del repo.
- **Verificación local** (Windows, PowerShell): `python -B -m py_compile` sobre todos los `.py` de `training_scripts/` y `python -B training_scripts\NN_....py --dry_run` sobre los 24 scripts; ambos deben terminar con código 0.
