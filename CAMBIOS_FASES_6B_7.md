# Resumen completo — Fases 7 y 6b, `q4_0` y recetas 43–45

Fecha: 2026-12-19 · Repo: `C:\Users\valen\Desktop\MiLLM-Studio` · **Sin commit ni push** (no pedidos).

Este documento resume todo lo implementado en esta iteración para que no haga falta revisar el historial del chat. Se trabajó **solo en Python** (stdlib + NumPy): no se tocó nada de Rust (`crates/`), ni `legacy/`, `model.py`, `train_sft.py`, `train_dpo.py` ni `MiLLM-Web`. El diseño previo quedó en `.archify/architecture-fases-6a-6b-7-20261219/index.html` (la Fase 6a, motor Rust, quedó descartada por la consigna de no avanzar en Rust).

---

## 1. Fase 7 — Data Factory (`millm_studio/data_factory.py`)

Módulo nuevo de 1.274 líneas (stdlib + NumPy) que limpia, deduplica y aumenta pares SFT en español.

### Qué hace

- **Lectura tolerante de JSONL por tipo de fuente:** `--input TIPO:RUTA` repetible (`sft:`, `code:`, `dpo:`, `message:`, `messages:`), más autodetección y set semilla determinista si no hay archivos. Acepta filas `{user, assistant}` (también `prompt`/`response`), `messages` multi-turno (extrae pares user→assistant) y filas DPO.
- **Deduplicación exacta normalizada + cercana (`deduplicate_records`, parámetro `near_dup: bool = True`):**
  - Clave exacta normalizada (minúsculas, sin acentos, espacios colapsados).
  - **MinHash/LSH** sobre shingles de 5 palabras, 128 hashes y 16 bandas × 8 filas; Jaccard estimado con umbral ≈ `0.7` (`_default_jaccard_threshold` / lógica interna).
  - Agrupación por *union-find*; se conserva un representante por prioridad **humana (0) > propia (1) > generada (2)** y, a igual prioridad, el primero en orden de entrada. Los perdedores se reportan como `duplicado_perdedor`.
- **Naturalidad ES (`check_naturality_es` / `filter_naturality_batch`)** con motivos explícitos:
  - `vacio`, `respuesta_corta`, `formato_invalido`
  - `eco_prompt` (la respuesta repite el prompt)
  - `placeholder` (`lorem ipsum`, `<...>`, `TODO`, etc.)
  - `loop_4gramas` (proporción de 4-gramas repetidos > `0.45`)
  - `palabra_dominante` (una misma palabra > `35 %` en respuestas largas)
  - `ancla_repetida` (frase ancla presente en > `2 %` de las respuestas del lote; 46 frases por defecto derivadas de `DEFAULT_CASUAL_ANCHORS_ES` + `DEFAULT_HANDCRAFTED_QA`)
  - `python_invalido` (bloque de código Python que no parsea con `ast.parse`)
  - Todos los umbrales son configurables por CLI.
- **Sintéticos de código solo si `verify_python_solution(...) == 1.0`:** se generan funciones Python y se descartan si no pasan la verificación en subproceso aislado de `train_grpo.py`.
- **Sintéticos de texto en español** con rúbrica determinista (`rubric_check_es`: ignora acentos/mayúsculas y exige todas las palabras clave).
- **Follow-ups multi-turno (`build_followup_candidates`):** a partir de pares aceptados genera conversaciones de seguimiento en `messages` (system + user + assistant + user + assistant), compatibles con `encode_multiturn_sft` (labels `-100` en prompt/prefijos).
- **Determinismo byte a byte** con `--seed` (default `42`).

### Salidas (`--out_dir`, default `<work_dir>/data/factory`)

| Archivo | Contenido |
|---|---|
| `sft_factory_es.jsonl` | Pares SFT limpios (`{user, assistant, source, id}`) |
| `sft_factory_multiturn_es.jsonl` | Conversaciones multi-turno de seguimiento (`messages`, `id`, `source`) |
| `factory_report.json` | Contadores por etapa y motivo de rechazo; **sin texto crudo de las respuestas** |

### CLI

`python -m millm_studio data-factory` — flags: `--work_dir`, `--out_dir`, `--input TIPO:RUTA` (repetible), `--seed`, `--minhash_bands` (16), `--minhash_rows` (8), `--ngram` (5), `--max_anchor_share` (0.02), `--max_loop_ratio` (0.45), `--max_word_share` (0.35), `--with_synthetic`, `--with_followups`. Registrado en `millm_studio/cli.py` y `millm_studio info` ya menciona `q4_0`.

---

## 2. Fase 6b — Datasets propios curados (`millm_studio/feedback_datasets.py`)

Módulo nuevo de 838 líneas, **solo lado consumidor** (no se modificó `MiLLM-Web`). Deja documentado el contrato futuro `--corrections` con filas `{prompt, corrected}` o `{user, assistant}` + `"type": "correccion"`.

### Ingesta y prioridades

- Entradas: `--arena` (JSONL tipo `preferencias_arena_dpo.jsonl`), `--sft` (export SFT curado), `--dpo` (JSONL receta 33), `--messages` (mensajes de recetas 22/26) y `--corrections` (correcciones humanas).
- Lectura tolerante por archivo: JSON roto → `json_invalido`; línea no-dict → `formato_invalido`; líneas vacías se saltan (no cuentan en `rows_in`); campos no-string o faltantes → `formato_invalido`; strings vacíos → `vacio`; en Arena `chosen == rejected` normalizado → `preferencia_invalida`; en correcciones `type` distinto de `correccion` → `tipo_invalido`; Python que no parsea → `python_invalido`.
- **Prioridad:** corrección humana (`0`, source `correccion_humana`) > Arena (`1`, source de la fila o `arena_dpo`) > export SFT/DPO/messages (`2`) > semilla (`3`, source `feedback_seed`).
- **Dedup SFT:** exacto por prompt `user` normalizado + MinHash/LSH (reutiliza `data_factory`). **Dedup DPO:** solo exacto por triple `(prompt, chosen, rejected)` normalizado (`near_dup=False`), para conservar un mismo prompt con pares distintos.
- `_reconcile_source_stats` recalcula `ok` / `dpo_ok` / `sft_ok` después del dedup y atribuye `duplicado_perdedor` por origen.
- **Set semilla determinista** si no hay inputs que pueblen las tres salidas: 6 filas SFT, 3 pares DPO y 3 ejemplos de código (todos con `source="feedback_seed"`).
- El reporte `feedback_report.json` contiene **solo contadores y motivos**: sin rutas ni texto crudo.

### Salidas (`--out_dir`, default `<work_dir>/data/propios`)

| Archivo | Contenido |
|---|---|
| `sft_propio_es.jsonl` | `{user, assistant, source, id}` curados por prioridad y dedup |
| `dpo_propio_es.jsonl` | `{prompt, chosen, rejected, source, winner_model, loser_model, id}` |
| `code_propio_es.jsonl` | Solo filas SFT con al menos un bloque ```` ```python ```` parseable por `ast.parse`; campos `{user, assistant, source, id}` |
| `feedback_report.json` | `version`, `seed`, `sources` (por label), `outputs` (path lógico + filas) y `dedup` global (`clusters`, `dropped`) |

`has_valid_python_block` ignora bloques de otros lenguajes; exige que todos los bloques `python`/`py` presentes parseen.

### CLI

`python -m millm_studio feedback-datasets` — flags: `--work_dir`, `--out_dir`, `--arena`, `--sft`, `--dpo`, `--messages`, `--corrections`, `--seed` (42), `--minhash_bands` (16), `--minhash_rows` (8). Input faltante devuelve código `2` sin crear el directorio de salida.

---

## 3. `q4_0` en `millm_studio/export_gguf.py`

- Constantes: `GGML_TYPE_Q4_0 = 2`, `GGML_TYPE_NAMES[2] = "Q4_0"`, `SUPPORTED_QUANTS = ("f32", "f16", "q8_0", "q4_0")`, `_FILE_TYPE_BY_QUANT["q4_0"] = 2` (`LLAMA_FTYPE_MOSTLY_Q4_0`).
- Tamaño: `(numel // 32) * 18` bytes por cada bloque de 32 elementos; si `numel % 32 != 0` en la última dimensión, `_resolve_ggml_type` hace **fallback a F16** (el archivo mantiene `general.file_type = 2`).
- Bloque de 18 bytes: `d` en float16 little-endian (`d = max|x| / 7`), seguido de 16 bytes `qs`.
- **Layout de nibbles (corregido tras revisión):** en `qs[i]`, el nibble **bajo** (bits 0–3) es el elemento `i` (0–15) y el nibble **alto** (bits 4–7) es el elemento `16 + i` (16–31), con valor `round(x / d) + 8` en `0..15`.
- `tools/verify_gguf_parity.py` no se tocó (sigue soportando `f16`/`q8_0`).

---

## 4. Recetas nuevas (`training_scripts/`)

Las tres siguen el patrón de `_common.py`, aceptan `--work_dir` y `--dry_run` (no ejecutan ni escriben), y los `parse_known_args` de los notebooks.

| Receta | Archivo | Qué orquesta | Notas de verificación |
|---|---|---|---|
| 43 | `43_data_factory_es.py` | `millm_studio data-factory` | Autodetecta `sft_razonamiento_es_multiturno.jsonl`, `curriculum_estrecho_sft.jsonl` y `dpo_preferencias_es.jsonl` en `<work_dir>/data`; si no hay archivos imprime `Sin entradas locales: la factory usara el set semilla determinista.`; acepta `--with_synthetic`, `--with_followups`, `--input`, thresholds. Salida en `<work_dir>/data/factory`. |
| 44 | `44_sft_1epoca_y_dpo_seguimiento.py` | `sft --epochs 1` y luego `dpo` | SFT con `--optimizer muon --epochs 1 --batch_size 8 --grad_accum 4 --lr 1e-4 --muon_lr 5e-3 --max_samples 40000 --chunk_mb 45`; DPO con `--steps 100 --lr 5e-6 --beta 0.1 --batch_size 2 --grad_accum 4 --chunk_mb 45 --data .../dpo_propio_es.jsonl`. Avisa en dry-run si faltan `sft_chat.jsonl`, `tokenizer.json`, `out/millm_pretrain_fp16.pt` o `dpo_propio_es.jsonl`. Entrenamiento real solo en GPU. |
| 45 | `45_datasets_propios_retroalimentacion.py` | `millm_studio feedback-datasets` | Acepta `--arena/--sft/--dpo/--messages/--corrections`; autodetecta en `<work_dir>/data` (imprime `Fuentes autodetectadas: ...`) o usa el set semilla (`Sin fuentes locales: se usara el set semilla determinista.`). Salida en `<work_dir>/data/propios`. |

---

## 5. Tests agregados y actualizados

- **`tests/test_data_factory.py` (nuevo, 18 tests):** dedup exacto normalizado y prioridad, near-dup MinHash/LSH (incluye prefiere humano), naturalidad (vacío, corta, eco, placeholder, loop 4-gramas, palabra dominante, ancla repetida y umbral configurable, formato y Python), sintéticos de código/texto con verificación mockeada, follow-ups + `encode_multiturn_sft` con tokenizer fake, cierre de contadores del reporte sin texto crudo, determinismo byte a byte, CLI real `data-factory` (éxito y error rc=2 por input faltante) y `--dry_run` de recetas 43 y 44 (autodetección y flags), y helper de rúbrica ES.
- **`tests/test_feedback_datasets.py` (nuevo, 11 tests):** prioridad corrección > Arena > export y contadores del reporte sin texto/rutas; validación de esquema Arena y filas malformadas; DPO receta 33 conservando mismo prompt con pares distintos + dedup exacto; `messages` (formato `messages` y `{user, assistant}`) con extracción de pares; correcciones (`prompt/corrected`, `user/assistant/type=correccion`, `tipo_invalido`); `code_propio_es.jsonl` solo con Python parseable y `has_valid_python_block`; set semilla determinista; CLI real idempotente (bytes idénticos al repetir), `--out_dir` default `<work_dir>/data/propios`; input faltante rc=2 sin crear salida; `--dry_run` receta 45 (semilla, autodetección y explícito).
- **`tests/test_roadmap_v13.py` (+3 tests):** export GGUF real `q4_0` (`general.file_type=2`, tensores `Q4_0`, tamaño `(numel//32)*18`, decodificación/dequant acotada contra el original, `d` float16 esperado), fallback F16 cuando la última dimensión no es múltiplo de 32 (con `ffn_down` aún en `Q4_0`), y layout exacto del bloque codificador/validaciones (`_ggml_tensor_nbytes`, `_resolve_ggml_type`, error de quant desconocida y nibble bajo/alto).
- **`tests/test_recipes_25_40.py` (actualizado):** el test de numeración ahora espera **45 recetas** (`01..45`).

**Total suite:** pasó de 114 a **146 tests** (`unittest discover -s tests -v` → `Ran 146 tests in 114.047s`, `OK (skipped=4)`; los 4 skips son tests preexistentes que requieren PyTorch/GPU).

---

## 6. Documentación y contrato CLI

- **`README.md`:**
  - TOC y §7: “45 Recetas”, scripts `01…45`, nueva subsección **§7.7 Data Factory y Datasets Propios Retroalimentados (43–45)** con tabla de entrada/salida/costo, mapa de fusión renombrado `1 → 45` y nota del ciclo `43→44→45`.
  - §2 Opción C: cuantizaciones soportadas `f32/f16/q8_0/q4_0` y fallback F16.
  - §3: `export_gguf.py` ahora lista `q4_0`; nueva fila “Data Factory y Datasets Propios (Fases 6b y 7)” y referencia a tests.
  - §8: Fase 6b marcada implementada en Python (lado consumidor, sin tocar `MiLLM-Web`), motor Rust `Q8_0/Q4_0` sigue pendiente y Fase 7 marcada implementada en Python con entrenamiento GPU pendiente; Fase 8 sigue propuesta.
  - §9: estructura con `training_scripts` 45 recetas, módulos `data_factory`/`feedback_datasets`, 146 tests.
  - §10: aclara que Fases 7/6b usan solo stdlib + NumPy, sin datasets externos nuevos ni licencias adicionales.
- **`.agents/skills/millm-training-recipes/scripts/dump_cli_contract.py`:** `SUBCOMMANDS` ahora incluye `data-factory` y `feedback-datasets` (20 subcomandos).
- **`references/cli-contract.md`:** regenerado (`28586 bytes, 20 subcomandos`).
- **`sync_skill.py`:** sincronizó la skill canónica a las 3 copias globales (2 archivos actualizados en cada una: contrato y script).

---

## 7. Verificación ejecutada (evidencia)

Comandos corridos en `C:\Users\valen\Desktop\MiLLM-Studio` con Python 3.12.10 (`-B`):

| Chequeo | Comando | Resultado |
|---|---|---|
| Compilación | `python -B -m compileall -q millm_studio tests training_scripts tools` | exit `0` |
| Contrato CLI | `python -B .agents\skills\millm-training-recipes\scripts\dump_cli_contract.py --repo . --check` | `OK ... al dia con la CLI real.` |
| Sync skill | `python -B .agents\skills\millm-training-recipes\scripts\sync_skill.py --repo . --check` | `OK: todas las copias estan sincronizadas con la canonica.` |
| Validador recetas | `python -B .agents\skills\millm-training-recipes\scripts\validate_training_scripts.py --repo .` | `scripts=45 comandos_validados=69 flags_revisados=894 sin_comandos_cli=6` · `OK: todos los comandos emitidos usan subcomandos y flags reales de la CLI.` |
| Suite completa | `python -B -m unittest discover -s tests -v` | `Ran 146 tests in 114.047s` · `OK (skipped=4)` |
| Tests GGUF `q4_0` | `python -B -m unittest tests.test_roadmap_v13.TestGGUFExporter -v` | `Ran 4 tests ... OK` (3 nuevos + el existente) |
| `--dry_run` 43 | `python -B training_scripts\43_data_factory_es.py --work_dir <tmp> --dry_run` | exit `0`; comando `data-factory ... --with_synthetic --with_followups` |
| `--dry_run` 44 | `python -B training_scripts\44_sft_1epoca_y_dpo_seguimiento.py --work_dir <tmp> --dry_run` | exit `0`; muestra `sft ... --epochs 1` y `dpo ... --steps 100 --beta 0.1` |
| `--dry_run` 45 | `python -B training_scripts\45_datasets_propios_retroalimentacion.py --work_dir <tmp> --dry_run` | exit `0`; set semilla determinista y comando `feedback-datasets` |
| `--help` CLI nuevo | `python -B -m millm_studio data-factory --help` y `... feedback-datasets --help` | exit `0` en ambos |

Nota: los `--dry_run` se corrieron con un `work_dir` temporal y **no escribieron archivos**. El validador reporta como “sin llamadas a millm_studio” las recetas de datos/diagnóstico ya existentes (`01`, `03`, `04`, `22`, `26`, `33`), sin cambios respecto de antes.

---

## 8. Archivos tocados en el repo

**Modificados:**
- `millm_studio/cli.py` (dispatch de `data-factory` y `feedback-datasets`; `info` menciona `q4_0`)
- `millm_studio/export_gguf.py` (`q4_0`)
- `README.md`
- `.agents/skills/millm-training-recipes/scripts/dump_cli_contract.py`
- `.agents/skills/millm-training-recipes/references/cli-contract.md`
- `tests/test_recipes_25_40.py`
- `tests/test_roadmap_v13.py`

**Nuevos:**
- `millm_studio/data_factory.py`
- `millm_studio/feedback_datasets.py`
- `training_scripts/43_data_factory_es.py`
- `training_scripts/44_sft_1epoca_y_dpo_seguimiento.py`
- `training_scripts/45_datasets_propios_retroalimentacion.py`
- `tests/test_data_factory.py`
- `tests/test_feedback_datasets.py`
- `.archify/architecture-fases-6a-6b-7-20261219/index.html` (diseño previo, no forma parte del código)
- `CAMBIOS_FASES_6B_7.md` (este archivo)

No se modificó nada en `crates/`, `legacy/`, `millm_studio/model.py`, `millm_studio/train_sft.py`, `millm_studio/train_dpo.py` ni `MiLLM-Web`.

---

## 9. Limitaciones y pendientes honestos

1. **Sin Rust:** no se avanzó la Fase 6a ni el motor `Q4_0` en Rust; `crates/` quedó intacto. La cuantización `q4_0` implementada es solo en el exportador Python (`export_gguf.py`).
2. **Entrenamiento real de la receta 44:** no verificable en esta PC (sin `torch`, sin GPU; solo `--dry_run`). SFT 1 época + DPO 100 pasos requieren L4/A100.
3. **Verificación `q4_0` en llama.cpp:** se validó estructura, tamaño, layout de bloque y dequant en tests; `tools/verify_gguf_parity.py` todavía no cubre `q4_0`, así que la paridad real contra llama.cpp de ese formato queda pendiente en un entorno con el binario.
4. **Contrato `--corrections`:** implementado del lado consumidor en `feedback-datasets`; la producción desde `MiLLM-Web` no se tocó (el contrato queda documentado para una integración futura).
5. **Sin git commit/push:** el repo no tiene remote configurado y no se pidió commitear. `git status` muestra los cambios listos para revisar/stagear.
6. **Hilo conductor de datos:** las recetas 43 y 44 esperan archivos en `<work_dir>/data` (por ejemplo `sft_chat.jsonl` o `dpo_propio_es.jsonl`); en local solo se validó su `--dry_run` y la generación/ingesta con archivos chicos de prueba en los tests.
