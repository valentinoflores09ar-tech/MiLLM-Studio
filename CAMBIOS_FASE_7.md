# Cierre Fase 7 — Data Factory y cadena 6b → 7 → SFT/DPO

Fecha: 2026-12-19 · Repo: `C:\Users\valen\Desktop\MiLLM-Studio` · **Sin commit ni push** (no pedidos).

Este documento registra el cierre de la Fase 7 (Data Factory) y de la cadena de datos propios
`45 → 43 → 44` para PC y Google Colab. Se tocó únicamente lo permitido para esta tarea; no se
modificaron `README.md`, `crates/**`, `millm_studio/model.py`, `train_pretrain.py`,
`numpy_engine.py`, `export_gguf.py`, `chat_cli.py`, `training_scripts/_common.py`, `41*`, `42*`,
`millm_studio/cli.py`, `web_ui.py`, `tui_dashboard.py`, `.agents/**`, `pyproject.toml` ni
`C:\Users\valen\Desktop\MiLLM-Web\**`.

---

## 1. Diagnóstico inicial

1. **`44_sft_1epoca_y_dpo_seguimiento.py` no incorporaba lo producido por 43 y 45:**
   - `train_sft.py` (prohibido editar) lee siempre `<work_dir>/data/sft_chat.jsonl`; la receta 44
     solo verificaba ese archivo y `data/propios/dpo_propio_es.jsonl`.
   - Las salidas de 43 (`data/factory/sft_factory_es.jsonl`,
     `data/factory/sft_factory_multiturn_es.jsonl`) y de 45 (`data/propios/sft_propio_es.jsonl`)
     quedaban fuera del SFT salvo copia manual.
2. **`43_data_factory_es.py` autodetectaba solo 3 archivos previos**
   (`sft_razonamiento_es_multiturno.jsonl`, `curriculum_estrecho_sft.jsonl`,
   `dpo_preferencias_es.jsonl`): no veía los exports de MiLLM-Web
   (`preferencias_arena_dpo.jsonl`, `sft_curado_es.jsonl`) ni las salidas de 45.
3. **`45_datasets_propios_retroalimentacion.py` limitaba `--messages` al primer archivo** en
   autodetección (`seen_messages`), y `feedback-datasets` aceptaba `--messages` una sola vez.
4. **BOM UTF-8 en JSONL:** `feedback_datasets._read_jsonl` y `data_factory._read_jsonl_input`
   abrían con `encoding="utf-8"`. Un archivo exportado con BOM (`utf-8-sig`, típico de Windows)
   hacía fallar la primera línea como `json_invalido` y se perdía la primera fila.
5. **Contrato real de MiLLM-Web confirmado contra `MiLLM-Web/app.js` (solo lectura):**
   - `preferencias_arena_dpo.jsonl` (export DPO, `serializeDpoRecord`):
     `{prompt, chosen, rejected, winner_model, loser_model, source:"millm-arena-es", created_at}`.
   - `sft_curado_es.jsonl` (export SFT): solo `{user, assistant}` de votos con `prompt` y
     `chosen` no vacíos.
   - Claves de `localStorage`: `millm_web_votes_v1`, `millm_web_threads_v1`,
     `millm_web_elo_matches_v1`. No existen exports de hilos de chat, de matches Elo ni de
     correcciones.
6. **Notebook sin sección de datos propios:** `notebooks/MiLLM_Studio_Colab.ipynb` (16 celdas,
   secciones 1–7) no ejecutaba 45/43/44 ni figuraban en el índice.
7. **Cobertura de tests:** no había tests del contrato real de exports MiLLM-Web, de BOM UTF-8,
   de la cadena 45→43→44 ni de la nueva sección del notebook.
8. **`colab_runner.py`:** no requería cambios para esta iteración; no se tocó.

---

## 2. Qué se implementó

### `millm_studio/feedback_datasets.py`

- Lectura JSONL con `encoding="utf-8-sig"` (tolera BOM y archivos UTF-8 normales).
- `build_feedback_datasets(messages=...)` acepta una ruta (`str`/`PathLike`) o una secuencia de
  rutas mediante `_as_path_list`; el CLI `feedback-datasets` ahora tiene `--messages` repetible
  (`action="append"`, `default=[]`), retrocompatible con el uso de una sola ruta.
- Sin cambios en el esquema de salida ni en el reporte (sigue sin texto crudo ni rutas).

### `millm_studio/data_factory.py`

- `_read_jsonl_input` con `encoding="utf-8-sig"` para aceptar exports con BOM.

### `training_scripts/43_data_factory_es.py`

- `AUTO_INPUTS` ampliado (sin autodetectar `data/factory/**`, para evitar recursión):
  - `dpo:preferencias_arena_dpo.jsonl`
  - `sft:sft_curado_es.jsonl`
  - `sft:propios/sft_propio_es.jsonl`
  - `dpo:propios/dpo_propio_es.jsonl`
  - más los 3 archivos previos.
- Docstring actualizado.

### `training_scripts/45_datasets_propios_retroalimentacion.py`

- `--messages` repetible; en autodetección se pasan ambos archivos de mensajes
  (`sft_razonamiento_es_multiturno.jsonl` y `curriculum_estrecho_sft.jsonl`).
- `--arena`, `--sft`, `--dpo`, `--corrections` y múltiples `--messages` explícitos se reenvían
  en orden a `feedback-datasets`.
- Docstring actualizado.

### `training_scripts/44_sft_1epoca_y_dpo_seguimiento.py`

- Nueva función `merge_sft_dataset(work_dir, extra_paths, dry_run=False)`:
  - Fusiona `<work_dir>/data/sft_chat.jsonl` con extras SFT (un turno `user/assistant` o
    multi-turno `messages`), deduplicando por contenido normalizado (sin distinguir
    mayúsculas/espacios; los multi-turno se comparan por secuencia de roles y textos).
  - Respaldo único del original en `<work_dir>/data/sft_chat.base.jsonl`; si se repite la fusión,
    parte siempre del respaldo (no compone sobre la fusión anterior).
  - Escritura atómica (`.tmp` + `os.replace`), filas inválidas descartadas y contadas.
  - En `--dry_run` solo informa qué fusionaría; **no escribe ni crea el respaldo**.
- Autodetección de extras (`AUTO_SFT_EXTRAS`) en `data/factory/sft_factory_es.jsonl`,
  `data/factory/sft_factory_multiturn_es.jsonl` y `data/propios/sft_propio_es.jsonl`.
- Flags nuevos:
  - `--extra_sft RUTA` (repetible): reemplaza la autodetección de 43/45.
  - `--no_merge`: usa `data/sft_chat.jsonl` tal cual; no se puede combinar con `--extra_sft`.
- Se mantienen intactos los flags previos y el orden SFT (`--epochs 1`, optimizador `muon`) →
  DPO de seguimiento (`--dpo_data` o `data/propios/dpo_propio_es.jsonl`; `--use_builtin`).

### `notebooks/MiLLM_Studio_Colab.ipynb`

- Índice de la celda introductoria actualizado con el ítem 8.
- Nueva sección 8 (`sec8-datos-propios-factory-md` y `sec8-datos-propios-factory-code`,
  total 18 celdas, ids únicos, JSON válido):
  - `RUN_FASE7 = False  #@param {type:"boolean"}`: por defecto ejecuta solo `--dry_run` de las
    tres recetas (no escribe archivos ni requiere GPU).
  - Con `RUN_FASE7 = True` ejecuta en orden `45 → 43 → 44` con `--work_dir` tomado de
    `ACTIVE_WORK_DIR` (o `/content/mi_llm` por defecto) y muestra un resumen de
    `data/propios/feedback_report.json` y `data/factory/factory_report.json`.
  - Metadata, formato JSON indentado a 2 espacios y celdas 1–7 preservados.

### Tests nuevos

- `tests/test_phase7_feedback_contract.py` (5 tests):
  - Contrato exacto de ambos exports MiLLM-Web en `build_feedback_datasets` (claves de salida,
    prioridades, DPO con `winner_model`/`loser_model`, sin `created_at`, reporte sin texto/rutas).
  - Receta 45 real con exports guardados con BOM (`utf-8-sig`) y flags explícitos.
  - BOM UTF-8 en `data-factory` sin perder filas ni cambiar el resultado.
  - `--corrections` por autodetección y flag explícito (prioridad humana, `tipo_invalido`).
  - `--messages` repetible en build, CLI, autodetección de 45 y `--dry_run` de 45.
- `tests/test_phase7_chain_43_45_44.py` (4 tests):
  - Cadena real `45` → `43` → `44 --dry_run` con exports BOM: salidas de 43/45, autodetección
    de 4 entradas en 43, 3 extras en 44 y snapshot (hash/tamaño/mtime) sin cambios tras 44.
  - `merge_sft_dataset`: dedup, respaldo único, idempotencia entre fusiones, dry-run y
    multi-turno preservado.
  - `--extra_sft`, `--no_merge` y error al combinarlos en 44.
- `tests/test_phase7_notebook.py` (4 tests):
  - Estructura JSON, ids únicos, celdas compilables, contratos previos del notebook.
  - Contenido y orden de la sección 8.
  - Ejecución simulada (mock de `subprocess.run`) con `RUN_FASE7=False` (3 comandos en orden
    45/43/44 con `--dry_run`) y `RUN_FASE7=True` (sin `--dry_run`, lee reportes y resume; no
    falla si los reportes no existen).

---

## 3. Archivos tocados / creados en esta iteración

| Archivo | Acción |
|---|---|
| `millm_studio/feedback_datasets.py` | modificado (BOM + `--messages` repetible) |
| `millm_studio/data_factory.py` | modificado (BOM) |
| `training_scripts/43_data_factory_es.py` | modificado (autodetección ampliada + docstring) |
| `training_scripts/44_sft_1epoca_y_dpo_seguimiento.py` | reescrito (fusión/respaldo y flags nuevos) |
| `training_scripts/45_datasets_propios_retroalimentacion.py` | modificado (`--messages` repetible + autodetección de ambos) |
| `notebooks/MiLLM_Studio_Colab.ipynb` | modificado (sección 8 + índice) |
| `tests/test_phase7_feedback_contract.py` | creado |
| `tests/test_phase7_chain_43_45_44.py` | creado |
| `tests/test_phase7_notebook.py` | creado |
| `CAMBIOS_FASE_7.md` | creado |

No se modificaron tests existentes. Se preservaron `tmp_smoke_factory/` y
`tmp_smoke_feedback/`.

---

## 4. Checks reales ejecutados

Todos desde `C:\Users\valen\Desktop\MiLLM-Studio` con `python -B`:

| Comando | Resultado real |
|---|---|
| `python -B -m compileall -q millm_studio tests training_scripts` | RC 0 (sin salida) |
| `python -B -c "import json; nb=json.load(open('notebooks/MiLLM_Studio_Colab.ipynb', encoding='utf-8')); ..."` | `notebook_json_ok cells=18 unique_ids=True` |
| `python -B .agents\skills\millm-training-recipes\scripts\dump_cli_contract.py --repo . --check` | `OK: ...cli-contract.md esta al dia con la CLI real.` (RC 0) |
| `python -B -m unittest tests.test_phase7_feedback_contract tests.test_phase7_chain_43_45_44 tests.test_phase7_notebook` | `Ran 13 tests in 24.927s` · `OK` (RC 0) |
| `python -B -m unittest tests.test_data_factory tests.test_feedback_datasets tests.test_recipes_25_40 tests.test_roadmap_v13 tests.test_phase1_v14 tests.test_phase7_feedback_contract tests.test_phase7_chain_43_45_44 tests.test_phase7_notebook` | `Ran 78 tests in 73.937s` · `OK` (RC 0) |

Notas:

- Antes de los cambios, el baseline de `test_data_factory`, `test_feedback_datasets`,
  `test_recipes_25_40` y `test_roadmap_v13` era `Ran 51 tests in 52.924s`, `OK`; siguen verdes
  dentro de los 78 tests finales, junto con `test_phase1_v14` (contrato del notebook) y los 13
  tests nuevos.
- El contrato de CLI que referencia la skill (`references/cli-contract.md`) sigue sincronizado
  tras hacer repetible `--messages`.
- La validación de MiLLM-Web se hizo con fixtures que replican exactamente el esquema de
  `MiLLM-Web/app.js` (incluyendo BOM UTF-8) y se verificó la cadena completa 45 → 43 → 44 en
  modo `--dry_run` sin escrituras.

---

## 5. Pendientes honestos (requieren GPU/Colab o están fuera de alcance)

1. **Entrenamiento real de 44 (SFT 1 época + DPO):** en esta PC no hay `torch` ni GPU; solo se
   ejecutó y validó `--dry_run`. La ejecución real con `RUN_FASE7 = True` queda para Google Colab
   con GPU (T4/L4/A100), que además necesita `tokenizer.json`, `data/sft_chat.jsonl` y
   `out/millm_pretrain_fp16.pt` de las secciones 3/5 del notebook.
2. **Ejecución real del notebook en Colab:** aquí solo se validó JSON/estructura y se simuló la
   ejecución de la sección 8 con `subprocess.run` mockeado; no se corrió el notebook completo en
   Colab ni se midió tiempo/VRAM.
3. **Export de correcciones en MiLLM-Web:** todavía no existe; `--corrections` ya soporta el
   contrato futuro `{prompt, corrected}` o `{user, assistant, type:"correccion"}`. Tampoco hay
   export de hilos de chat ni de matches Elo (solo votos se exportan).
4. **Costo del merge en 44:** en una corrida real, la fusión reescribe
   `<work_dir>/data/sft_chat.jsonl` (después de respaldar el original en
   `data/sft_chat.base.jsonl`, una sola vez). Quien quiera conservar el archivo original sin
   cambios debe usar `--no_merge`. No se hizo copia con fecha por archivo para no acumular
   duplicados en `data/`.
5. **Dedup DPO:** en `feedback-datasets` el dedup DPO es exacto por triple normalizado
   (`prompt`, `chosen`, `rejected`); no se aplica MinHash/LSH a DPO (decisión intencional para
   conservar preferencias distintas del mismo prompt).
6. **`.agents/skills/.../cli-contract.md` y `README.md`:** ya estaban modificados por otros
   agentes/etapas; no se editaron en esta tarea. `--check` del contrato CLI pasó.

### Sugerencias para `README.md` (no editado)

- Documentar la secuencia recomendada `45 → 43 → 44` y las salidas
  `data/propios/{sft,dpo,code}_propio_es.jsonl`, `data/factory/sft_factory_es.jsonl`,
  `sft_factory_multiturn_es.jsonl` y los reportes.
- Explicar los flags nuevos de 44: `--extra_sft` (repetible) y `--no_merge`, y el respaldo único
  `data/sft_chat.base.jsonl`.
- Listar el contrato de exports de MiLLM-Web (nombres de archivo, campos, carpeta
  `<work_dir>/data/`) y aclarar que se aceptan JSONL con BOM UTF-8.
- Mencionar la sección 8 del notebook Colab (`RUN_FASE7`) y que el entrenamiento real requiere
  GPU mientras que `--dry_run` funciona en CPU.
