# Anatomía de una receta (`training_scripts/NN_nombre.py`)

## Dónde y cómo se nombra

- Carpeta: `training_scripts/`. Nombre `NN_slug_en_snake_case.py` con `NN` de dos
  dígitos; la próxima receta usa el siguiente número libre (hoy `01`–`23` ocupados).
- No renumerar ni pisar recetas existentes. `_common.py` es auxiliar; la tabla de
  recetas vive en el `README.md` de la raíz.
- Cada receta se ejecuta sola: `python training_scripts\NN_slug.py [opciones]` desde
  cualquier cwd (resuelve la raíz por `MILLM_REPO`, ubicación del script o cwd) y
  desde Colab (`/content/training_scripts/...`).

## Contrato del docstring (obligatorio)

El docstring de módulo debe traer, en este orden:

1. `Objetivo:` qué entrena/construye y con qué estrategia.
2. `Base requerida:` archivos/work_dirs previos y recetas que los generan.
3. `Salida:` rutas exactas producidas (`.pt`, `.partN`, JSONL, informe).
4. `Costo aproximado T4:` rango de tiempo o aclaración de que es local/CPU.
5. `Orden recomendado:` `Paso N de M`, antes y después.
6. `Uso:` ejemplo ejecutable con `--dry_run`.

Esto no es decorativo: la tabla de recetas del `README.md` y quien orquesta recetas leen
estas secciones para decidir orden y prerrequisitos.

## Plantilla y esqueleto

La plantilla completa y ejecutable está en `assets/recipe_template.py` (SFT de
especialista con dataset propio, `_common.py`, `--dry_run`, `--fresh`, `--chunk_mb`,
`report_artifact`). Para arrancar:

```powershell
python -B .agents\skills\millm-training-recipes\scripts\new_training_recipe.py mi_receta --repo .
```

El script elige el siguiente `NN`, crea `training_scripts/NN_mi_receta.py`, compila,
corre `--dry_run` y devuelve el resultado. Nunca sobrescribe un archivo existente.

Patrón mínimo de una receta que llama a la CLI:

```python
common.utf8_stdout()
parser = common.make_parser("NN - Descripcion corta.")
parser.add_argument("--work_dir", default="/content/mi_llm")
parser.add_argument("--chunk_mb", type=int, default=45)
common.add_dry_run(parser)
args, _ = parser.parse_known_args()      # tolera -f kernel.json de Colab

common.print_header("NN - Descripcion corta")
common.check_repo(args.dry_run)
if args.chunk_mb < 0:
    common.fail("--chunk_mb debe ser >= 0.")
common.require_paths([...], args.dry_run, hint="Corre 02 primero.")
common.run_millm(["sft", "--work_dir", work_dir, ..., "--chunk_mb", str(args.chunk_mb)], args.dry_run)
if not args.dry_run:
    common.report_artifact(out_path, "millm_sft_fp16.pt")
return 0
```

## API de `_common.py`

| Función / constante | Qué hace | Cuándo usarla |
|---|---|---|
| `make_parser(desc)` | `ArgumentParser` con ayuda legible | Siempre |
| `add_dry_run(parser)` | Agrega `--dry_run` | Siempre |
| `utf8_stdout()` | Fuerza stdout/stderr UTF-8 | Primera línea de `main()` |
| `print_header(title)` | Cabecera `====` | Al inicio |
| `check_repo(dry_run)` | Verifica `millm_studio/cli.py` bajo `REPO_ROOT` | Después de la cabecera |
| `fail(msg, code=2)` | Imprime `ERROR:` y termina con código | Validaciones de argumentos |
| `warn(msg)` | Aviso no fatal | Faltantes tolerables |
| `require_paths(paths, dry_run, hint)` | Aborta si falta un archivo; en dry-run avisa | Prerrequisitos |
| `ensure_dir(path, dry_run)` | Crea carpeta respetando dry-run | Staging manual |
| `run_millm(args, dry_run, extra_env)` | Ejecuta `sys.executable -m millm_studio <args>` con `PYTHONPATH` y cwd del repo | Toda llamada a la CLI |
| `run_cmd(cmd, dry_run, env)` | Ejecuta un comando externo (p. ej. `pip`) | 01 únicamente |
| `link_or_copy(src, dst, dry_run)` | Symlink o copia si falla; nunca pisa | Staging |
| `prepare_specialist_work_dir(work_dir, source, dry_run, link_data, link_pretrain, ...)` | Crea `work_dir` y enlaza `tokenizer.json`, `data/` (opcional) y `out/millm_pretrain_fp16.pt` (opcional) | Especialistas |
| `reset_checkpoint(work_dir, nombre, dry_run)` | Borra `checkpoints/<nombre>` para `--fresh` | `RESUME_PRETRAIN`/`RESUME_SFT` |
| `report_artifact(path, download_name)` | Muestra tamaño y `.partN`; sugiere nombre local | Al final si se exporta `.pt` |
| `resolve_local_ckpt(token, models_dir)` / `resolve_local_ckpts(...)` | Resuelven tokens (`chat`, `code1`, ...) a rutas locales | Recetas de merge/eval |
| `artifact_path(name, work_root)` | Ruta remota de un token (`base`, `chat`, `code1`, `code2`, `reason_*`) | Eval en Colab |
| `write_json` / `write_jsonl` | Escritura atómica (`tmp` + `os.replace`) | Datos generados |
| `count_lines(path)`, `file_size_mb(path)` | Utilidades | Reportes |
| `ARTIFACTS`, `LOCAL_NAMES`, `RESUME_PRETRAIN`, `RESUME_SFT` | Nombres canónicos | No hardcodear rutas de artefactos |

## Convenciones

- **Solo stdlib** en `training_scripts/` (la única excepción es `01`, que consulta
  paquetes instalados sin requerirlos). Nada de numpy/torch en las recetas.
- **ASCII en el código** de las recetas (sin emojis ni acentos en prints/docstrings);
  los README sí llevan tildes. Salida en español, clara.
- **`parse_known_args()`**: tolera `-f kernel.json` que agrega Colab.
- **Validar rangos** (`--chunk_mb >= 0`, `--epochs >= 1`, `--steps >= 1`, `--t` en
  `[0,1]`) antes de lanzar la CLI.
- **`--dry_run` puro**: ningún `os.makedirs`, `open(..., "w")`, `os.remove` ni
  `subprocess` fuera de los helpers que respetan `dry_run`.
- **Idempotencia**: las ablaciones costosas pueden saltear si el `.pt` ya existe
  (anunciándolo); los exports de entrenamiento normal sobrescriben su salida.
- **No pisar la base**: el especialista va a su propio `work_dir` con
  `prepare_specialist_work_dir(..., link_data=False)` si el dataset es propio.
- **Work_dir en Windows vs Colab**: `/content/...` se convierte en `C:\content\...`
  en PowerShell; usá `os.path.abspath` y `os.path.join`, nunca concatenes con `/`.
- **Nunca** `os.chdir` global ni rutas relativas al cwd del usuario.

## Mapa de work_dirs y artefactos (Colab)

| work_dir | Contenido | Recetas |
|---|---|---|
| `/content/mi_llm` | `tokenizer.json`, `data/pretrain_tokens.bin`, `data/sft_chat.jsonl`, `out/millm_pretrain_fp16.pt`, `out/millm_sft_fp16.pt` | 02, 05, 06, 07 |
| `/content/millm_code` | Especialista código 1: `data/sft_chat.jsonl` curado, `data/code_curation.json`, `out/millm_sft_fp16.pt` | 04, 08 |
| `/content/millm_code_grpo` | Especialista código 2: `data/sft_chat.jsonl` (problemas), `out/millm_sft_fp16.pt`, `out/millm_grpo_fp16.pt` | 09, 10 |
| `/content/millm_reason` | `out/millm_reason_corto_fp16.pt`, `out/millm_reason_largo_fp16.pt`, `data/sft_reasoning.jsonl` | 11, 12 |
| `/content/millm_abl_muon`, `_abl_adamw`, `_abl_sin_qknorm`, `_abl_lr/lr_*` | `out/millm_pretrain_fp16.pt` de cada ablación | 13, 14, 15 |
| `/content/millm_smoke` | Exports chicos del pipeline completo + `reporte_smoke.md` | 17 |
| `/content/millm_eval` | `tokenizer.json` + copias/enlaces de checkpoints a evaluar | 16 |
| `/content/reportes/*.md` | Informes de evaluación | 16 |

Datos que se generan: `data/pretrain_tokens.bin` (tokens uint16 del pretrain),
`data/sft_chat.jsonl` y `data/code_sft_extra.jsonl` (pares `{"user","assistant"}`;
03 agrega `source`, `kind`, `lang`), `data/sft_reasoning.jsonl` (lo regenera
`reason`). Los JSONL se escriben siempre en UTF-8 y de forma atómica.

## Hiperparámetros de referencia (verificar flags en `cli-contract.md`)

| Receta | Subcomando | Valores por defecto de las recetas |
|---|---|---|
| 05/06 base 53M | `pretrain` | `--optimizer muon --use_qk_norm 1 --z_loss 1e-4 --vocab_size 16384 --hidden_size 640 --num_layers 10 --target_steps 2500/5000 --total_steps 7500 --batch_size 16 --grad_accum 4 --seq_len 512 --lr 6e-4 --muon_lr 0.02 --min_lr 6e-5 --warmup_steps 200 --save_every 500 --log_every 100` |
| 07/08/09 SFT | `sft` | `--optimizer muon --epochs 2..3 --batch_size 8 --grad_accum 4 --lr 8e-5..1e-4 --muon_lr 0.004..0.005 --max_samples 12000..40000 --target_steps 0 --log_every 50 --save_every 200` |
| 10 GRPO | `grpo` | `--steps 60 --group_size 4 --lr 1e-5 --kl_beta 0.04 --verifier_timeout 10.0` |
| 11/12 R1 | `reason` | `--steps 250/700 --batch_size 4 --grad_accum 4 --lr 5e-5/4e-5 --think_weight 2.0/2.5 --out_name millm_reason_corto_fp16.pt / millm_reason_largo_fp16.pt` |
| 13/14/15 ablaciones | `pretrain` | 800 pasos (400 en barrido LR); `chunk_mb=0` |
| 18/19/20 merge | `merge` | ver `references/fusion-y-eval.md` |

## Errores comunes

| Síntoma | Causa / corrección |
|---|---|
| El validador marca "flag inexistente" | El flag no existe o cambió; correr `<sub> --help` y corregir la receta |
| En dry-run aparece `C:\content\...` | Normal en Windows (`os.path.abspath` de `/content/...`); en Colab es `/content/...` |
| `require_paths` avisa faltantes solo en dry-run | Correcto: en ejecución real aborta con código 2 |
| El especialista pisa datos de la base | Usar `link_data=False` / work_dir propio y nunca escribir sobre symlinks (usar `write_jsonl` atómico) |
| `reason` falla por checkpoint base | `reason` parte del **chat SFT** (`out/millm_sft_fp16.pt`), no del pretrain |
| `grpo` no encuentra `out/millm_sft_fp16.pt` | Correr 09 (o un SFT equivalente) en el mismo work_dir antes |
| `sft` reanuda sin querer desde otro dataset | `--fresh` borra `checkpoints/sft_resume.pt` |
| `merge` slerp con 3 checkpoints | SLERP exige exactamente 2; usar `linear` o `task_arithmetic` |
| Salida con caracteres raros en PowerShell | El script ya llama `utf8_stdout()`; evitar `Get-Content | Set-Content` (rompe UTF-8) |
