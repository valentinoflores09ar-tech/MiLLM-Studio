---
name: millm-training-recipes
description: Se usa cuando hay que investigar y crear o modificar recetas o scripts de entrenamiento para MiLLM-Studio (datos, tokenizer, pretrain, SFT, GRPO, razonamiento R1, ablaciones, eval, merge, Colab) o cuando piden buscar técnicas, papers, repos, datasets, APIs o flags reales antes de escribir código de entrenamiento.
---

# Recetas de entrenamiento MiLLM-Studio

## Qué es esta skill

Una receta es un script `NN_nombre.py` en `training_scripts/` que orquesta la CLI
real `python -m millm_studio ...` a través de `_common.py`, declara su base
requerida, su salida, su costo y su orden, y se valida con `--dry_run` sin GPU.

**Regla de oro:** los flags, rutas, datasets y resultados se verifican contra el
repo y fuentes primarias; nunca se inventan. Si algo no se puede comprobar, se dice
explícitamente y la receta no se presenta como terminada.

Los scripts y referencias viven en la carpeta de esta skill. En este repo la copia
canónica es `.agents/skills/millm-training-recipes/`; los comandos de abajo usan
`.agents\skills\millm-training-recipes\scripts\...` desde la raíz del repo (si la
skill se cargó desde una copia global, resolvé la ruta de su carpeta base). En
PowerShell 5.1 no uses `&&`: usá líneas separadas o `;`.

## Flujo obligatorio

### 1. Reconocer el terreno (local primero)

- Correr `python -B -m millm_studio check` y
  `python -B -m millm_studio <subcomando> --help` para cada subcomando que vaya a
  usar la receta.
- Leer `training_scripts/_common.py`, la receta existente más parecida (01–23) y la
  sección "Recetas de entrenamiento" de `README.md`.
- Revisar las secciones de Colab, datasets y flujo de uso de `README.md` si el cambio
  toca datos, Colab o la forma de usar el proyecto.
- Si hay tests (`tests/`), ubicar los que cubren la CLI o el módulo tocado.

### 2. Investigar solo lo que falta (y documentarlo)

Seguir `references/research-playbook.md` cuando haga falta buscar afuera del repo:
técnicas, papers, datasets candidatos, APIs de librerías, comandos de Colab. El
resultado mínimo es una tabla de 3–7 filas
`Pregunta | Hallazgo | Fuente (URL + fecha) | Cómo aplica acá`, o la frase "sin
evidencia encontrada". Todo dataset nuevo exige licencia verificada y entrada en la
sección "Datasets y licencias" de `README.md`; sin licencia no se usa.

### 3. Diseñar la receta antes de codear

Escribir en 6 líneas (y pegarlas en el docstring): objetivo, base requerida, salida
exacta, costo aproximado en T4, orden recomendado (`Paso N de M`) y ejemplo de uso
con `--dry_run`. Si el cambio excede una receta (toca arquitectura, CLI o flujo de
entrenamiento), diseñar primero con `brainstorming`/plan y esperar aprobación.

### 4. Escribir la receta

- Crear con `python -B .agents\skills\millm-training-recipes\scripts\new_training_recipe.py <slug> --repo .`
  o copiar la plantilla `assets/recipe_template.py`. Numeración nueva al final
  (`21_...`); no renumerar ni pisar recetas existentes.
- Usar `_common.py` (solo stdlib): `make_parser`, `add_dry_run`, `parse_known_args`,
  `run_millm`, `require_paths`, `prepare_specialist_work_dir`, `report_artifact`.
- `--dry_run` no escribe en disco ni ejecuta comandos; en dry-run los archivos
  faltantes solo se avisan.
- No pisar la base: los especialistas se preparan en su propio `work_dir` con
  `prepare_specialist_work_dir`; los `.pt` se exportan con `--chunk_mb`.
- Ver `references/recipe-anatomy.md` (API de `_common.py`, work_dirs, convenciones,
  costos, errores comunes) y `references/fusion-y-eval.md` (merge, eval, descargas).

### 5. Verificar con evidencia (obligatorio antes de decir "listo")

```powershell
python -B -m py_compile training_scripts\_common.py training_scripts\01_preparar_entorno.py
python -B training_scripts\<NN>_<slug>.py --dry_run
python -B .agents\skills\millm-training-recipes\scripts\validate_training_scripts.py --repo .
python -B -m unittest discover -s tests
```

El validador corre el `--dry_run` de todas las recetas `NN_*.py`, extrae cada
comando `-m millm_studio` y comprueba subcomando y flags contra el `--help` real
(0 errores). `unittest` se corre siempre que se toque `millm_studio/` o `tests/`.
Si cambió la CLI, regenerar `references/cli-contract.md`:

```powershell
python -B .agents\skills\millm-training-recipes\scripts\dump_cli_contract.py --repo .
```

### 6. Cerrar y entregar

- Actualizar `README.md` (tabla de recetas, orden recomendado, mapa de fusión y flujo
  visible) si cambió algo de eso.
- Si sumaste datos: la sección "Datasets y licencias" de `README.md` con licencia,
  fuente y fecha.
- Si editaste esta skill, sincronizarla con
  `python -B .agents\skills\millm-training-recipes\scripts\sync_skill.py --repo .`
  (`--check` detecta diferencias).
- Entregar: comando exacto, qué produce, cuánto tarda y la salida real de las
  verificaciones. No alcanza con "debería andar".

## Referencias y scripts

| Archivo | Cuándo abrirlo |
|---|---|
| [references/cli-contract.md](./references/cli-contract.md) | Antes de escribir flags; generado desde `--help` real. |
| [references/research-playbook.md](./references/research-playbook.md) | Cuando haya que investigar afuera: fuentes, licencias, herramientas por harness, costos. |
| [references/recipe-anatomy.md](./references/recipe-anatomy.md) | Al escribir o revisar una receta: plantilla, `_common.py`, work_dirs, convenciones. |
| [references/fusion-y-eval.md](./references/fusion-y-eval.md) | Para `merge` (linear/slerp/task_arithmetic), `eval`, descarga por partes y smoke test. |
| [assets/recipe_template.py](./assets/recipe_template.py) | Plantilla completa de receta (la usa `new_training_recipe.py`). |
| [scripts/new_training_recipe.py](./scripts/new_training_recipe.py) | Arrancar una receta nueva `NN_...` que ya compila y pasa `--dry_run`. |
| [scripts/validate_training_scripts.py](./scripts/validate_training_scripts.py) | Verificación obligatoria de todas las recetas contra el `--help` real. |
| [scripts/dump_cli_contract.py](./scripts/dump_cli_contract.py) | Regenerar `references/cli-contract.md` si cambió la CLI (`--check` para comparar). |
| [scripts/sync_skill.py](./scripts/sync_skill.py) | Sincronizar la skill en OpenCode/Antigravity (`--check` para drift). |

## Señales de alerta (parar y verificar)

- "El flag se llama seguro `--...`" → correr `<subcomando> --help`; el validador lo
  comprueba igual.
- "Lo pruebo directo en Colab" → primero `py_compile`, `--dry_run` y validador;
  después el smoke test (receta 17) antes de gastar horas de T4.
- "Este repo/dataset está bueno, lo agrego" → licencia verificada y registrada; sin
  licencia no entra; nunca inventar URLs, estrellas, versiones ni benchmarks.
- "El dry-run es opcional" o "el README lo actualizo después" → sin evidencia ni
  documentación la tarea no está terminada.
- "`reason` parte del pretrain" o "`merge` slerp acepta N modelos" → falso; ver
  `references/fusion-y-eval.md`.
- "Aflojo el verificador de GRPO para que pase más" → no; allowlist AST y
  subproceso aislado son requisitos de seguridad.

## Criterio de terminado

- [ ] Receta con docstring completo (objetivo, base, salida, costo, orden, uso).
- [ ] `py_compile` OK y `--dry_run` exit 0.
- [ ] `validate_training_scripts.py` sin errores.
- [ ] README/índice actualizado; licencias si hay datos nuevos.
- [ ] Evidencia real mostrada (salidas de los comandos, no afirmaciones).

## Distribución de la skill

Copia canónica: `.agents/skills/millm-training-recipes/` del repo (la descubren
OpenCode y Antigravity en este workspace). `sync_skill.py` la replica en las
carpetas globales de skills de OpenCode y de Antigravity
(`~/.gemini/config/skills/`) y en `~/.agents/skills/` para tenerla disponible en
cualquier proyecto. Ante drift entre copias, correr `sync_skill.py --check` y
resincronizar desde la canónica.
