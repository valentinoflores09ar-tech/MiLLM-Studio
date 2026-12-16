# MiLLM-Studio

Entorno completo, limpio y modular construido **100 % desde cero en PyTorch puro** para crear, pre-entrenar, afinar (SFT completo o **LoRA**), alinear preferencias (**DPO** y **GRPO**), fusionar especialistas (**Linear / SLERP / Task Arithmetic / TIES / DARE-TIES**), exportar a **GGUF v3** y chatear en terminal o navegador con tu propio modelo de lenguaje en **español y programación** (`MiLLM-ES`), orquestando el entrenamiento pesado de forma remota en **Google Colab** para no cargar una PC de 4 GB de RAM.

---

## Mejoras principales incluidas desde cero

1. **Tokenizador Byte-Level BPE propio (`16.384` tokens):** entrenado específicamente sobre español y código (sin desperdiciar el 80 % del vocabulario en caracteres chinos como el tokenizador original de MiniMind).
2. **Arquitectura `MiLLM` v2/v3 (`millm_studio/model.py`):** Decoder Transformer con RoPE (y escalado de contexto largo `rope_scaling_factor`), Grouped-Query Attention (GQA), SwiGLU, RMSNorm, **QK-Norm** (normaliza `Q` y `K` para evitar picos de `loss`), **z-Loss** (estabilidad numérica en `float16`), soporte AMP `bf16`/`fp16` (`--dtype`), `--compile` (`torch.compile`), `--init_from` y caché KV para generación rápida. Compatible también con checkpoints v1 (`use_qk_norm=False`).
3. **Optimizador híbrido `Muon + AdamW` (`millm_studio/muon.py`):** aplica actualizaciones ortogonalizadas con iteraciones Newton-Schulz (`Muon`) a las matrices 2D de las capas ocultas y `AdamW` a embeddings y normas para converger más rápido con el mismo presupuesto de GPU.
4. **Pre-entrenamiento empaquetado sin desperdicio (`uint16` memmap):** empaqueta millones de tokens en un archivo binario compacto para entrenar sobre el 100 % de los tokens sin relleno (`padding`) desperdiciado.
5. **Auto-práctica con tests reales de Python (`GRPO`, `millm_studio/train_grpo.py` + `grpo_tasks.py`):** banco de **40 tareas en español** (4 niveles de dificultad, 32 entrenamiento + 8 evaluación). El modelo genera múltiples soluciones; el verificador valida el código generado con **AST** (solo imports de una allowlist, sin dunders ni atributos peligrosos), lo ejecuta en un subproceso aislado con `builtins` restringidos y timeout configurable (`--verifier_timeout`, default `10.0` s), y lee el resultado de un archivo temporal privado (no confía en `stdout` ni en marcadores imprimibles). La recompensa es la fracción de tests pasados (`0.0` si no pasa ninguno, sin base artificial).
6. **Razonamiento visible e inspector (`millm_studio/reasoning.py` + `train_reasoning.py`):** parseo de bloques `<think>...</think>` (`/pensar`), inspector en vivo de probabilidades top-3 por token (`/debug`) y entrenador estilo R1 (`python -m millm_studio reason`).
7. **Branch-Train-Merge (`millm_studio/merge_models.py`):** entrena especialistas independientes y fúsionalos con Linear Soup, SLERP, Task Arithmetic, **TIES** o **DARE-TIES** (`--density`, `--drop_rate`, `--seed`) sin explosión de VRAM (ruta PyTorch y ruta offline NumPy).
8. **Motor offline en NumPy puro (`millm_studio/numpy_engine.py`) y Exportador GGUF v3 (`millm_studio/export_gguf.py`):** carga checkpoints `.pt` de forma segura (sin PyTorch ni Colab) con unpickler restringido, **límites anti zip-bomb y validación de tensores**, y ejecuta en CPU en `fp32` (~244 MB RAM) o `int8` (~92 MB RAM) en PCs de 4 GB. `export-gguf` exporta checkpoints + `tokenizer.json` a **GGUF v3** (`f32`, `f16`, `q8_0`) mapeando `llama` (`use_qk_norm=False`) y `qwen3` (`use_qk_norm=True`). El resto del paquete carga checkpoints con `torch.load(..., weights_only=True)` (`model.py`, `lora.py`, `merge_models.py`, `train_pretrain.py`, `train_sft.py`, `train_dpo.py` y el script Colab embebido de `chat_cli.py`).
9. **LoRA liviano (`millm_studio/lora.py`) y Alineación DPO (`millm_studio/train_dpo.py`):** `sft --lora_rank <r>` congela la base, entrena solo adaptadores LoRA, guarda `out/millm_lora_adapter.pt` y fusiona automáticamente antes de exportar `millm_sft_fp16.pt`. `python -m millm_studio dpo` alinea con pares `chosen`/`rejected` (con starter set en español incluido o `--data` JSONL).
10. **Interfaz Web Local estilo `nanochat` (`millm_studio/web_ui.py` / `start_web_ui.bat`):** chat en `127.0.0.1:7860` con selector de modelo, panel `<thinking>` y barras visuales Top-3 por token. Endurecida para uso local: valida `Content-Type: application/json`, `Content-Length` máximo, `Host`/`Origin` locales, rangos de `temperature` (`0.0–1.5`), `top_p` (`(0.0, 1.0]`) y `max_new_tokens` (`1–512`), restringe `ckpt` a nombres de archivo dentro de `model_dir` (sin rutas absolutas) e informa `params_m` real (`0` si no hay modelo cargado).
11. **Benchmark y Dashboard TUI (`millm_studio/benchmark.py` + `tui_dashboard.py`):** compara velocidad (`tok/s`), diversidad (`distinct-2`) y visualiza progreso con sparklines ASCII.
12. **Orquestador Colab mejorado (`millm_studio/colab_runner.py`):** corrige los problemas típicos de `google-colab-cli` (salida en vivo vía `Popen`, `--timeout 0` para entrenamientos largos, descarga y subida por fragmentos (`download_chunked`, `upload_chunked` con reintentos, timeout explícito y verificación SHA-256) reensambladas en streaming para usar <2 MB de RAM local). `exec_streaming` respeta un timeout local (`124` si se excede, `0` = sin límite) y `find_colab_exe()` usa `COLAB_EXE` o el `PATH` (sin rutas de usuario hardcodeadas).
13. **Chat interactivo en terminal (`start_chat.bat` / `chat_cli.py`):** selecciona automáticamente `--mode auto` (offline NumPy o Colab GPU), decodifica tokens en streaming con decoder UTF-8 incremental (no rompe emojis ni acentos) y muestra el bloque `thinking` una sola vez, en streaming. Las rutas se resuelven con `Path.home()` y variables de entorno (`MILLM_MODEL_DIR`, `MILLM_MODEL_DIRS`, `COLAB_EXE`), sin usuario hardcodeado.

---

## Estructura del proyecto

```text
MiLLM-Studio/
├── README.md
├── ROADMAP.md                    # Hoja de ruta v1.3.0 y próximos pasos
├── pyproject.toml                # Empaquetado PEP 621 (dependencia runtime mínima: numpy)
├── .gitignore                    # Excluye .pt, .gguf, .part*, out/, checkpoints/
├── .github/workflows/ci.yml      # CI Ubuntu: compileall, unittest, validate_training_scripts
├── README_COLAB.md               # Guía paso a paso para entrenar en Google Colab Pro
├── RESUMEN_MANANA.md             # Reporte nocturno histórico + guía en español
├── OPCIONES_HERRAMIENTAS.md      # Comparativa real de herramientas + métricas offline
├── ARCHITECTURE_NOTES.md
├── DATASETS_LICENSES.md          # Licencias verificadas de los datasets (perfiles v1 y v2)
├── legacy/                       # Historial no importado (millm_core.py antiguo + README)
├── training_scripts/             # 20 recetas de entrenamiento (ver training_scripts/README.md)
├── start_chat.bat              # Chat terminal automático (offline NumPy o Colab)
├── start_web_ui.bat            # Interfaz web local estilo nanochat en el navegador
├── millm_studio/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                  # CLI unificada: python -m millm_studio <comando>
│   ├── model.py                # Arquitectura MiLLM v1/v2/v3 (GQA + RoPE/scaling + SwiGLU + QK-Norm + z-Loss)
│   ├── lora.py                 # LoRA liviano (LoRALinear, inject, merge, save/load adapter)
│   ├── numpy_engine.py         # Motor de inferencia offline sin PyTorch (fp32 / int8)
│   ├── export_gguf.py          # Exportador GGUF v3 puro Python/NumPy (f32 / f16 / q8_0)
│   ├── web_ui.py               # Servidor web local 100% stdlib + UI estilo nanochat
│   ├── muon.py                 # Optimizador híbrido Muon + AdamW
│   ├── tokenizer_train.py      # Entrenamiento de tokenizador BPE propio
│   ├── data_pipeline.py        # Recolección (--profile v1|v2) y empaquetado uint16 en streaming
│   ├── train_pretrain.py       # Pre-entrenamiento reanudable (--init_from, --dtype, --compile)
│   ├── train_sft.py            # Ajuste fino conversacional (completo o LoRA, --dtype, --compile)
│   ├── train_dpo.py            # Alineación DPO (Direct Preference Optimization)
│   ├── train_grpo.py           # Auto-práctica RL (GRPO) con verificador Python real
│   ├── train_reasoning.py      # Entrenamiento estilo R1 (<think>...</think>)
│   ├── reasoning.py            # Parser <think>, formato visible e inspector token-a-token
│   ├── grpo_tasks.py           # Banco de 40 tareas Python en español (4 tiers)
│   ├── merge_models.py         # Fusión BTM (Linear, SLERP, Task Arithmetic, TIES, DARE-TIES)
│   ├── benchmark.py            # Evaluación comparativa de checkpoints (tok/s, distinct-2)
│   ├── tui_dashboard.py        # Dashboard ASCII en terminal para logs de entrenamiento
│   ├── colab_runner.py         # Ejecución remota con streaming, subida y descarga por partes
│   └── chat_cli.py             # Chat interactivo con /pensar, /debug y backend NumPy/Colab
└── tests/
    ├── test_studio.py          # Pruebas unitarias base (stdlib unittest)
    ├── test_merge.py           # Pruebas de fusión de modelos
    ├── test_grpo_tasks.py      # Validación de las 40 soluciones de referencia
    ├── test_reasoning.py       # Pruebas de <think>, inspector /debug y trainer R1
    ├── test_numpy_and_ui.py    # Pruebas de seguridad .pt, motor NumPy y Web UI local
    ├── test_extras.py          # Pruebas de benchmark y dashboard TUI
    ├── test_security_fixes.py  # Hardening: GRPO, NumPy, Web UI, streaming, runner y merge
    └── test_roadmap_v13.py     # Pruebas v1.3.0: TIES/DARE-TIES, GGUF, RoPE scaling, DPO, upload_chunked, CI
```

---

## Inicio rápido

> **¿Querés entrenar o reentrenar modelos en Google Colab Pro?** Seguí la guía paso a paso en [README_COLAB.md](./README_COLAB.md).

Desde la carpeta `MiLLM-Studio` en PowerShell o CMD:

```powershell
# Ver resumen de arquitectura y mejoras
python -m millm_studio info

# Verificar entorno local, modelos descargados y Google Colab CLI
python -m millm_studio check

# Abrir Web UI offline en el navegador (o doble clic en start_web_ui.bat)
python -m millm_studio ui

# Abrir el chat interactivo offline en terminal (soporta /pensar, /debug y --int8)
python -m millm_studio chat --debug

# Entrenar razonamiento <think>, DPO, fusionar (incl. TIES/DARE-TIES), exportar GGUF, evaluar o monitorear
python -m millm_studio reason --help
python -m millm_studio dpo --help
python -m millm_studio eval --help
python -m millm_studio merge --help
python -m millm_studio export-gguf --help
python -m millm_studio watch --help
```

Para ejecutar las pruebas unitarias del paquete:

```powershell
python -m unittest discover -s tests -v
```

---

## Datasets y licencias

`millm_studio/data_pipeline.py` descarga datasets públicos de Hugging Face en streaming (`load_dataset(..., streaming=True)`): en `--profile v1` (default) usa Wikipedia ES + Alpaca ES + código; en `--profile v2` usa `HuggingFaceFW/fineweb-2` (`spa_Latn`), `latam-gpt/es-ultrachat`, `latam-gpt/es-smoltalk`, `OpenAssistant/oasst1` y `oasst2` (español), `mariagrandury/SpanishCasualChat` y anclas casuales. El tokenizador BPE se entrena muestreando como máximo **45 MB por fuente** (español y código), y cada fuente se detalla con su licencia verificada en [DATASETS_LICENSES.md](./DATASETS_LICENSES.md): revisala antes de redistribuir el corpus o usar los modelos con fines comerciales (hay fuentes sin licencia declarada y una con cláusula **no comercial**).

## Seguridad, rutas y configuración

- **Checkpoints:** las cargas usan `torch.load(..., weights_only=True)`; `numpy_engine.py` usa un unpickler restringido con límites anti zip-bomb y validación de tensores.
- **Rutas sin usuario hardcodeado:** se resuelven con `Path.home()` y variables de entorno: `MILLM_MODEL_DIR` (directorio de modelos por defecto), `MILLM_MODEL_DIRS` (lista de directorios separada por `;` en Windows o `os.pathsep`), `COLAB_EXE` (ruta a `colab.exe`, con fallback a `PATH`). `--model_dir` / `--work_dir` explícitos tienen prioridad.
- **Exportación por partes:** `pretrain`, `sft`, `dpo`, `grpo`, `reason` y `merge` aceptan `--chunk_mb` (default `50`); `--chunk_mb 0` guarda solo el `.pt` sin `.partN` duplicados. El SFT reinicia la acumulación de gradientes por época y guarda checkpoint de reanudación cada `--save_every` pasos (default `200`).
- **Web UI solo local:** `python -m millm_studio ui` escucha en `127.0.0.1:7860` y valida JSON, `Host`/`Origin`, rangos de muestreo y que `ckpt` sea un nombre de archivo dentro de `model_dir`.
- **Recetas de entrenamiento:** en `training_scripts/` hay 20 scripts de ejemplo con su propia guía en [training_scripts/README.md](./training_scripts/README.md). El antiguo `millm_core.py` (API vieja, no importado por el paquete) quedó archivado en [legacy/](./legacy/README.md).
