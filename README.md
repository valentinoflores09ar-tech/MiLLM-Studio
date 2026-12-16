# MiLLM-Studio

**Estudio completo para crear un modelo de lenguaje en español y código, 100 % desde cero, en una PC de 4 GB de RAM.**

[![CI](https://github.com/valentinoflores09ar-tech/MiLLM-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/valentinoflores09ar-tech/MiLLM-Studio/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-solo%20para%20entrenar-orange)
![NumPy](https://img.shields.io/badge/inferencia-NumPy%20puro-green)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

MiLLM-Studio es un entorno modular construido **desde cero en PyTorch puro** para crear, pre-entrenar, afinar (SFT completo o **LoRA**), alinear preferencias (**DPO** y **GRPO**), fusionar especialistas (**Linear / SLERP / Task Arithmetic / TIES / DARE-TIES**), exportar a **GGUF v3** y chatear en terminal o navegador con tu propio modelo en **español y programación** (`MiLLM-ES`).

El entrenamiento pesado se orquesta de forma remota en **Google Colab**, y la inferencia corre **offline en la PC sin PyTorch** (motor NumPy propio, `fp32` o `int8`). No usa pesos de Qwen, Llama ni ningún modelo pre-entrenado: pesos aleatorios, tokenizador propio y datos públicos.

---

## Índice

1. [Qué es](#qué-es)
2. [Para qué se usa](#para-qué-se-usa)
3. [Estado actual](#estado-actual)
4. [Qué tiene de distinto](#qué-tiene-de-distinto)
5. [Arquitectura y decisiones de diseño](#arquitectura-y-decisiones-de-diseño)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Requisitos e instalación](#requisitos-e-instalación)
8. [Uso rápido](#uso-rápido)
9. [La CLI completa](#la-cli-completa)
10. [Pipeline de entrenamiento paso a paso](#pipeline-de-entrenamiento-paso-a-paso)
11. [Entrenar en Google Colab](#entrenar-en-google-colab)
12. [Recetas de entrenamiento (23 scripts)](#recetas-de-entrenamiento-23-scripts)
13. [Fusión de especialistas (Branch-Train-Merge)](#fusión-de-especialistas-branch-train-merge)
14. [Exportar a GGUF](#exportar-a-gguf)
15. [Datasets y licencias](#datasets-y-licencias)
16. [Seguridad, rutas y configuración](#seguridad-rutas-y-configuración)
17. [Comparativa con otras herramientas](#comparativa-con-otras-herramientas)
18. [Rendimiento medido en una PC de 4 GB](#rendimiento-medido-en-una-pc-de-4-gb)
19. [Registro de una corrida real](#registro-de-una-corrida-real)
20. [Roadmap](#roadmap)
21. [Skills de agente](#skills-de-agente)
22. [Pruebas y CI](#pruebas-y-ci)
23. [Problemas frecuentes](#problemas-frecuentes)
24. [Licencia y créditos](#licencia-y-créditos)

---

## Qué es

Un **estudio de LLM de bolsillo**: el código, las recetas y la infraestructura necesarios para llevar un transformer desde `random_init` hasta un chat usable en español, pasando por tokenizador, corpus, pre-entrenamiento, SFT, razonamiento, RL y fusión de ramas.

Tres piezas lo diferencian de un tutorial:

1. **Entrena en Colab y vive en 4 GB.** Todo lo pesado (GPU, `datasets`, tokenización masiva) corre remoto. La PC solo manda órdenes y baja el `.pt` final en partes de ≤ 50 MB, reensambladas en streaming con < 2 MB de RAM.
2. **Infierencia sin PyTorch.** `millm_studio/numpy_engine.py` lee los checkpoints `.pt` con un unpickler restringido y ejecuta el modelo en CPU con NumPy: ~244 MB de RAM en `fp32`, ~92 MB en `int8`.
3. **Modelo propio, no un fine-tune.** Tokenizador Byte-Level BPE de 16.384 tokens entrenado sobre español + código, arquitectura propia (`MiLLM` v1/v2/v3) y corpus público verificado.

## Para qué se usa

| Objetivo | Cómo lo resuelve |
|---|---|
| Aprender el ciclo completo de un LLM | Pipeline reproducible: datos → tokenizer → pretrain → SFT → DPO/GRPO → merge → GGUF |
| Tener un modelo en español que corra en hardware mínimo | `53.5M` parámetros, motor NumPy, `int8`, Web UI local |
| Experimentar con arquitectura y optimizadores | `Muon + AdamW`, QK-Norm, z-Loss, RoPE scaling, `torch.compile`, ablaciones incluidas |
| Entrenar sin GPU propia | Orquestador de Google Colab con subida/bajada por fragmentos y verificación SHA-256 |
| Comparar estrategias de entrenamiento | 23 recetas (ramas, ablaciones, smoke test, evaluación comparativa) |
| Publicar/integrar el modelo en otra app | Exportador GGUF v3 (`f32`, `f16`, `q8_0`) compatible con `llama.cpp` |
| Enseñar o documentar el proceso | Todo el código comentado, tests y este README como referencia |

## Estado actual

- **Versión:** `1.3.0` (`pyproject.toml`).
- **Modelo de referencia entrenado:** `MiLLM-ES 53M` — `53.508.480` parámetros, `vocab_size=16.384`, `hidden=640`, 10 capas, GQA `10:2`, `ffn=1728`, `max_pos=512`.
- **Calidad honesta:** responde código simple exacto (`def sumar(a, b): return a + b`), mantiene conversación en español y sigue instrucciones cortas. Con 53M y ~2,6 h de GPU **todavía inventa hechos** y falla lógica compleja. Es un modelo para aprender y experimentar, no un asistente de producción.
- **Presupuestos de escalado** (GQA + SwiGLU + QK-Norm + embeddings compartidos):

| Preset | Arquitectura (`hidden` / capas / `heads:kv` / `ffn` / `seq`) | Parámetros únicos | GGUF `q8_0` est. | Tokens meta (`20×`) | GPU recomendada |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `53m` | `640` / `10` / `10:2` / `1728` / `512` | `53.508.480` | `~55 MB` | `~1.07B` | T4 (`fp16`) |
| `88m` | `768` / `12` / `12:2` / `2048` / `1024` | `85.741.824` | `~86 MB` | `~1.71B` | L4 / T4 (`--grad_checkpoint`) |
| `120m` | `768` / `16` / `12:4` / `2304` / `1024` | `122.710.784` | `~124 MB` | `~2.45B` | A100 / L4 (`bf16` + `--grad_checkpoint`) |
| `150m` | `896` / `16` / `14:2` / `2432` / `1024` | `148.667.264` | `~150 MB` | `~2.97B` | A100 / L4 (`bf16` + `--grad_checkpoint`) |
| `250m` | `1024` / `19` / `16:4` / `2816` / `2048` | `247.534.592` | `~243 MB` | `~4.95B` | A100 (`bf16` + `--grad_checkpoint` + Drive) |

Para calcular el tuyo antes de encender una GPU:

```powershell
python -B .\.agents\skills\millm-colab-trainer\scripts\calc_millm_budget.py --preset 120m
```

## Qué tiene de distinto

1. **Tokenizador Byte-Level BPE propio (`16.384` tokens):** entrenado sobre español y código, sin desperdiciar el 80 % del vocabulario en caracteres chinos como el tokenizador original de MiniMind. IDs especiales fijos `0..6`.
2. **Arquitectura `MiLLM` v2/v3 (`millm_studio/model.py`):** decoder transformer con RoPE (y escalado de contexto largo `rope_scaling_factor`), Grouped-Query Attention (GQA), SwiGLU, RMSNorm, **QK-Norm** (normaliza `Q` y `K` por cabeza para evitar picos de `loss`), **z-Loss** (estabilidad numérica en `float16`), AMP `bf16`/`fp16` (`--dtype`), `--compile` (`torch.compile`), `--init_from` y caché KV para generación rápida. Compatible con checkpoints v1 (`use_qk_norm=False`).
3. **Optimizador híbrido `Muon + AdamW` (`millm_studio/muon.py`):** actualizaciones ortogonalizadas con iteraciones Newton-Schulz (`Muon`) sobre las matrices 2D de las capas ocultas y `AdamW` en embeddings y normas: converge más rápido con el mismo presupuesto de GPU.
4. **Pre-entrenamiento empaquetado sin desperdicio (`uint16` memmap):** millones de tokens en un binario compacto, entrenando sobre el 100 % de los tokens sin relleno (`padding`).
5. **Auto-práctica con tests reales de Python (`GRPO`, `train_grpo.py` + `grpo_tasks.py`):** banco de **40 tareas en español** (4 niveles, 32 de entrenamiento + 8 de evaluación). El modelo genera varias soluciones; el verificador valida el código con **AST** (allowlist de imports, sin dunders ni atributos peligrosos), lo ejecuta en un subproceso aislado con `builtins` restringidos y timeout configurable (`--verifier_timeout`, default `10.0` s), y lee el resultado de un archivo temporal privado (no confía en `stdout` ni en marcadores imprimibles). Recompensa = fracción de tests pasados (`0.0` si no pasa ninguno, sin base artificial).
6. **Razonamiento visible e inspector (`reasoning.py` + `train_reasoning.py`):** parseo de bloques ` thinking...</think>` (`/pensar`), inspector en vivo de probabilidades top-3 por token (`/debug`) y entrenador estilo R1 (`python -m millm_studio reason`).
7. **Branch-Train-Merge (`merge_models.py`):** especialistas independientes fusionados con Linear Soup, SLERP, Task Arithmetic, **TIES** o **DARE-TIES** (`--density`, `--drop_rate`, `--seed`) sin explosión de VRAM (ruta PyTorch y ruta offline NumPy).
8. **Motor offline en NumPy puro (`numpy_engine.py`) y exportador GGUF v3 (`export_gguf.py`):** carga checkpoints `.pt` de forma segura (sin PyTorch ni Colab) con unpickler restringido, **límites anti zip-bomb y validación de tensores**; ejecuta en CPU `fp32` (~244 MB RAM) o `int8` (~92 MB RAM). `export-gguf` exporta checkpoint + `tokenizer.json` a **GGUF v3** (`f32`, `f16`, `q8_0`) mapeando `llama` (`use_qk_norm=False`) y `qwen3` (`use_qk_norm=True`). El resto del paquete usa `torch.load(..., weights_only=True)` (`model.py`, `lora.py`, `merge_models.py`, `train_pretrain.py`, `train_sft.py`, `train_dpo.py` y el script Colab embebido de `chat_cli.py`).
9. **LoRA liviano (`lora.py`) y alineación DPO (`train_dpo.py`):** `sft --lora_rank <r>` congela la base, entrena solo adaptadores, guarda `out/millm_lora_adapter.pt` y fusiona antes de exportar `millm_sft_fp16.pt`. `python -m millm_studio dpo` alinea con pares `chosen`/`rejected` (starter set en español incluido o `--data` JSONL).
10. **Interfaz Web local estilo `nanochat` (`web_ui.py` / `start_web_ui.bat`):** chat en `127.0.0.1:7860` con selector de modelo, panel `<thinking>` y barras visuales Top-3 por token. Endurecida: valida `Content-Type: application/json`, `Content-Length` máximo, `Host`/`Origin` locales, rangos de `temperature` (`0.0–1.5`), `top_p` (`(0.0, 1.0]`) y `max_new_tokens` (`1–512`), y restringe `ckpt` a nombres de archivo dentro de `model_dir` (sin rutas absolutas).
11. **Benchmark y dashboard TUI (`benchmark.py` + `tui_dashboard.py`):** compara velocidad (`tok/s`), diversidad (`distinct-2`) y visualiza progreso con sparklines ASCII.
12. **Orquestador Colab (`colab_runner.py`):** corrige los problemas típicos de `google-colab-cli` (salida en vivo vía `Popen`, `--timeout 0` para entrenamientos largos, descarga y subida por fragmentos con reintentos, timeout explícito y verificación SHA-256, reensambladas en streaming). `exec_streaming` respeta timeout local (`124` si se excede, `0` = sin límite) y `find_colab_exe()` usa `COLAB_EXE` o el `PATH` (sin rutas de usuario hardcodeadas).
13. **Chat interactivo en terminal (`start_chat.bat` / `chat_cli.py`):** `--mode auto` (offline NumPy o Colab GPU), decodificación en streaming con decoder UTF-8 incremental (no rompe emojis ni acentos) y bloque `thinking` mostrado una sola vez. Rutas resueltas con `Path.home()` y variables de entorno.

## Arquitectura y decisiones de diseño

El proyecto nació de estudiar tres referencias open source y reescribir lo que no servía para este caso. No hubo ingeniería inversa de binarios: las fuentes son legibles.

### Diagnóstico de las referencias

**MiniMind (`jingyaogong/minimind`)**

- *Bueno:* transformer compacto y moderno (RMSNorm, RoPE, SwiGLU) en PyTorch puro, fácil de leer.
- *Limitaciones para español + código en Colab:* vocabulario de 6.400 tokens dominado por chino (~80 %), así que `hola`, `como`, `para` o `una` se parten en bytes y las secuencias se alargan; pérdida de cómputo por `padding` hasta `max_seq_len`; sin `QK-Norm` ni `z-Loss`, lo que obliga a learning rates conservadores; scripts dispersos con rutas relativas frágiles (`../out`, `../dataset`).

**`google-colab-cli` (`0.8.1`)**

- *Bueno:* crea sesiones T4, ejecuta código en el kernel remoto y baja archivos desde Windows sin WSL 2.
- *Limitaciones reales en una PC de 4 GB:* `subprocess.run(...)` silencia la salida (sin `stdout=PIPE` el progreso no vuelve al cliente); timeout por silencio de `30 s` que corta scripts largos; `colab download` carga el archivo completo en JSON base64 (imposible con >100 MB y 4 GB de RAM); `ipykernel` inyecta `-f .../kernel-*.json` en `sys.argv`, así que cualquier `parse_args()` estricto explota.

### Soluciones implementadas

| Área | Base anterior | Mejora en MiLLM-Studio |
|---|---|---|
| **Tokenizador** | 6.400 tokens (~80 % chino) | **Byte-Level BPE propio de 16.384 tokens** entrenado en español + código, IDs especiales fijos `0..6`. |
| **Atención y estabilidad** | Atención estándar sin normalizar `Q/K` | **GQA + RoPE + SDPA + QK-Norm** (RMSNorm sobre `Q` y `K` por cabeza antes de RoPE) + **z-Loss** (`1e-4 * logsumexp(logits)^2`). |
| **Optimizador** | Solo `AdamW` | **Híbrido `Muon + AdamW`**: Newton-Schulz de 5 pasos sobre matrices 2D ocultas + `AdamW` en embeddings/normas. |
| **Dataset pretrain** | JSONL leído línea a línea con padding | **Empaquetado binario `uint16` (`np.memmap`)**: 100 % de tokens útiles, RAM mínima, lectura aleatoria por bloques. |
| **Auto-mejora RL** | Sin verificador automático | **GRPO** con banco de ejercicios en español y **verificador real en subproceso aislado** (AST + allowlist + `builtins` restringidos + archivo temporal privado + timeout). |
| **Carga de checkpoints** | `weights_only=False` sin límites | **`weights_only=True`** en todo el paquete; `numpy_engine.py` con unpickler restringido + límites anti zip-bomb y validación de tensores. |
| **Orquestador Colab** | Llamadas crudas a `colab` | **`colab_runner.py`**: streaming línea a línea, `--timeout 0`, timeout local (`124`), descarga/subida por fragmentos con SHA-256 y reensamblado en streaming (<2 MB RAM); `colab.exe` vía `COLAB_EXE` o `PATH`. |
| **Web UI local** | Sin interfaz local | **`web_ui.py`** en `127.0.0.1:7860` con validación de JSON, `Host`/`Origin`, rangos de muestreo y `ckpt` acotado a `model_dir`. |
| **Experiencia de usuario** | Script CLI en chino | **`chat_cli.py` + `start_chat.bat`**: chat en español, modo `--colab` o `--local` (`int8`), streaming UTF-8 y thinking visible. |

### Compatibilidad hacia atrás (v1 y v2)

`MiLLM.from_checkpoint()` detecta automáticamente si un checkpoint pertenece a la primera arquitectura (`MiLLM-ES v1`, sin `q_norm`/`k_norm`, `use_qk_norm=False`) o a la v2 mejorada (`use_qk_norm=True`), así que cualquier modelo entrenado se puede cargar e inspeccionar sin errores.

El antiguo `millm_core.py` (API de "MiLLM-ES-Pro", capas `input_layernorm`/`post_attention_layernorm`) quedó archivado en `legacy/`: no lo importa `millm_studio` y sus nombres de capa no coinciden con la arquitectura actual (`input_norm`/`post_attn_norm`).

## Estructura del repositorio

```text
MiLLM-Studio/
├── README.md                     # Este documento (todo el proyecto)
├── LICENSE                       # Licencia MIT del código del proyecto
├── pyproject.toml                # PEP 621; dependencia runtime mínima: numpy
├── .gitignore                    # Excluye .pt, .gguf, .part*, out/, checkpoints/
├── .github/workflows/ci.yml      # CI Ubuntu: compileall, unittest, validador de recetas
├── .agents/skills/               # Skills de agente (recetas y operación en Colab)
├── legacy/                       # Historial no importado (millm_core.py antiguo)
├── training_scripts/             # 23 recetas de entrenamiento + _common.py
├── start_chat.bat                # Chat terminal automático (offline NumPy o Colab)
├── start_web_ui.bat              # Interfaz web local estilo nanochat
├── millm_studio/
│   ├── cli.py                    # CLI unificada: python -m millm_studio <comando>
│   ├── model.py                  # Arquitectura MiLLM v1/v2/v3 (GQA + RoPE/scaling + SwiGLU + QK-Norm + z-Loss)
│   ├── lora.py                   # LoRA liviano (LoRALinear, inject, merge, save/load adapter)
│   ├── muon.py                   # Optimizador híbrido Muon + AdamW
│   ├── numpy_engine.py           # Inferencia offline sin PyTorch (fp32 / int8)
│   ├── export_gguf.py            # Exportador GGUF v3 puro Python/NumPy
│   ├── web_ui.py                 # Servidor web local 100 % stdlib
│   ├── tokenizer_train.py        # Entrenamiento del tokenizador BPE
│   ├── data_pipeline.py          # Recolección (--profile v1|v2) y empaquetado uint16
│   ├── train_pretrain.py         # Pre-entrenamiento reanudable
│   ├── train_sft.py              # SFT conversacional (completo o LoRA)
│   ├── train_dpo.py              # Alineación DPO
│   ├── train_grpo.py             # Auto-práctica RL con verificador Python real
│   ├── train_reasoning.py        # Entrenamiento estilo R1 ( thinking...</think>)
│   ├── reasoning.py              # Parser  thinking, formato visible e inspector
│   ├── grpo_tasks.py             # 40 tareas Python en español (4 tiers)
│   ├── merge_models.py           # Fusión BTM (Linear, SLERP, Task Arithmetic, TIES, DARE-TIES)
│   ├── benchmark.py              # Evaluación comparativa (tok/s, distinct-2)
│   ├── tui_dashboard.py          # Dashboard ASCII para logs de entrenamiento
│   ├── colab_runner.py           # Ejecución remota con streaming y fragmentos
│   └── chat_cli.py               # Chat con /pensar, /debug y backend NumPy/Colab
└── tests/
    ├── test_studio.py            # Pruebas base (stdlib unittest)
    ├── test_merge.py             # Fusión de modelos
    ├── test_grpo_tasks.py        # Soluciones de referencia de las 40 tareas
    ├── test_reasoning.py         #  thinking, inspector /debug y trainer R1
    ├── test_numpy_and_ui.py      # Seguridad .pt, motor NumPy y Web UI
    ├── test_extras.py            # Benchmark y dashboard TUI
    ├── test_security_fixes.py    # Hardening: GRPO, NumPy, Web UI, streaming, runner, merge
    └── test_roadmap_v13.py       # TIES/DARE-TIES, GGUF, RoPE scaling, DPO, upload_chunked, CI
```

## Requisitos e instalación

**Inferencia / fusión / GGUF (lo que corre en la PC):** Python 3.10+, `numpy` y `tokenizers`. Nada más. Sin PyTorch, sin GPU.

**Entrenamiento (Colab o PC con GPU):** `torch>=2.1`, `tokenizers>=0.15`, `datasets>=2.16`.

```powershell
# Desde la carpeta del repo
python -m pip install -e .

# Con extras de entrenamiento (si vas a entrenar localmente)
python -m pip install -e ".[train]"

# Dependencias del orquestador Colab (solo si usás Google Colab)
python -m pip install google-colab-cli
```

Verificación del entorno:

```powershell
python -m millm_studio info     # arquitectura y mejoras
python -m millm_studio check    # paquetes, modelos descargados y Colab CLI
```

> **PowerShell 5.1:** no existe `&&`. Encadená con `;` o `cmd1; if ($?) { cmd2 }`.

## Uso rápido

```powershell
# Chat web local (o doble clic en start_web_ui.bat)
python -m millm_studio ui

# Chat interactivo en terminal (o doble clic en start_chat.bat)
python -m millm_studio chat --debug

# Chat con poca RAM (~92 MB en vez de ~244 MB)
python -m millm_studio chat --int8

# Ayuda de cualquier etapa
python -m millm_studio pretrain --help
python -m millm_studio sft --help
python -m millm_studio dpo --help
python -m millm_studio reason --help
python -m millm_studio grpo --help
python -m millm_studio merge --help
python -m millm_studio export-gguf --help
python -m millm_studio eval --help
python -m millm_studio watch --help
```

Dentro del chat: `/pensar` (forzar bloque de razonamiento), `/debug` (probabilidades top-3 por token), `/temp 0.45`, `/limpiar`, `/salir`.

**Dónde busca el modelo:** `chat`, `ui` y `eval` resuelven rutas con `Path.home()` y las variables `MILLM_MODEL_DIR` / `MILLM_MODEL_DIRS`. Dentro del directorio buscan, en este orden:

1. `millm_pro_53m_v2_final_fp16.pt`
2. `millm_pro_53m_reason_fp16.pt`
3. `millm_pro_53m_final_fp16.pt`
4. `millm_pro_53m_merged_fp16.pt`
5. `millm_pro_53m_base_fp16.pt`

Un `--model_dir` / `--ckpt` explícito siempre tiene prioridad.

## La CLI completa

Todo se ejecuta como `python -m millm_studio <comando> [flags]`.

| Comando | Qué hace |
|---|---|
| `info` | Muestra arquitectura y mejoras del proyecto. |
| `check` | Verifica entorno, paquetes, modelos guardados y Colab CLI. |
| `data` | Descarga datasets, entrena el tokenizer y empaqueta el corpus. `--profile v1\|v2`, `--wiki_mb`, `--vocab_size`, `--custom_jsonl`, `--work_dir`. |
| `tokenizer` | Entrena solo el BPE: `--inputs`, `--output`, `--vocab_size`, `--min_frequency`. |
| `pretrain` | Pre-entrenamiento desde cero. `--optimizer {muon,adamw}`, `--use_qk_norm {0,1}`, `--z_loss`, `--target_steps`, `--total_steps`, `--batch_size`, `--grad_accum`, `--seq_len`, `--lr`, `--muon_lr`, `--min_lr`, `--warmup_steps`, `--save_every`, `--init_from`, `--dtype {auto,fp16,bf16}`, `--compile`, `--rope_scaling_factor`, `--chunk_mb`. |
| `sft` | Ajuste conversacional. `--epochs`, `--batch_size`, `--grad_accum`, `--lr`, `--muon_lr`, `--max_samples`, `--target_steps`, `--lora_rank`, `--lora_alpha`, `--dtype`, `--compile`, `--grad_checkpoint`, `--save_every`, `--chunk_mb`. |
| `dpo` | Alineación con pares `chosen`/`rejected`. `--base_ckpt`, `--data`, `--steps`, `--lr`, `--beta`, `--batch_size`, `--grad_accum`, `--out_name`, `--chunk_mb`. |
| `grpo` | Auto-práctica RL con verificador. `--steps`, `--group_size`, `--lr`, `--kl_beta`, `--verifier_timeout`, `--chunk_mb`. |
| `reason` | Razonamiento estilo R1. `--base_ckpt`, `--data`, `--steps`, `--lr`, `--think_weight`, `--out_name`, `--dtype`, `--grad_checkpoint`, `--compile`, `--chunk_mb`. |
| `merge` | Fusión de checkpoints. `--method {linear,slerp,task_arithmetic,ties,dare_ties}`, `--ckpts`, `--base`, `--weights`, `--scales`, `--t`, `--density`, `--drop_rate`, `--seed`, `--out`, `--chunk_mb`. |
| `export-gguf` | Exporta a GGUF v3. `--ckpt`, `--tokenizer`, `--out`, `--quant {f32,f16,q8_0}`, `--name`. |
| `eval` | Benchmark comparativo. `--mode {colab,local}`, `--session`, `--remote_dir`, `--model_dir`, `--ckpts`, `--out_md`, `--temperature`, `--top_p`, `--max_new_tokens`, `--repetition_penalty`, `--int8`, `--prompts`. |
| `watch` | Dashboard TUI de un log. `--log`, `--follow`, `--interval`, `--title`. |
| `chat` | Chat terminal. `--mode {auto,numpy,local,colab}`, `--session`, `--model_dir`, `--ckpt`, `--int8`, `--temperature`, `--top_p`, `--max_new_tokens`, `--no-think`, `--force-think`, `--debug`. |
| `ui` | Web UI local. `--host`, `--port`, `--model_dir`, `--ckpt`, `--int8`, `--no-browser`. |
| `colab-status` / `colab-stop` | Estado y apagado de una sesión de Colab (`--session`). |

> `millm_studio.colab_runner` **no** es un subcomando: es un módulo de funciones (`exec_streaming`, `exec_code`, `download_chunked`, `reassemble_chunks`, `sha256_file`, `status`, `stop_session`) que se usa desde Python.

## Pipeline de entrenamiento paso a paso

### 1. Datos y tokenizador

```powershell
python -m millm_studio data --work_dir C:\ruta\mi_llm --wiki_mb 220 --vocab_size 16384
# Opcional: sumar tus propios pares {"user": "...", "assistant": "..."}
python -m millm_studio data --work_dir C:\ruta\mi_llm --custom_jsonl .\mis_datos.jsonl
# Perfil v2 (FineWeb-2 + UltraChat/SmolTalk ES + OASST ES)
python -m millm_studio data --work_dir C:\ruta\mi_llm --profile v2
```

Produce:

- `<work_dir>/tokenizer.json`
- `<work_dir>/data/pretrain_tokens.bin` (uint16, sin padding)
- `<work_dir>/data/sft_chat.jsonl`

El tokenizador muestrea como máximo **45 MB por fuente** (español y código).

### 2. Pre-entrenamiento

```powershell
python -m millm_studio pretrain --work_dir C:\ruta\mi_llm `
  --optimizer muon --target_steps 2500 --total_steps 7500 `
  --batch_size 16 --grad_accum 4 --seq_len 512
```

- Guarda `checkpoints/pretrain_resume.pt` cada `--save_every` pasos (default 500) y retoma solo.
- Exporta `out/millm_pretrain_fp16.pt` + fragmentos `.partN` (`--chunk_mb`, default 50; `0` = sin fragmentos).
- `--init_from` permite continuar desde otro `.pt`; `--rope_scaling_factor` extiende el contexto.

### 3. SFT (completo o LoRA)

```powershell
python -m millm_studio sft --work_dir C:\ruta\mi_llm --epochs 2 --batch_size 8 --grad_accum 4 --lr 1e-4

# Solo adaptadores LoRA (mucho más barato)
python -m millm_studio sft --work_dir C:\ruta\mi_llm --lora_rank 16 --lora_alpha 32
```

- La pérdida se calcula **solo sobre las respuestas del asistente**.
- Reinicia la acumulación de gradientes por época y guarda `checkpoints/sft_resume.pt` cada `--save_every` (default 200).
- Con LoRA guarda `out/millm_lora_adapter.pt` y fusiona antes de exportar `out/millm_sft_fp16.pt`.
- Acepta formato `{"messages": [...]}` multi-turno (enmascarado `-100` en `system`, `user` y `<|assistant|>\n`).

### 4. DPO

```powershell
python -m millm_studio dpo --work_dir C:\ruta\mi_llm --steps 200 --beta 0.1
python -m millm_studio dpo --work_dir C:\ruta\mi_llm --data .\preferencias.jsonl
```

Formato del JSONL: una línea por par `{"prompt": "...", "chosen": "...", "rejected": "..."}`. Sin `--data` usa el starter set en español incluido.

### 5. Razonamiento estilo R1

```powershell
python -m millm_studio reason --work_dir C:\ruta\mi_llm `
  --base_ckpt .\mi_llm\out\millm_sft_fp16.pt `
  --out_name millm_reason_fp16.pt --steps 400 --lr 5e-5 --think_weight 2.0
```

Entrena el formato ` thinking...</think>` con peso extra sobre el bloque de razonamiento. La base correcta es el **SFT de chat**, no el pretrain.

### 6. GRPO (auto-práctica con tests)

```powershell
python -m millm_studio grpo --work_dir C:\ruta\mi_llm --steps 40 --group_size 4 --lr 1e-5 --kl_beta 0.04
```

- Parte de `out/millm_sft_fp16.pt` y exporta `out/millm_grpo_fp16.pt`.
- No tiene resume: cada corrida arranca de cero.
- Señal de progreso: `mean_reward` y `max_reward` suben.

### 7. Evaluación y monitoreo

```powershell
python -m millm_studio eval --mode local --model_dir C:\ruta\mi_llm `
  --ckpts millm_pretrain_fp16.pt millm_sft_fp16.pt --out_md .\reporte.md

python -m millm_studio watch --log .\pretrain.log --follow
```

`eval --mode local` resuelve los nombres de `--ckpts` dentro de `--model_dir` (o acepta rutas absolutas). **No existe `--perfil` en `eval`**: eso es de la receta `16_eval_comparativo.py`; para prompts propios usá `--prompts`.

## Entrenar en Google Colab

La PC solo manda órdenes: todo lo pesado corre en Colab y el `.pt` final baja en partes.

### 0. Preparación

```powershell
python -m millm_studio check

# Resolver colab.exe: COLAB_EXE > PATH
$colab = if ($env:COLAB_EXE) { $env:COLAB_EXE } else { "colab" }
& $colab usage      # saldo de unidades y Active assignments
& $colab sessions
```

Si pide login: `& $colab login`. Necesitás `Active assignments: 0` antes de arrancar.

### 1. Encender GPU

Colab Pro devuelve `HTTP 503` cuando no hay cupo de una GPU; `T4 --high-mem` suele estar disponible. Este bloque prueba en orden y falla rápido:

```powershell
$env:COLAB_CLI_ASSIGN_RETRIES = "1"
$env:COLAB_CLI_RETRY_BACKOFF = "3"

$intentos = @(
    @("new", "-s", "millm-pro", "--gpu", "L4"),
    @("new", "-s", "millm-pro", "--gpu", "T4", "--high-mem"),
    @("new", "-s", "millm-pro", "--gpu", "T4")
)
foreach ($argsList in $intentos) {
    & $colab @argsList
    if ($LASTEXITCODE -eq 0) { break }
}
& $colab status -s millm-pro
```

Compuerta: `Session READY` con hardware `T4`/`L4`/`A100`.

### 2. Subir el paquete

```powershell
$pkg = Join-Path $env:TEMP "millm_pkg.zip"
if (Test-Path $pkg) { Remove-Item $pkg -Force }
Compress-Archive -Path .\millm_studio, .\training_scripts -DestinationPath $pkg -Force
& $colab upload $pkg content/millm_pkg.zip -s millm-pro

@'
import subprocess, zipfile
zipfile.ZipFile('/content/millm_pkg.zip').extractall('/content')
subprocess.check_call(['pip', 'install', '-q', 'tokenizers', 'datasets'])
print('ENTORNO_LISTO')
None
'@ | & $colab exec -s millm-pro --timeout 0
```

Compuerta: la salida dice `ENTORNO_LISTO`.

### 3. Ejecutar etapas

`colab exec` **no tiene `-c`**: se le pasa Python por `stdin` y conviene terminar con `; None` para que IPython no escupa el último valor. `--timeout 0` evita que se corte por inactividad.

```powershell
@'
import subprocess
subprocess.check_call(['python3', '-m', 'millm_studio', 'data',
    '--work_dir', '/content/mi_llm', '--wiki_mb', '220', '--vocab_size', '16384'])
print('RECETA_OK data')
None
'@ | & $colab exec -s millm-pro --timeout 0
```

O directamente con las recetas (recomendado):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/02_datos_base_es.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 02')
None
'@ | & $colab exec -s millm-pro --timeout 0
```

Orden mínimo para tener un chat usable: `01 → 02 → 17 (smoke) → 05 → 07`. Para el modelo completo con especialistas y fusiones, ver [Recetas](#recetas-de-entrenamiento-23-scripts).

### 4. Señales de que el entrenamiento va bien

| Etapa | Señal sana | Alerta |
|---|---|---|
| Pre-entrenamiento | `loss` arranca en `9.5–10.0` (vocab 16k) y baja sostenido hacia `3.5 → 2.8 → 2.3`; ~`14.000–17.000 tok/s` en T4 con 53M | `nan`/`inf` → cortar y bajar `--lr` a la mitad |
| SFT | `loss` baja hacia `1.0–2.0` | `< 0.3` muy rápido → posible memorización: menos épocas o `--lr` menor |
| GRPO | `mean_reward` y `max_reward` suben hacia `0.7–1.0` | recompensa plana → revisar tareas/verificador, no aflojarlo |
| Colab | `Session READY`, GPU asignada | `HTTP 412` → demasiadas sesiones; `HTTP 503` → probar otra GPU |

### 5. Descargar el modelo por partes

Los `.pt` de 53M en `fp16` pesan ~122 MB. Bajarlos enteros en una PC de 4 GB es riesgoso; `download_chunked` baja `.part0..N-1`, reensambla en streaming (<2 MB RAM) y verifica SHA-256:

```powershell
python -c "from pathlib import Path; from millm_studio.colab_runner import download_chunked; n = download_chunked('millm-pro', 'content/mi_llm/out/millm_sft_fp16.pt', str(Path.home() / 'mi-llm-pro-53m' / 'millm_pro_53m_v2_final_fp16.pt'), num_parts=3); print(f'OK: {n/(1024*1024):.2f} MB')"
```

Verificá que sea un ZIP de PyTorch válido (debe imprimir `b'PK'`):

```powershell
python -c "from pathlib import Path; print((Path.home() / 'mi-llm-pro-53m' / 'millm_pro_53m_v2_final_fp16.pt').open('rb').read(2))"
```

Si el `.pt` se exportó con `--chunk_mb 0` (sin `.partN`), bajalo directo con `& $colab download ...`.

### 6. Apagar Colab

Hacelo apenas termines de descargar:

```powershell
python -m millm_studio colab-stop --session millm-pro
& $colab sessions
& $colab usage
```

Compuerta: `No active sessions found on server.`, `Usage rate: 0.00/hr`, `Active assignments: 0`.

### Variables de entorno del flujo Colab

| Variable | Para qué | Ejemplo |
|---|---|---|
| `COLAB_EXE` | Ruta a `colab.exe` | `$env:COLAB_EXE = "C:\ruta\colab.exe"` |
| `MILLM_MODEL_DIR` | Carpeta local de modelos por defecto | `"$env:USERPROFILE\mi-llm-pro-53m"` |
| `MILLM_MODEL_DIRS` | Carpetas extra separadas por `;` | `"$env:USERPROFILE\modelos;$env:USERPROFILE\otro"` |
| `MILLM_REPO` | Raíz del repo si `training_scripts/` no está adentro | solo si hace falta |
| `COLAB_CLI_ASSIGN_RETRIES` | Intentos al pedir GPU (`1` = falla rápido) | `"1"` |
| `COLAB_CLI_RETRY_BACKOFF` | Segundos entre reintentos | `"3"` |

## Recetas de entrenamiento (23 scripts)

`training_scripts/` contiene **23 scripts numerados** (`01_…` a `23_…`) y un helper `_common.py`. Cada uno es autónomo, usa solo stdlib (excepto `01`, que consulta `torch`/`tokenizers`/`datasets` si están instalados) y ejecuta la CLI real con `subprocess.run([sys.executable, "-m", "millm_studio", ...], check=True)`.

Convenciones:

- **`--dry_run`**: imprime comandos y acciones sin ejecutar ni escribir. Los faltantes solo avisan.
- **Argumentos extra tolerados**: usan `parse_known_args()`, así que `-f kernel.json` de Colab no rompe nada.
- **`--work_dir`**: todas lo aceptan (`18`/`19`/`20` lo toman también como `--models_dir`).
- **`--chunk_mb`**: default 50 en la CLI; las recetas usan 45 en entrenamientos y 0 en ablaciones/smoke.
- **`--verifier_timeout`**: default `10.0` (receta 10).
- **`--fresh`**: en `05`, `07`, `08`, `09` borra el resume antes de entrenar. `grpo` y `reason` no tienen resume.
- **UTF-8** forzado, sin emojis, mensajes en español.

| N° | Archivo | Qué hace | Entrada / base | Salida | T4 aprox | Cuándo |
|---|---|---|---|---|---|---|
| 01 | `01_preparar_entorno.py` | Diagnóstico: Python, paquetes, GPU/VRAM, disco, repo (`--install` instala `tokenizers` y `datasets`) | repo subido | diagnóstico en pantalla | 1–2 min | Siempre primero |
| 02 | `02_datos_base_es.py` | `data`: Wikipedia ES + Alpaca/bertin + código, tokenizer BPE 16.384, dataset | nada (opcional `--custom_jsonl`) | `tokenizer.json`, `data/pretrain_tokens.bin`, `data/sft_chat.jsonl` | 25–50 min | Después de 01 |
| 03 | `03_datos_codigo_jsonl.py` | JSONL propio de Python, JS, HTML/CSS y depuración | nada | `<work_dir>/data/code_sft_extra.jsonl` | < 1 min | Después de 02 |
| 04 | `04_curar_sft_codigo.py` | Filtra y deduplica pares de código, suma 03 y hace staging de `/content/millm_code` | `sft_chat.jsonl`, `tokenizer.json`, pretrain de 05/06, extras de 03 | `/content/millm_code/data/*` | 2–5 min | Después de 03 y 05/06 |
| 05 | `05_pretrain_base_53m.py` | Pretrain base 53M: Muon+AdamW, QK-Norm, z-Loss, 2.500 de 7.500 pasos | `data/pretrain_tokens.bin` | `out/millm_pretrain_fp16.pt` + resume | 50–75 min | Tras 01/02 |
| 06 | `06_pretrain_continuacion.py` | Continúa el pretrain hasta 5.000/7.500 | resume de 05 | pisa `out/millm_pretrain_fp16.pt` | 50–75 min | Después de 05 |
| 07 | `07_sft_chat_es.py` | SFT de chat en español (rama `chat`) | `sft_chat.jsonl` + pretrain | `out/millm_sft_fp16.pt` + resume | 40–60 min | Después de 05/06 |
| 08 | `08_sft_codigo_especialista.py` | Especialista código 1 (Python/JS/HTML, rama `code1`) | curaduría de 04 + pretrain | `/content/millm_code/out/millm_sft_fp16.pt` | 30–50 min | Después de 04 y 05 |
| 09 | `09_sft_codigo_problemas.py` | Especialista código 2, parte 1: SFT de problemas (rama `code2`) | `sft_codigo_problemas.jsonl` + tokenizer + pretrain | `/content/millm_code_grpo/out/millm_sft_fp16.pt` | 20–35 min | Después de 04 y 05 |
| 10 | `10_grpo_codigo_verificador.py` | Especialista código 2, parte 2: GRPO con verificador (60 pasos, grupo 4, KL 0.04) | SFT de 09 | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 15–30 min | Después de 09 |
| 11 | `11_reason_r1_corto.py` | Razonamiento R1 corto (250 pasos, `think_weight=2.0`) | chat SFT de 07 | `millm_reason_corto_fp16.pt` + `sft_reasoning.jsonl` | 10–25 min | Después de 07 |
| 12 | `12_reason_r1_largo.py` | Razonamiento R1 largo (700 pasos, `think_weight=2.5`) | chat SFT de 07 | `millm_reason_largo_fp16.pt` + `sft_reasoning.jsonl` | 30–55 min | Después de 07 |
| 13 | `13_ablacion_adamw.py` | Ablación de optimizador: control Muon+AdamW vs AdamW puro (800 pasos c/u) | tokens + tokenizer | `millm_abl_muon/` y `millm_abl_adamw/` | 15–25 min por corrida | Cuando midas Muon |
| 14 | `14_ablacion_sin_qknorm_zloss.py` | Ablación de arquitectura: sin QK-Norm ni z-Loss (800 pasos) | datos base, reutiliza control de 13 | `millm_abl_sin_qknorm/` | 15–25 min | Después de 13 |
| 15 | `15_ablacion_lr.py` | Barrido de LR: 3e-4, 6e-4, 1.2e-3 (400 pasos c/u) | datos base | `millm_abl_lr/lr_<tag>/` | 10–15 min por corrida | Para calibrar LR |
| 16 | `16_eval_comparativo.py` | `eval --mode local` sobre varias ramas y perfiles `general`, `codigo`, `razonamiento` | tokenizer + checkpoints | `/content/reportes/*.md` | 5–15 min | Después de 07–12 y ablaciones |
| 17 | `17_smoke_test_pipeline.py` | Smoke test con modelo chico (hidden 256, 4 capas, seq 128): pretrain 30 → sft 10 → reason 10 → grpo 2 → eval | tokenizer + datos de 02 | `millm_smoke/out/*` + `reporte_smoke.md` | 10–20 min | Después de 02, antes de gastar horas |
| 18 | `18_merge_linear.py` | Fusión linear (chat 0.40, code1 0.25, code2 0.20, reason 0.15) — **local/NumPy** | `.pt` en `--work_dir` | `millm_final_linear_fp16.pt` | 10–30 s | Después de descargar |
| 19 | `19_merge_slerp.py` | Fusión SLERP de 2 ramas (chat + code1, `t=0.45`) — **local/NumPy** | 2 `.pt` locales | `millm_slerp_chat_code_fp16.pt` | 10–30 s | Alternativa a 18 |
| 20 | `20_merge_task_arithmetic.py` | Task arithmetic `base + Σ scales·(rama − base)` — **local/NumPy** | base + ramas | `millm_final_ta_fp16.pt` | 10–30 s | Última comparación |
| 21 | `21_pretrain_120m_es.py` | Pretrain **120M** (`122.7M`: hidden 768, 16 capas, 12/4 GQA, ffn 2304, seq 1024, bf16) | datos en `/content/mi_llm_120m` | `out/millm_pretrain_fp16.pt` | 45–70 min (A100) / 2.5–3.5 h (L4) | Ciclo 120M |
| 22 | `22_datos_razonamiento_es.py` | Genera `sft_razonamiento_es_multiturno.jsonl`: matemática verbal y lógica verificadas con ` thinking`, tareas Python sin fuga y diálogos multi-turno | nada (`--hf_mix` opcional) | `<work_dir>/data/sft_razonamiento_es_multiturno.jsonl` | < 1 min | Antes de `reason --data` |
| 23 | `23_pipeline_razonamiento_es_150m.py` | Pipeline completo ≤150M (`148.7M`: hidden 896, 16 capas, 14/2 GQA, ffn 2432, seq 1024): `data → pretrain → sft → reason → export-gguf` | receta 22 + repo | `millm_es_150m_reason_fp16.pt` + `.gguf` (`q8_0`) | 1.5–2 h (A100) / 4–5 h (L4) por tramo | Corrida integral |

### Orden recomendado 1 → 23

1. **Preparación:** `01` → `02` → `03` → `17` (smoke opcional pero recomendado).
2. **Base:** `05` (2.500 pasos) → `06` (opcional, hasta 5.000 de 7.500). Descargá el export de 2.500 antes de `06` si lo querés conservar: `06` lo reescribe.
3. **Curaduría de código:** `04` (requiere `sft_chat.jsonl` de 02, extras de 03 y el pretrain de 05/06).
4. **Rama chat:** `07`.
5. **Especialista código 1:** `08` sobre `/content/millm_code`.
6. **Especialista código 2:** `09` → `10` sobre `/content/millm_code_grpo`.
7. **Razonamiento:** `11` y/o `12` sobre `/content/millm_reason`, partiendo del chat SFT.
8. **Ablaciones:** `13` → `14`, `15`; evaluar con `16`.
9. **Evaluación:** `16` con perfiles `general`, `codigo`, `razonamiento`.
10. **Fusión (en la PC):** descargar checkpoints y correr `18`, `19`, `20`; comparar con `16`.

> **Ojo con el orden:** `04` tiene número menor que `05`, pero exige que exista `out/millm_pretrain_fp16.pt`. Va **después** de 05/06.

### Work dirs en Colab

```text
/content/millm_studio/          paquete Python
/content/training_scripts/      recetas + _common.py
/content/mi_llm/                datos, tokenizer, pretrain y SFT chat
/content/millm_code/            rama code1 (staging de 04 + SFT de 08)
/content/millm_code_grpo/       rama code2 (SFT de 09 + GRPO de 10)
/content/millm_reason/          razonamiento (11 y 12)
/content/millm_abl_muon/        ablación control Muon+AdamW
/content/millm_abl_adamw/       ablación AdamW puro
/content/millm_abl_sin_qknorm/  ablación sin QK-Norm/z-Loss
/content/millm_abl_lr/          barrido de learning rate
/content/millm_smoke/           smoke test
/content/millm_eval/            staging de evaluación
/content/reportes/              informes Markdown
```

### Mapa de fusión (Branch-Train-Merge)

```text
base  (/content/mi_llm/out/millm_pretrain_fp16.pt)
 ├─ chat   (/content/mi_llm/out/millm_sft_fp16.pt)                    <- 07
 │    ├─ reason_corto (/content/millm_reason/out/millm_reason_corto_fp16.pt)  <- 11
 │    └─ reason_largo (/content/millm_reason/out/millm_reason_largo_fp16.pt)  <- 12 (= "reason" en 18-20)
 ├─ code1  (/content/millm_code/out/millm_sft_fp16.pt)                <- 08
 ├─ code2  (/content/millm_code_grpo/out/millm_grpo_fp16.pt)          <- 09 + 10
 └─ ablaciones (/content/millm_abl_*/out/millm_pretrain_fp16.pt)      <- 13, 14, 15 (solo eval)
```

Nombres planos sugeridos al descargar:

| Token | Nombre local |
|---|---|
| `base` | `millm_pretrain_fp16.pt` |
| `chat` | `millm_sft_fp16.pt` |
| `code1` | `millm_code_sft_fp16.pt` |
| `code2` | `millm_code_grpo_fp16.pt` |
| `reason` / `reason_largo` | `millm_reason_largo_fp16.pt` |
| `reason_corto` | `millm_reason_corto_fp16.pt` |

## Fusión de especialistas (Branch-Train-Merge)

Entrenar ramas independientes desde la misma base y fusionarlas es más barato que un entrenamiento multiobjetivo, y permite comparar. Todo corre **local en la PC sin PyTorch** (`merge_models.py` usa NumPy, calcula en `float32`, guarda `fp16` y escribe `.partN`).

```powershell
$modelos = "$env:USERPROFILE\mi-llm-pro-53m\modelos_entrenados"

# 18 - Linear ponderada (los pesos se normalizan a suma 1)
python -m millm_studio merge --method linear `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" "$modelos\millm_code_grpo_fp16.pt" "$modelos\millm_reason_largo_fp16.pt" `
  --weights 0.40 0.25 0.20 0.15 --out "$modelos\millm_final_linear_fp16.pt" --chunk_mb 45

# 19 - SLERP (exactamente 2 checkpoints; --t de 0 a 1; cae a LERP si son colineales)
python -m millm_studio merge --method slerp `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" `
  --t 0.45 --out "$modelos\millm_slerp_chat_code_fp16.pt" --chunk_mb 45

# 20 - Task Arithmetic (--base obligatorio)
python -m millm_studio merge --method task_arithmetic `
  --base "$modelos\millm_pretrain_fp16.pt" `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" "$modelos\millm_code_grpo_fp16.pt" "$modelos\millm_reason_largo_fp16.pt" `
  --scales 0.50 0.40 0.40 0.25 --out "$modelos\millm_final_ta_fp16.pt" --chunk_mb 45

# TIES / DARE-TIES (poda de deltas redundantes)
python -m millm_studio merge --method dare_ties --base "$modelos\millm_pretrain_fp16.pt" `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" `
  --density 0.2 --drop_rate 0.1 --seed 42 --out "$modelos\millm_dare_ties_fp16.pt" --chunk_mb 45
```

Notas:

- `reason_largo` se entrenó desde `chat`, así que su delta ya incluye parte del cambio de chat (doble conteo intencional). Por eso la escala de `chat` (0.50) es mayor que la de `reason` (0.25).
- No uses como `--out` un checkpoint de entrada.
- Con `--chunk_mb 0` se omite la fragmentación.
- Evaluación local de las fusiones:

```powershell
python -m millm_studio eval --mode local --model_dir $modelos `
  --ckpts millm_final_linear_fp16.pt millm_slerp_chat_code_fp16.pt millm_final_ta_fp16.pt `
  --out_md "$modelos\eval_fusiones.md" --max_new_tokens 120
```

## Exportar a GGUF

```powershell
python -m millm_studio export-gguf --ckpt .\modelos\millm_final_linear_fp16.pt `
  --tokenizer .\modelos\tokenizer.json --out .\modelos\millm_es.gguf --quant q8_0
```

- Cuantizaciones: `f32`, `f16`, `q8_0`.
- Mapea `llama` (`use_qk_norm=False`) y `qwen3` (`use_qk_norm=True`, con `attn_q_norm` y `attn_k_norm`).
- Alineación a 32 bytes y metadatos `rope.scaling`; `inspect_gguf_header()` permite verificar el archivo.
- Resultado utilizable en `llama.cpp` (CPU, AVX2) para los presets `120M`/`250M`.

## Datasets y licencias

Verificado contra la API de Hugging Face (`cardData.license` + tags `license:<id>`) y la dataset card, al **2026-12-16**. "No declarada" **no** significa uso libre: significa que hay que confirmarla antes de un uso comercial o de redistribuir.

| Dataset | Uso | Licencia | Notas |
|---|---|---|---|
| `wikimedia/wikipedia` (`20231101.es`) | Pretrain ES (hasta `--wiki_mb`, default 220 MB) | `cc-by-sa-3.0` + `gfdl` | **CC BY-SA**: atribución y compartir igual si redistribuís texto derivado. |
| `FreedomIntelligence/alpaca-gpt4-spanish` | Pretrain ES + SFT ES (hasta 24.000 pares) | No declarada | El nombre sugiere salidas de GPT-4: revisar procedencia/uso comercial. |
| `bertin-project/alpaca-spanish` | Pretrain ES + SFT ES (hasta 20.000 filas) | `cc-by-4.0` | El card advierte que el dataset "cannot be used to create models that compete in any way against OpenAI". |
| `iamtarun/python_code_instructions_18k_alpaca` | Pretrain código + SFT (hasta 12.000 pares) | No declarada | Proviene de `sahil2801/code_instructions_120k` (ID que ya no resuelve). |
| `sahil2801/CodeAlpaca-20k` | Pretrain código + SFT (hasta 8.000 pares) | `cc-by-4.0` | Permisiva con atribución; card declara `language: en`. |
| `TokenBender/code_instructions_122k_alpaca_style` | Pretrain código (hasta 70.000 filas) + SFT (hasta 20.000) | `apache-2.0` | Uso comercial permitido conservando aviso de licencia/NOTICE. |
| `nickrosh/Evol-Instruct-Code-80k-v1` | Pretrain código (hasta 35.000 filas) + SFT (hasta 12.000) | `cc-by-nc-sa-4.0` | **No comercial** + compartir igual + atribución. Para uso comercial: excluir esta fuente o pedir autorización. |
| `HuggingFaceFW/fineweb-2` (`spa_Latn`, perfil v2) | Pretrain ES web (75 % del presupuesto) | `odc-by` | Requiere atribución al redistribuir o derivar. |
| `latam-gpt/es-ultrachat` (v2) | Pretrain ES + SFT ES (hasta 24.000 pares) | No declarada | Traducción automática de `HuggingFaceH4/ultrachat_200k`. |
| `latam-gpt/es-smoltalk` (v2) | Pretrain ES + SFT ES (hasta 24.000 pares) | No declarada | Traducción de las primeras 150k filas de `smoltalk`. |
| `OpenAssistant/oasst1` (v2, `lang == "es"`) | Pretrain ES + SFT ES (hasta 10.000 pares) | `apache-2.0` | Uso comercial permitido con avisos y atribuciones. |
| `OpenAssistant/oasst2` (v2, `lang == "es"`) | Pretrain ES + SFT ES (hasta 10.000 pares) | `apache-2.0` | Ídem. |
| `mariagrandury/SpanishCasualChat` (v2) | Pretrain ES + SFT ES casual (hasta 5.000 × 3) | `apache-2.0` | Dataset sintético generado por IA para diálogo casual. |

Otros datos que intervienen:

- `DEFAULT_HANDCRAFTED_QA` y `DEFAULT_CASUAL_ANCHORS_ES` (en `data_pipeline.py`): escritos en el proyecto, sin licencias de terceros.
- `--custom_jsonl`: pares que aporta quien usa el proyecto; la responsabilidad sobre su licencia es del usuario.

Resumen del pipeline: **pretrain** usa todas las fuentes para `data/pretrain_raw.txt` y luego `data/pretrain_tokens.bin`; **SFT** arma `data/sft_chat.jsonl` con los pares de español y código (con topes por fuente) más los propios.

> Esta tabla documenta lo que declara cada fuente al 2026-12-16 y no es asesoramiento legal. Las licencias cambian: revisá la card antes de publicar o usar comercialmente.

## Seguridad, rutas y configuración

- **Checkpoints:** todas las cargas usan `torch.load(..., weights_only=True)`; `numpy_engine.py` usa unpickler restringido con límites anti zip-bomb y validación de tensores.
- **Rutas sin usuario hardcodeado:** `Path.home()` + variables de entorno `MILLM_MODEL_DIR`, `MILLM_MODEL_DIRS` (`;` en Windows, `os.pathsep` en otros), `COLAB_EXE`. Un `--model_dir` / `--work_dir` explícito manda.
- **Exportación por partes:** `pretrain`, `sft`, `dpo`, `grpo`, `reason` y `merge` aceptan `--chunk_mb` (default `50`); `--chunk_mb 0` guarda solo el `.pt`. El SFT reinicia la acumulación de gradientes por época y guarda resume cada `--save_every` (default `200`).
- **Web UI solo local:** escucha en `127.0.0.1:7860`, valida JSON, `Host`/`Origin`, rangos de muestreo y que `ckpt` sea un nombre de archivo dentro de `model_dir`.
- **GRPO:** el verificador es una barrera de seguridad (AST + allowlist + subproceso aislado + timeout). No se afloja para "hacerlo pasar".
- **Repositorio sin binarios:** `.gitignore` excluye `*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.safetensors`, `*.part*`, `checkpoints/`, `out/`, `data/`, `modelos_locales/`, `tokenizer.json`.

## Comparativa con otras herramientas

Evaluación de las alternativas open source frente a un setup real: **PC Windows de 4 GB sin GPU**, Google Colab Pro y modelo propio desde cero.

| Herramienta | ¿Entrena desde 0? | Ventaja | Limitación para este setup | Veredicto |
|---|---|---|---|---|
| **MiniMind** | Sí (64M–145M) | PyTorch minimalista, fácil de leer | Tokenizador chino/inglés, sin Muon, sin QK-Norm, sin BTM ni motor offline | Superado por este proyecto |
| **nanochat** (Karpathy) | Sí (~561M) | Stack completo: tokenizer Rust, pretrain, SFT, RL, Web UI | Pensado para 8×H100 (~$100 por corrida) | Se adoptó su **Web UI local + enfoque limpio** |
| **modded-nanogpt** | Sí (124M GPT-2) | Velocidad récord de pretrain (Muon, QK-Norm, FP8/bf16) | Script de competencia multi-GPU, no un estudio conversacional en español | Se adoptaron **Muon + QK-Norm + z-Loss** |
| **LitGPT** (Lightning AI) | Sí | Framework modular sólido y ordenado | Más pesado de personalizar en T4 + 4 GB | Solo si escalás a servidores propios |
| **Torchtune** (Meta) | Principalmente fine-tuning | Recetas puras en PyTorch (FSDP2, `torch.compile`) | Orientado a adaptar Llama/modelos grandes existentes | Útil para afinar modelos ajenos |
| **Unsloth + TRL** | **No** (solo fine-tuning) | Kernels Triton: ahorra ~70–80 % de VRAM en SFT/DPO/GRPO | No entrena desde pesos aleatorios | Solo si algún día afinás Qwen/Llama |
| **MiLLM-Studio** | **Sí (100 % desde cero)** | Tokenizer 16k ES+código, Muon+AdamW, QK-Norm, z-Loss, `uint16` sin padding, BTM, GRPO con 40 tareas, `/pensar`, `/debug`, motor NumPy offline, Web UI, GGUF | Entrena en GPU remota de Colab cuando hay que re-entrenar | **Ganador funcional**: resuelve entrenamiento en Colab + ejecución offline en 4 GB |

Ninguna alternativa traía juntas estas tres cosas: entrenamiento pesado en Colab, ejecución offline sin PyTorch y una UI web local.

## Rendimiento medido en una PC de 4 GB

Sobre `millm_pro_53m_final_fp16.pt` (`53.508.480` parámetros, `temperature=0.0`, `max_new_tokens=64`, `repetition_penalty=1.15`), sin PyTorch ni Colab:

| Modo NumPy | Carga | RAM en uso (RSS) | Pico | Velocidad CPU | Respuesta observada (`sumar`) |
|---|---:|---:|---:|---:|---|
| **`fp32`** (recomendado) | `3,94 s` | **`238,7–244,0 MB`** | `354,9 MB` | **`3,44–3,62 tok/s`** | `def sumar(a, b): return a + b` (`#01 '```' 88,2%`, `#02 'python' 99,7%`, `#05 ' sum' 74,0%`) |
| **`int8`** (mínima RAM) | `10,57 s` | **`84,7–92,1 MB`** | `271,7 MB` | `1,08–1,13 tok/s` | `def sumar(a, b): return a + b` (`#01 '```' 87,9%`, `#02 'python' 99,7%`, `#05 ' sum' 74,1%`) |

> Nota honesta: en `temp=0.0` greedy con `repetition_penalty=1.15`, el prompt del bucle `1..5` produjo `range(1, 11)`; con `temp=0.5` en Colab acertó `range(1, 6)`. `fp32` es más de 3× más rápido que `int8` y usa apenas ~244 MB, por eso es el modo por defecto; usá `--int8` si tenés muchos programas abiertos.

## Registro de una corrida real

Corrida nocturna completa con `MiLLM-Studio v1.2` en **Colab Pro, Tesla T4 High-RAM** (`Usage rate: 2.17/hr`). Se conserva como referencia de qué esperar. Los presupuestos actuales son `45 MB por fuente` para el tokenizador y `≤ 50 MB` por fragmento (configurable con `--chunk_mb`).

- **GPU:** la cascada probó `G4`, `A100 --high-mem` y `L4` (las tres devolvieron `HTTP 503` por capacidad); se usó `T4 High-RAM`. Como `88M` tardaba demasiado en T4, se adaptó la arquitectura a **`53.508.480` parámetros** con v2 completa.
- **Desde cero:** pesos aleatorios y tokenizador BPE propio de `16.384` tokens entrenado sobre `60 MB` de español + `60 MB` de código.
- **Corpus:** `580,0 MB` de texto → **`160.567.427` tokens** sin padding, más `85.344` pares SFT en español y `113.943` de código.
- **Pre-entrenamiento (Muon + AdamW):** `3.500` pasos (`~114,69M` tokens) en `113,5 min`; `loss` de `7,2039` (paso 100) a **`2,4422`** (paso 3500), a `~16.862 tok/s`.
- **Branch-Train-Merge:** dos especialistas de `1.400` pasos SFT cada uno:
  - `spec_es`: `val_es = 2,1874`, `val_code = 1,0305` (`15,0 min`)
  - `spec_code`: `val_es = 2,9477`, `val_code = 0,8449` (`16,7 min`)
  - `merge_linear` (0.55/0.45): `2,3520 / 0,9079`, **combined `1,6299` (ganador)**
  - `merge_slerp`: `2,3715 / 0,8955`, combined `1,6335`
  - `merge_task`: `2,5017 / 0,9287`, combined `1,7152`
  - Base antes de especializar: combined `1,5679`
- **GRPO (40 tareas):** `64` pasos × `6` rollouts sobre las `32` de entrenamiento. En `es_primo`, recompensa media `0,681` → **`0,894`** (`max_rew = 1.000`). En las `8` tareas reservadas: `avg_reward` `0,1625` → `0,1652`, `pass@1`/`pass@4` en `0 %`. En 8 prompts abiertos, el checkpoint `grpo` logró la mayor diversidad léxica (`distinct_2 = 0,884`, `67,1 tok/s`, `max_repeat = 3`) sin degradar validación (`val_es = 2,3643`), y fue promovido a `millm_pro_53m_final_fp16.pt`.
- **Costo:** ~`6,4` compute units de `396,5` (saldo final `390,13`); Colab apagado (`Active assignments: 0`, `Usage rate: 0.00/hr`).
- **Calidad real:** responde código sencillo exacto y frases fluidas en español; con 53,5M y ~2,6 h **inventa hechos generales** y falla lógica compleja.

## Roadmap

**v1.3.0 (implementado)**

1. **TIES y DARE-TIES** (`merge_models.py`): métodos en la ruta NumPy y PyTorch, helpers puros (`ties_merge_arrays`, `dare_ties_merge_arrays`), flags `--density`, `--drop_rate`, `--seed`, `--scales` con validación estricta.
2. **Exportador GGUF v3** puro Python/NumPy: alineación a 32 bytes, `f32`/`f16`/`q8_0`, mapeo `llama`/`qwen3`, metadatos `rope.scaling` e inspector de cabecera.
3. **LoRA y contexto largo:** `rope_scaling_factor` retrocompatible en `MiLLMConfig`, `precompute_rope` y `_precompute_rope`; `LoRALinear`, `inject_lora`, `merge_lora_weights`, `extract_lora_state_dict`, `save/load_lora_adapter` con imports perezosos; SFT con `--lora_rank` y `--lora_alpha`.
4. **Pipeline v2, `--init_from`, `bf16` y `torch.compile`:** `data --profile v2` con FineWeb-2, UltraChat/SmolTalk ES, OASST ES y anclas casuales; `--dtype auto|fp16|bf16` (sin `GradScaler` en bf16) y `--compile`.
5. **DPO y `upload_chunked` seguro:** subcomando `dpo` con starter set en español y `--data` JSONL; subida por fragmentos con reintentos, timeout y SHA-256 remoto.
6. **Empaquetado limpio:** `.gitignore` estricto, `pyproject.toml`, CI en GitHub Actions y versión `1.3.0`.

**Próximos pasos (v1.4+)**

- Cuantización GGUF `Q4_K_M` / `Q5_K_M` pura Python/NumPy y benchmarks automáticos con `llama-cli` en CPU.
- Soporte multi-turno nativo en `train_dpo.py` con enmascaramiento por turno.
- Escalado de recetas a `88M` y `125M` con contexto `2048+` (`--init_from`, `--rope_scaling_factor`, `bf16` en L4/A100).
- Recetas dedicadas en `training_scripts/` para perfil `v2`, SFT LoRA, DPO y fusión `dare_ties`.

## Skills de agente

El repo incluye dos skills en `.agents/skills/` para agentes de código (OpenCode, Antigravity):

| Skill | Para qué |
|---|---|
| `millm-training-recipes` | Crear/modificar recetas `NN_*.py`, validarlas contra el `--help` real (`validate_training_scripts.py`) y mantener el contrato de CLI (`dump_cli_contract.py`). |
| `millm-colab-trainer` | Dimensionar modelos (`calc_millm_budget.py`), operar Colab Pro y evitar anti-patrones ya observados (SFT multi-turno, TIES, temperatura). |

La skill de recetas es la que usa el CI para verificar que ningún script llame a flags inexistentes.

## Pruebas y CI

```powershell
python -m unittest discover -s tests -v
```

El workflow `.github/workflows/ci.yml` corre en Ubuntu con Python 3.12:

1. `python -B -m compileall -q millm_studio tests training_scripts`
2. `python -B -m unittest discover -s tests -v`
3. `validate_training_scripts.py --repo .` (dry-run de las 23 recetas contra el `--help` real)
4. `dump_cli_contract.py --repo . --check` (contrato de CLI actualizado)

Verificación local de las recetas:

```powershell
python -B -m py_compile training_scripts\_common.py training_scripts\01_preparar_entorno.py
python -B training_scripts\05_pretrain_base_53m.py --dry_run
python -B .agents\skills\millm-training-recipes\scripts\validate_training_scripts.py --repo .
```

## Problemas frecuentes

| Síntoma | Causa / solución |
|---|---|
| `Backend returned HTTP 503` al crear sesión | Falta cupo para esa GPU: probá `--gpu T4 --high-mem` o `--gpu T4` con `COLAB_CLI_ASSIGN_RETRIES=1`. |
| `HTTP 412` al abrir sesiones | Límite de sesiones simultáneas de Colab Pro: tandas de 2 y apagar las que terminan. |
| `No such option: -c` en `colab exec` | `google-colab-cli` no tiene `-c`: mandá Python por `stdin` (pipe) o con `-f archivo.py`. |
| Se cortó Colab a mitad de entrenamiento | Reabrí la sesión y repetí el mismo comando: `pretrain` y `sft` retoman del resume. `grpo`, `reason` y ablaciones arrancan de cero. |
| `CUDA out of memory` en T4 | Bajá `--batch_size` a la mitad y duplicá `--grad_accum` (mismo batch efectivo). |
| `loss: nan` o `inf` | Cortá y bajá `--lr` a la mitad; no sigas gastando GPU. |
| `Clase no permitida en checkpoint .pt` en NumPy | Un script externo guardó objetos/dataclasses en el `.pt`. Guardá con `torch.save({"config": dict_plano, "model": state_dict_fp16_cpu, "step": int}, path, _use_new_zipfile_serialization=True)`. |
| Un `.md` bajado de Colab aparece como JSON/notebook | La API de Jupyter convierte `.md`: guardalo como `.txt` o renombralo. |
| `--perfil` no reconocido en `millm_studio eval` | `--perfil` es de la receta `16_eval_comparativo.py`; en `eval` usá `--prompts`. |
| Faltan checkpoints al fusionar | La receta 18/19/20 exige todos sus tokens en `--work_dir`: descargá la rama o ajustá `--ckpts`/`--weights`/`--scales` (misma cantidad). |
| `download_chunked` falla por SHA-256 | El helper borra el archivo y lanza `ValueError`: repetí la descarga y revisá `num_parts`. |
| Un `--dry_run` "pasa" pero el comando real falla | El dry-run solo avisa de faltantes: corré la receta real y verificá `RECETA_OK NN` y sus salidas. |
| `colab.exe` no encontrado | Definí `COLAB_EXE` con la ruta completa. |
| Mucha RAM al abrir el modelo | `--int8` (~92 MB) en lugar de `fp32` (~244 MB). |

## Licencia y créditos

**Código:** licencia **MIT** (ver [`LICENSE`](./LICENSE)). Podés usar, copiar, modificar, publicar, distribuir, sublicenciar y vender copias del código, incluso con fines comerciales, siempre que conserves el aviso de copyright y la licencia. El software se entrega "tal cual", sin garantía de ningún tipo.

**Datasets:** la licencia MIT del código **no** cubre los datos. Cada dataset conserva la suya (ver [Datasets y licencias](#datasets-y-licencias)): hay fuentes sin licencia declarada y una **no comercial** (`nickrosh/Evol-Instruct-Code-80k-v1`). Revisalas antes de redistribuir el corpus o usar los modelos con fines comerciales.

**Pesos:** los checkpoints entrenados no se versionan en este repo (`.gitignore` los excluye). Si publicás un modelo, revisá las licencias del corpus que lo originó.

**Inspiración y referencias:** MiniMind (`jingyaogong/minimind`), nanoGPT / modded-nanogpt, nanochat (Andrej Karpathy), `google-colab-cli` y el ecosistema `llama.cpp` (formato GGUF). Las ideas se reescribieron desde cero para español, código y hardware de 4 GB.
