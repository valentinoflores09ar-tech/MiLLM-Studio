# MiLLM-Studio

Entorno completo, modular y transparente construido **100 % desde cero en PyTorch y NumPy puros** para diseñar, tokenizar, pre-entrenar, afinar (SFT completo o **LoRA**), alinear preferencias (**DPO** y **GRPO**), fusionar especialistas (**Linear / SLERP / Task Arithmetic / TIES / DARE-TIES**), evaluar calidad real (`val_bpb` + rúbrica `golden`), exportar a **`.safetensors`** y **GGUF v3** (`llama.cpp` / **Ollama**), y chatear offline en terminal o navegador con tu propio modelo de lenguaje en **español y programación** (`MiLLM-ES`), pensando en el binomio **PC de 4 GB de RAM + Google Colab**.

---

## Visión, arquitectura y transparencia técnica

- **Visión del proyecto:** `MiLLM-Studio` es una plataforma abierta de ingeniería de modelos fundacionales construida **100 % desde cero** (sin pesos heredados) para dominar cada capa del stack LLM: tokenizador Byte-Level BPE nativo en Rust (`crates/millm-tokenizer/`), arquitectura moderna con `GQA` / `RoPE` / `YaRN` / `SwiGLU` / `RMSNorm` / `QK-Norm` / `z-Loss` / `SparseMoE`, optimizador híbrido `Muon + AdamW`, pre-entrenamiento `uint16` sin padding, `SFT`/`LoRA`, `DPO`, `GRPO` verificable, razonamiento `<think>`, fusión *streaming* (`Linear`/`SLERP`/`Task Arithmetic`/`TIES`/`DARE-TIES`), exportación `.safetensors` + GGUF v3 y servidor nativo en Rust (`crates/millm-studio/`).
- **Transparencia científica por escala:** la capacidad real de un modelo depende directamente de su presupuesto de parámetros, tokens limpios y post-entrenamiento. Hoy los pesos chicos verificados (`53.5M–150M`) sirven para validar ablaciones, diálogo cotidiano y funciones cortas en Python; a partir de ahí el proyecto escala sistemáticamente hacia `250M`, `SparseMoE` con contexto largo `YaRN`, y arquitecturas frontera nivel **DeepSeek (`1B → 7B+ MoE` con MLA y agentes nativos)** documentadas en [ROADMAP.md](./ROADMAP.md).

---

## Quick Start (10 minutos)

### Opción A — Entrenar en la nube (ruta oficial recomendada)

Abrí el notebook autónomo **[notebooks/MiLLM_Studio_Colab.ipynb](./notebooks/MiLLM_Studio_Colab.ipynb)** directamente en Google Colab. Ejecuta paso a paso la preparación de datos + split held-out, tokenizador BPE, entrenamiento, evaluación y exportación a `.safetensors` / GGUF sin depender de herramientas externas de terceros.

### Opción B — Chatear offline en tu PC (sin PyTorch, solo NumPy)

Requisitos mínimos locales: **Python >= 3.10** y **`numpy >= 1.24`** (`tokenizers` opcional solo para decodificar/tokenizar si usás el motor Python local).

- **Windows (PowerShell / doble clic):**
  ```powershell
  # Web UI local estilo nanochat en http://127.0.0.1:7860 (o doble clic en start_web_ui.bat)
  python -m millm_studio ui

  # Chat interactivo en terminal con /pensar y /debug (o doble clic en start_chat.bat)
  python -m millm_studio chat --mode auto --debug
  ```
- **Linux / macOS / WSL:**
  ```bash
  chmod +x start_chat.sh start_web_ui.sh
  ./start_web_ui.sh
  ./start_chat.sh --debug
  ```

### Opción C — Exportar a `.safetensors`, correr en Ollama (GGUF) y evaluar calidad

```bash
# 1. Convertir checkpoint .pt a .safetensors seguro (sin pickle)
python -m millm_studio export-safetensors --ckpt ./modelos/millm_pro_53m_final_fp16.pt --out ./modelos/millm_pro_53m.safetensors --dtype f16

# 2. Exportar a GGUF v3 + Modelfile listo para Ollama
python -m millm_studio export-gguf --ckpt ./modelos/millm_pro_53m.safetensors --tokenizer ./modelos/tokenizer.json --out ./modelos/millm-es.gguf --quant q8_0 --modelfile ./modelos/Modelfile
ollama create millm-es -f ./modelos/Modelfile
ollama run millm-es

# (Opcional) Verificar paridad numérica entre motor NumPy y GGUF / llama.cpp
python tools/verify_gguf_parity.py --help

# 3. Evaluar calidad real (20 prompts golden con rúbrica + val_bpb en split held-out)
python -m millm_studio eval --mode numpy --model_dir ./modelos --ckpts millm_pro_53m.safetensors --golden --val_bin ./data/val_tokens.bin --val_meta ./data/val_meta.json --out_md reporte_eval.md
```

---

## Tabla honesta de presets y RAM pico real

Cifras exactas calculadas con [calc_millm_budget.py](./.agents/skills/millm-colab-trainer/scripts/calc_millm_budget.py) para `MiLLM` (embeddings compartidos con `lm_head`, `QK-Norm` activo):

| Preset | Parámetros exactos | Arquitectura (`h / L / heads:kv / ffn / vocab / seq`) | Peso disco (`fp16` / `GGUF q8_0` / `Q4 est.`) | KV-cache `@seq` (`fp32` / `int8`) | ¿Entra en PC de **4 GB**? | GPU recomendada (Colab) |
| :--- | ---: | :--- | :--- | ---: | :--- | :--- |
| **`53.5M`** | `53,508,480` | `640 / 10 / 10:2 / 1728 / 16.384 / 512` | `102.1 MB` / `54.1 MB` / `29.6 MB` | `5.0 / 2.5 MiB` | **Sí, completo:** inferencia `fp32` (~`239–244 MB` RSS, pico `355 MB` medido), `int8` (~`85–92 MB` RSS, pico `272 MB`) y **merge BTM local** (`204.1 MB` en `fp32` por rama) | `T4` (`fp16`, ~`2.8 cu/h` con High-RAM) |
| **`88M`** | `85,741,824` | `768 / 12 / 12:2 / 2048 / 16.384 / 1024` | `163.5 MB` / `86.7 MB` / `47.4 MB` | `12.0 / 6.0 MiB` | **Inferencia OK** (`int8`, `GGUF q8_0` o `fp32` justo); merge multi-rama queda muy apretado (`327.1 MB` en `fp32` por rama) | `L4` o `T4` con `--grad_checkpoint` |
| **`120M`** | `122,710,784` | `768 / 16 / 12:4 / 2304 / 16.384 / 1024` | `234.1 MB` / `124.1 MB` / `67.9 MB` | `32.0 / 16.0 MiB` | **Solo inferencia cuantizada** (`GGUF Q4/q8_0` o NumPy `int8`). **NO** entra el merge multi-rama `fp32` | `A100` (`~45–70 min/5k`) o `L4` (`~2.5–3.5 h/5k`) con `bf16` + `--grad_checkpoint` |
| **`150M`** | `148,667,264` | `896 / 16 / 14:2 / 2432 / 16.384 / 1024` | `283.6 MB` / `150.3 MB` / `82.2 MB` | `16.0 / 8.0 MiB` | **Solo inferencia cuantizada** (`GGUF Q4/q8_0` o NumPy `int8`). **NO** entra el merge multi-rama `fp32` | `A100` (`~50–80 min/5k`) o `L4` (`~3–4 h/5k`) con `bf16` + `--grad_checkpoint` |
| **`250M`** | `246,982,016` | `1024 / 19 / 16:4 / 2816 / 32.000 / 2048` | `471.1 MB` / `249.7 MB` / `136.6 MB` | `76.0 / 38.0 MiB` | **Solo `GGUF Q4` (~`137 MB`)** con margen ajustado; recomendado **8–16 GB RAM** | `A100` (`bf16` + `--grad_checkpoint` + `--compile` + backup Drive) |

> **Advertencia importante sobre memoria de fusión (`merge`) en PCs de 4 GB:**
> - En **4 GB de RAM**, el tamaño **`53.5M`** entra completo (inferencia `int8`/`fp32` y fusión BTM).
> - **`120M–150M`** entra en 4 GB **solo para inferencia cuantizada** (`GGUF Q4`/`q8_0` o NumPy `int8`).
> - **La fusión multi-rama en NumPy `fp32` para `120M–250M` NO entra en 4 GB:** `merge_checkpoints_numpy` carga en memoria los tensores de todas las ramas (más el modelo base y el resultado) en `float32` (`468–942 MB` por checkpoint × varios modelos + overhead del SO). Corré esos merges en **Google Colab** o en un equipo de **8–16 GB**, hasta que la **Fase 2 (v2.0 en Rust)** incorpore merge *streaming* tensor-a-tensor en `< 200 MB` de RAM.

---

## Estado de funcionalidades

| Estado | Área / Módulos | Detalle |
| :--- | :--- | :--- |
| **Estable** | Core, datos y tokenizador | Arquitectura `MiLLM` v1/v2/v3 (`model.py`), tokenizador BPE propio (`16.384` tokens ES+Código), pipeline `data` v1/v2 con split held-out (`--val_mb`, `val_tokens.bin`, `val_meta.json`), pretrain `Muon + AdamW` (`fp16`/`bf16`, `--grad_checkpoint`, `--compile`, `metrics.jsonl`), SFT completo y LoRA (`--lora_rank`). |
| **Estable** | Inferencia offline, UI y formatos | Motor NumPy (`numpy_engine.py` en `fp32`/`int8` leyendo `.pt` y `.safetensors`), `safetensors_io.py` (`export-safetensors`), `export_gguf.py` (`f32`/`f16`/`q8_0`, `--modelfile`, `--chunk_mb`), paridad `tools/verify_gguf_parity.py`, `eval` (`--golden` + `val_bpb`), Web UI local (`127.0.0.1:7860`), Chat CLI (`--mode auto`, UTF-8 streaming, `/debug`, `/pensar`), dashboard `watch`, lanzadores `.bat`/`.sh` y notebook `notebooks/MiLLM_Studio_Colab.ipynb`. |
| **Experimental** | Post-entrenamiento avanzado y Colab CLI | DPO (`dpo`), GRPO con verificador AST en 40 tareas Python (`grpo`), SFT de razonamiento `<think>` estilo R1 (`reason`), fusión multi-rama (`merge`: Linear, SLERP, Task Arithmetic, TIES, DARE-TIES — estable en `53.5M`, experimental en `120M–250M` por RAM), recetas `120M–250M` y ablaciones (`training_scripts/21`–`24`), automatización remota vía `colab_runner.py`. |
| **Beta (`v2.0 Rust` + Fase 4/6)** | Estudio & tokenizador en Rust + MoE/YaRN | Workspace en [crates/](./crates/) (`millm-studio` + `millm-tokenizer`, verificado con `fmt=0`, `clippy=0`, `16/16` tests) compilado en nube vía [.github/workflows/rust-release.yml](./.github/workflows/rust-release.yml): servidor OpenAI `/v1/*` con API Keys SHA-256, merge BTM *streaming* (`memmap2` en `< 200 MB`), Web UI embebida, X-Ray Inspector, Split Compare, tokenizador BPE nativo, además de `SparseMoE`, `RoPE YaRN` y KV-cache `int8` (`--kv-int8`) en `model.py`. Ver [ROADMAP.md](./ROADMAP.md). |

> **Nota transparente sobre `google-colab-cli`:**
> `google-colab-cli` es una herramienta externa **de terceros no oficial** que puede romperse ante cambios de Google Colab o devolver `HTTP 503`/`412` por disponibilidad o límite de sesiones. La **ruta oficial y estable** para entrenar en la nube es el notebook autónomo **[notebooks/MiLLM_Studio_Colab.ipynb](./notebooks/MiLLM_Studio_Colab.ipynb)** abierto directamente en Google Colab; `millm_studio/colab_runner.py` se mantiene como ayuda opcional/experimental para automatización por CLI.

---

## Mejoras principales incluidas desde cero

1. **Tokenizador Byte-Level BPE propio (`16.384` tokens):** entrenado específicamente sobre español y código (muestreando hasta `45 MB` por fuente).
2. **Arquitectura `MiLLM` v1/v2/v3 (`millm_studio/model.py`):** Decoder Transformer con RoPE (y escalado de contexto `rope_scaling_factor`), Grouped-Query Attention (GQA), SwiGLU, RMSNorm, **QK-Norm**, **z-Loss**, soporte AMP `bf16`/`fp16` (`--dtype`), `--grad_checkpoint`, `--compile`, `--init_from` y caché KV. Retrocompatible con checkpoints v1 (`use_qk_norm=False`).
3. **Optimizador híbrido `Muon + AdamW` (`millm_studio/muon.py`):** actualizaciones ortogonalizadas mediante Newton-Schulz (`Muon`) en matrices 2D ocultas y `AdamW` en embeddings y normas.
4. **Pre-entrenamiento `uint16` sin padding y métricas reales (`metrics.py`):** empaqueta millones de tokens en binario `uint16`, separa un split held-out (`--val_mb`, default `2.0` MB) y registra `val_loss`, `val_ppl` y `val_bpb` (bits por byte, invariante al vocabulario) en `out/metrics.jsonl`.
5. **Evaluación con calidad real (`millm_studio/benchmark.py` + `eval/golden_prompts.json`):** `millm_studio eval --golden --val_bin ...` combina velocidad (`tok/s`), diversidad (`distinct-2`), `val_bpb`/`val_ppl` y **20 prompts fijos** verificados con rúbrica (`keywords`, `python_tests` en sandbox AST y `regex_answer`).
6. **Safetensors puro Python/NumPy (`millm_studio/safetensors_io.py`):** lectura/escritura segura sin `pickle` ni PyTorch (`export-safetensors`), con validación estricta de cabecera/offsets y soporte integrado en `numpy_engine.py`, `web_ui.py`, `merge_models.py` y `export_gguf.py`.
7. **Exportador GGUF v3 + Ollama (`millm_studio/export_gguf.py`):** convierte `.pt` o `.safetensors` + `tokenizer.json` a GGUF v3 (`f32`, `f16`, `q8_0`) mapeando `llama` (`use_qk_norm=False`) y `qwen3` (`use_qk_norm=True`), con `--modelfile <ruta>` para `ollama create` y `--chunk_mb`. Verificación de paridad en `tools/verify_gguf_parity.py`.
8. **Auto-práctica RL (`GRPO`, `grpo_tasks.py`), LoRA (`lora.py`), DPO (`train_dpo.py`) y Razonamiento R1 (`reasoning.py`):** 40 tareas Python en español en verificador AST aislado, LoRA liviano (`--lora_rank`), alineación DPO, bloques `<think>...</think>` (`/pensar`) e inspector Top-3 por token (`/debug`).
9. **Fusión BTM (`millm_studio/merge_models.py`):** Linear Soup, SLERP, Task Arithmetic, **TIES** y **DARE-TIES** (`--density`, `--drop_rate`, `--seed`) en PyTorch o NumPy offline.
10. **Interfaz Web Local (`web_ui.py`) y Chat CLI (`chat_cli.py`):** servidor local en `127.0.0.1:7860` con validaciones de seguridad (`Content-Type`, `Host`/`Origin`, rangos de muestreo y `ckpt` acotado a `model_dir`), streaming UTF-8 incremental y resolución portable vía `Path.home()`, `MILLM_MODEL_DIR` y `MILLM_MODEL_DIRS`.

---

## Estructura del proyecto

```text
MiLLM-Studio/
├── README.md
├── LICENSE                       # Licencia MIT y cláusula estándar de exención de responsabilidad
├── ROADMAP.md                    # Estado Fases 1–6 y plan futuro v2.1/v2.2 + estándar DeepSeek
├── pyproject.toml                # Empaquetado PEP 621 (dependencia runtime mínima: numpy)
├── .gitignore                    # Excluye .pt, .gguf, .safetensors, .part*, out/, checkpoints/
├── .github/workflows/
│   ├── ci.yml                    # CI Ubuntu: compileall (incl. tools), unittest, validate_training_scripts
│   └── rust-release.yml          # CI & Release Rust: millm.exe (portable/AVX2) y millm-tokenizer.exe
├── DATASETS_LICENSES.md          # Licencias verificadas de los datasets (perfiles v1 y v2)
├── crates/
│   ├── millm-studio/             # Servidor OpenAI, merge BTM streaming, X-Ray, Web UI embebida
│   └── millm-tokenizer/          # Tokenizador Byte-Level BPE nativo en Rust (train/encode/decode/info)
├── notebooks/
│   └── MiLLM_Studio_Colab.ipynb  # Notebook autónomo oficial para entrenar/exportar en Colab
├── eval/
│   └── golden_prompts.json       # 20 prompts fijos con rúbrica (chat, código Python, lógica, ES)
├── tools/
│   └── verify_gguf_parity.py     # Verificación de paridad NumPy vs GGUF / llama.cpp
├── legacy/                       # Código histórico archivado (no importado)
├── training_scripts/             # 42 recetas de entrenamiento (ver training_scripts/README.md)
├── start_chat.bat                # Lanzador Windows chat terminal (--mode auto)
├── start_web_ui.bat              # Lanzador Windows Web UI local
├── start_chat.sh                 # Lanzador Linux/macOS/WSL chat terminal (LF)
├── start_web_ui.sh               # Lanzador Linux/macOS/WSL Web UI local (LF)
├── millm_studio/
│   ├── __init__.py               # __version__ = "1.4.0"
│   ├── __main__.py
│   ├── cli.py                    # CLI unificada: python -m millm_studio <comando>
│   ├── model.py                  # Arquitectura MiLLM v1/v2/v3 (GQA + RoPE/scaling + SwiGLU + QK-Norm + z-Loss)
│   ├── lora.py                   # LoRA liviano (LoRALinear, inject, merge, save/load adapter)
│   ├── safetensors_io.py         # Lectura/escritura .safetensors puro Python/NumPy
│   ├── numpy_engine.py           # Motor de inferencia offline sin PyTorch (fp32 / int8)
│   ├── export_gguf.py            # Exportador GGUF v3 puro Python/NumPy (f32 / f16 / q8_0 + Modelfile)
│   ├── metrics.py                # val_bpb, val_ppl, evaluación held-out y metrics.jsonl
│   ├── muon.py                   # Optimizador híbrido Muon + AdamW
│   ├── tokenizer_train.py        # Entrenamiento de tokenizador BPE propio
│   ├── data_pipeline.py          # Recolección (--profile v1|v2), empaquetado uint16 y split --val_mb
│   ├── train_pretrain.py         # Pre-entrenamiento reanudable + registro en metrics.jsonl
│   ├── train_sft.py              # Ajuste fino conversacional (completo o LoRA)
│   ├── train_dpo.py              # Alineación DPO (Direct Preference Optimization)
│   ├── train_grpo.py             # Auto-práctica RL (GRPO) con verificador Python real
│   ├── train_reasoning.py        # Entrenamiento estilo R1 (<think>...</think>)
│   ├── reasoning.py              # Parser <think>, formato visible e inspector token-a-token
│   ├── grpo_tasks.py             # Banco de 40 tareas Python en español (4 tiers)
│   ├── merge_models.py           # Fusión BTM (Linear, SLERP, Task Arithmetic, TIES, DARE-TIES)
│   ├── benchmark.py              # Evaluación (tok/s, distinct-2, val_bpb y --golden)
│   ├── tui_dashboard.py          # Dashboard ASCII en terminal para logs de entrenamiento
│   ├── colab_runner.py           # Runner opcional para google-colab-cli (experimental)
│   ├── chat_cli.py               # Chat interactivo con /pensar, /debug y backend NumPy/Colab
│   └── web_ui.py                 # Servidor web local 100 % stdlib + UI estilo nanochat
└── tests/                        # Pruebas unitarias (stdlib unittest)
```

Para correr la suite de pruebas local:

```powershell
python -B -m unittest discover -s tests -v
```

---

## Datasets y licencias

`millm_studio/data_pipeline.py` descarga datasets públicos de Hugging Face en streaming (`load_dataset(..., streaming=True)`): en `--profile v1` (default) usa Wikipedia ES + Alpaca ES + código; en `--profile v2` usa `HuggingFaceFW/fineweb-2` (`spa_Latn`), `latam-gpt/es-ultrachat`, `latam-gpt/es-smoltalk`, `OpenAssistant/oasst1` y `oasst2` (español), `mariagrandury/SpanishCasualChat` y anclas casuales. El tokenizador BPE muestrea como máximo **45 MB por fuente**, y cada dataset tiene su licencia verificada documentada en **[DATASETS_LICENSES.md](./DATASETS_LICENSES.md)**: revisala siempre antes de redistribuir corpus o usar modelos derivados con fines comerciales (hay fuentes sin licencia declarada y una con cláusula **no comercial**).

## Seguridad, rutas y configuración

- **Checkpoints:** preferí `.safetensors` (`export-safetensors`) para compartir e inspeccionar pesos sin código ejecutable; las cargas `.pt` usan `torch.load(..., weights_only=True)` o el unpickler restringido de `numpy_engine.py` con límites anti zip-bomb.
- **Rutas portables:** se resuelven con `Path.home()` y variables de entorno: `MILLM_MODEL_DIR`, `MILLM_MODEL_DIRS` y `COLAB_EXE` (`--model_dir` / `--work_dir` explícitos tienen prioridad).
- **Exportación por partes:** `pretrain`, `sft`, `dpo`, `grpo`, `reason`, `merge` y `export-gguf` soportan `--chunk_mb` (`50` MB por defecto; `0` desactiva `.partN`).
- **Web UI local:** escucha solo en `127.0.0.1:7860`, valida `Content-Type`, `Host`/`Origin`, rangos de muestreo y restringe `ckpt` a nombres de archivo dentro de `model_dir`.

---

## Licencia, Uso Responsable y Citación

- **Código fuente:** distribuido bajo licencia **MIT** ([LICENSE](./LICENSE)). El software se entrega *"tal cual"* (*"AS IS"*), sin garantías de ningún tipo ni responsabilidad de los autores por el uso que hagan terceros.
- **Uso responsable:** `MiLLM-Studio` provee herramientas de ingeniería, entrenamiento y evaluación de modelos de lenguaje y **no distribuye pesos ni corpus dañinos**. Cada usuario u organización que entrene, ajuste, publique o despliegue modelos derivados es exclusivo responsable de sus datasets, cumplimiento de licencias, evaluaciones de seguridad y usos finales.
- **Datasets y pesos entrenados:** los corpus descargados durante el entrenamiento están sujetos a las licencias individuales detalladas en [DATASETS_LICENSES.md](./DATASETS_LICENSES.md).

Si usás **MiLLM-Studio** en experimentos, clases o reportes técnicos, podés citarlo con:

```bibtex
@software{millm_studio_2026,
  author  = {Valentino and MiLLM-Studio Contributors},
  title   = {MiLLM-Studio: Entorno modular desde cero para entrenar, evaluar, fusionar y ejecutar LLMs en español y código},
  year    = {2026},
  version = {1.4.0},
  license = {MIT}
}
```
