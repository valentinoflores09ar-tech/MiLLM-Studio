# MiLLM-Studio

**Plataforma open-source completa para diseñar, tokenizar, pre-entrenar, alinear, fusionar, evaluar y ejecutar Modelos Fundacionales de Lenguaje (LLMs) 100 % desde cero en español y programación**, combinando investigación reproducible en **PyTorch + NumPy** con un estudio y tokenizador nativos en **Rust** (`millm.exe` y `millm-tokenizer.exe`), pensada para entrenar en la nube (**Google Colab** / GPU Cloud) y ejecutarse cómodamente desde una **PC de 4 GB de RAM sin tarjeta gráfica dedicada**.

---

## Tabla de Contenidos

1. [Visión, Arquitectura y Transparencia Científica](#1-visión-arquitectura-y-transparencia-científica)
2. [Inicio Rápido (Quick Start)](#2-inicio-rápido-quick-start)
3. [Arquitectura Interna al Detalle (`millm_studio/`)](#3-arquitectura-interna-al-detalle-millm_studio)
4. [Estudio Nativo en Rust (`millm.exe` y `millm-tokenizer.exe`) y Sistema BYOK](#4-estudio-nativo-en-rust-millmexe-y-millm-tokenizerexe-y-sistema-byok)
5. [Portal Web (`MiLLM-Web`) y Despliegue Público Gratuito](#5-portal-web-millm-web-y-despliegue-público-gratuito)
6. [Resultados Medidos y Diagnóstico Honesto de Modelos](#6-resultados-medidos-y-diagnóstico-honesto-de-modelos)
7. [Catálogo Completo de las 42 Recetas (`training_scripts/`)](#7-catálogo-completo-de-las-42-recetas-training_scripts)
8. [Hoja de Ruta Completa (Fases 1 a 8, Horizonte DeepSeek y Plan de Retome)](#8-hoja-de-ruta-completa-fases-1-a-8-horizonte-deepseek-y-plan-de-retome)
9. [Estructura del Proyecto, Archivo Histórico (`legacy/`) y Pruebas](#9-estructura-del-proyecto-archivo-histórico-legacy-y-pruebas)
10. [Datasets y Licencias Verificadas](#10-datasets-y-licencias-verificadas)
11. [Seguridad, Licencia MIT, Uso Responsable y Citación](#11-seguridad-licencia-mit-uso-responsable-y-citación)

---

## 1. Visión, Arquitectura y Transparencia Científica

La gran mayoría de los proyectos locales para IA se limitan a descargar un modelo ajeno ya entrenado y ponerle una pantalla encima. **`MiLLM-Studio` hace exactamente lo contrario:** construye **cada pieza del stack LLM desde cero, con código auditable, pesos 100 % propios y métricas científicas reproducibles**:

- **Tokenizador propio (`Byte-Level BPE`):** entrenado específicamente sobre español y código (hasta `45 MB` por fuente), tanto en Python como en binario nativo Rust (`crates/millm-tokenizer/`).
- **Arquitectura Transformer moderna desde cero (`millm_studio/model.py`):** Decoder con *Grouped-Query Attention* (`GQA`), rotaciones posicionales `RoPE` con escalado lineal y `YaRN`, activaciones `SwiGLU`, normalización `RMSNorm`, estabilidad **`QK-Norm` + `z-Loss`**, mezcla de expertos **`SparseMoE`** y soporte de caché KV cuantizada en `int8`.
- **Pipeline completo de entrenamiento y post-entrenamiento:** empaquetado binario `uint16` sin *padding*, optimizador híbrido **`Muon + AdamW`**, SFT conversacional multi-turno con máscara `-100`, **LoRA**, alineación por preferencias (**DPO**), aprendizaje por refuerzo verificable (**GRPO** con ejecución AST real en Python), razonamiento explícito **`<think>...</think>`** estilo R1 y fusión **Branch-Train-Merge (`BTM`)** (*Linear, SLERP, Task Arithmetic, TIES, DARE-TIES*).
- **Evaluación científica sin autoengaño:** split *held-out* determinístico de bytes (`--val_mb`), **`val_bpb`** (*bits per byte*, invariante al tamaño del vocabulario), `val_ppl`, rúbrica automatizada de `20` prompts fijos (`eval/golden_prompts.json`), `distinct-2` anti-repetición y verificación de paridad tensor a tensor contra **GGUF v3** (`llama.cpp` / Ollama).

### Transparencia científica por escala

La capacidad real de cualquier modelo de lenguaje depende directamente de tres variables físicas: **cantidad de parámetros**, **tokens limpios vistos en pre-entrenamiento** y **calidad del post-entrenamiento**:

- **Qué logramos hoy (`53.5M – 150M`, ~`200M–300M` tokens):** sirven para validar ablaciones en horas, correr **100 % offline en CPU de 4 GB de RAM**, resolver preguntas puntuales en español y generar funciones cortas de Python — todavía cometen errores en conversaciones largas o temas que exigen conocimiento enciclopédico profundo.
- **Hacia dónde escalamos:** siguiendo la progresión científica probada paso a paso (`88M → 250M–300M` en A100 con `2B–4B+` tokens → `SparseMoE 400M/100M` con `YaRN 16K` → horizonte **`1B → 7B+ MoE` estilo DeepSeek** con atención latente `MLA` y agentes con herramientas reales).

---

## 2. Inicio Rápido (Quick Start)

### Opción A — Entrenar en la nube en Google Colab (Ruta Oficial Recomendada)

1. Abrí el notebook autónomo **[notebooks/MiLLM_Studio_Colab.ipynb](./notebooks/MiLLM_Studio_Colab.ipynb)** directamente en Google Colab (con GPU `T4`, `L4` o `A100`).
2. Ejecutá las celdas paso a paso para:
   - Descargar y filtrar datos limpios + separar el conjunto de validación (`val_tokens.bin` y `val_meta.json`).
   - Entrenar el tokenizador Byte-Level BPE y pre-entrenar el modelo base (`Muon + AdamW`).
   - Aplicar SFT / LoRA / GRPO / DPO, correr el **Release Gate** (`eval --golden --val_bin`) y exportar automáticamente a **`.safetensors`** + **`GGUF v3`** (`Q8_0` + `Modelfile` + guía `Q4_K_M`).

> **Nota sobre `google-colab-cli`:** las herramientas CLI no oficiales de terceros pueden cortar el WebSocket en corridas largas o devolver `HTTP 503` por disponibilidad de GPUs. El notebook oficial es la ruta estable para cualquier usuario; `millm_studio/colab_runner.py` se mantiene como utilidad experimental para orquestación automatizada con respaldo de checkpoints por partes (`--chunk_mb`).

### Opción B — Chatear offline en tu PC (sin PyTorch, 4 GB de RAM)

Tenés dos caminos en local:

1. **Con `llama.cpp` (recomendado en CPU Windows/Linux para máxima velocidad):**
   - Convertí o descargá tu `.gguf` y ejecutá con `llama-cli` usando la plantilla de chat Jinja de MiLLM (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`), o levantá el servidor OpenAI compatible con `llama-server -m millm-es-v2-88m-q8_0.gguf --port 8081` para conectarlo a **`MiLLM-Web`**.
   - **Dato clave medido en CPUs sin AVX2 (`SSE3/SSSE3`):** `GGUF Q8_0` (~`100 MB` en `88M`) corre **3× más rápido** (`1.6–2.1 tok/s`) que `Q4_K_M` (`0.3–0.7 tok/s`), porque no paga costo de descompresión de 4 bits sin instrucciones AVX2.
2. **Con Python + NumPy puros (cero PyTorch, cero compiladores):**
   Requisitos locales: **Python `>= 3.10`** y **`numpy >= 1.24`** (`tokenizers` para codificar texto).
   - **Windows (PowerShell o doble clic):**
     ```powershell
     # Web UI local en http://127.0.0.1:7860 (o doble clic en start_web_ui.bat)
     python -B -m millm_studio ui

     # Chat interactivo en terminal con /pensar y /debug (o doble clic en start_chat.bat)
     python -B -m millm_studio chat --mode auto --debug
     ```
   - **Linux / macOS / WSL:**
     ```bash
     chmod +x start_chat.sh start_web_ui.sh
     ./start_web_ui.sh
     ./start_chat.sh --debug
     ```

### Opción C — Exportar `.safetensors`, `GGUF v3` (Ollama), Verificar Paridad y Evaluar

```powershell
# 1. Convertir checkpoint .pt a .safetensors seguro (sin pickle ni PyTorch al cargar)
python -B -m millm_studio export-safetensors --ckpt ./modelos/modelo.pt --out ./modelos/modelo.safetensors --dtype f16

# 2. Exportar a GGUF v3 + Modelfile listo para Ollama / llama.cpp
python -B -m millm_studio export-gguf --ckpt ./modelos/modelo.safetensors --tokenizer ./modelos/tokenizer.json --out ./modelos/millm-es-q8_0.gguf --quant q8_0 --modelfile ./modelos/Modelfile --chunk_mb 0
ollama create millm-es -f ./modelos/Modelfile
ollama run millm-es

# 3. Verificar paridad matemática tensor por tensor (arch=qwen3, umbral max_abs_diff < 0.02)
python -B tools/verify_gguf_parity.py --ckpt ./modelos/modelo.safetensors --tokenizer ./modelos/tokenizer.json --gguf ./modelos/millm-es-q8_0.gguf --quant q8_0

# 4. Evaluar calidad científica real (20 prompts golden + código AST + val_bpb + distinct-2)
python -B -m millm_studio eval --mode numpy --model_dir ./modelos --ckpts modelo.safetensors --golden --val_bin ./data/val_tokens.bin --val_meta ./data/val_meta.json --out_md reporte_eval.md
```

---

## 3. Arquitectura Interna al Detalle (`millm_studio/`)

### Cómo está construido el modelo (`millm_studio/model.py`)

Cada componente del Transformer fue elegido para maximizar la calidad por parámetro sin inflar la memoria de inferencia en PCs chicas:

1. **Tokenizador Byte-Level BPE (`16,384` o `32,000` tokens):**
   - Tokeniza cualquier carácter UTF-8 sin generar `<unk>` jamás (acentos, emojis, código Python/JS/HTML).
   - Tokens de control reservados para conversación estructurada: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, `<think>`, `</think>`.
2. **Atención con `GQA` (*Grouped-Query Attention*) + `QK-Norm`:**
   - Varios cabezales de consulta (*queries*, ej. `12`) comparten menos cabezales clave/valor (*KV heads*, ej. `2`). Eso recorta en **6×** el tamaño de la caché de conversación (*KV-cache*) frente a la atención tradicional, permitiendo correr en 4 GB RAM sin perder capacidad de cómputo.
   - **QK-Norm:** normaliza los vectores `Q` y `K` mediante `RMSNorm` antes del producto escalar, evitando picos de atención e inestabilidades numéricas al entrenar en `fp16`/`bf16` con *learning rates* agresivos.
3. **Posiciones relativas `RoPE` + extensión progresiva `YaRN`:**
   - Codifica distancia relativa entre palabras rotando los planos complejos de cada par de dimensiones. Soporta escalado de frecuencia `linear` y **`YaRN`** (con factores `--rope_scaling_type yarn --rope_scaling_factor ...`) para extender ventanas de `1,024` tokens hasta `4K → 16K → 32K+`.
4. **Bloques `SwiGLU` y variante `SparseMoE` (Fase 4):**
   - **Denso estándar:** MLP con compuerta `SwiGLU` (`SiLU(W_gate x) * (W_up x) -> W_down`).
   - **Disperso (`SparseMoE`):** activa solo el **`top-2` de 8 expertos SwiGLU** por token más pérdida auxiliar de balanceo estilo *Switch* (`--num_experts`, `--moe_top_k`, `--moe_aux_loss_weight`). Un modelo de ~`400M` parámetros totales gasta el cómputo CPU de solo ~`100M` activos por token.
5. **Pesos compartidos (*Tied Embeddings*) + `z-Loss`:**
   - La matriz de entrada (`tok_emb`) y la capa de salida (`lm_head`) comparten exactamente el mismo tensor, ahorrando millones de parámetros en modelos compactos.
   - **`z-Loss` (`1e-4 * mean(logsumexp(logits)^2)`):** estabiliza los logits evitando que crezcan sin control durante sesiones largas de pre-entrenamiento.
6. **Caché KV cuantizada (`--kv-int8`):**
   - Cuantización simétrica por fila en `int8` dentro del motor de inferencia para reducir a la mitad la memoria usada por contextos largos.

### Cómo aprende paso a paso (Pre-entrenamiento vs Post-entrenamiento)

El término **"entrenamiento"** engloba dos fases con objetivos completamente distintos:

| Fase | Qué lee el modelo | Qué optimiza | Qué consigue | Limitación si se omite |
| :--- | :--- | :--- | :--- | :--- |
| **1. Pre-entrenamiento** (`pretrain`, `~85–95 %` del tiempo) | Texto crudo empaquetado sin *padding* en `uint16` (`pretrain_tokens.bin`: web ES limpia, Wikipedia ES, código) | Predecir el siguiente token en cada posición (`CrossEntropy` + `z-Loss`) con **Muon** (Newton-Schulz sobre matrices 2D ocultas) + **AdamW** (embeddings y normas) | Absorbe gramática, vocabulario, sintaxis de programación y conocimiento general | Todavía **no sabe conversar ni responder preguntas**: ante `"tengo hambre"` tiende a continuar un relato en vez de ayudarte |
| **2. Post-entrenamiento (`SFT`, `LoRA`, `DPO`, `GRPO`, `Reason`)** | Diálogos estructurados (`<|user|>` → `<|assistant|>` → `<|end|>`) y pares de preferencia (`chosen` vs `rejected`) | **Máscara `-100`** en el prompt de sistema/usuario: la gradiente corrige **únicamente** la respuesta del asistente (o usa verificación real Python en `GRPO`) | Aprende tono útil, formato de respuesta, seguimiento multi-turno y cuándo frenar con `<|end|>` | Sin buen pre-entrenamiento previo, un SFT intenso hace que el modelo memorice muletillas y alucine cuando sale de su guion |

### Tabla honesta de presets y consumo real de memoria

Cifras exactas calculadas para `MiLLM` (`embeddings` compartidos con `lm_head`, `QK-Norm` activo):

| Preset | Parámetros exactos | Arquitectura (`h / L / heads:kv / ffn / vocab / seq`) | Peso disco (`fp16` / `GGUF Q8_0` / `Q4 est.`) | KV-cache `@seq` (`fp32` / `int8`) | ¿Entra en PC de **4 GB**? | GPU recomendada (Colab / Cloud) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **`53.5M`** | `53,508,480` | `640 / 10 / 10:2 / 1728 / 16.384 / 512` | `102.1 MB` / `54.1 MB` / `29.6 MB` | `5.0 / 2.5 MiB` | **Sí, completo:** inferencia `fp32` (~`239–244 MB` RSS, pico `355 MB` medido), `int8` (~`85–92 MB` RSS, pico `272 MB`) y **merge BTM local** | `T4` (`fp16`, ~`2.8 cu/h` con High-RAM) |
| **`88M`** | `85,741,824` | `768 / 12 / 12:2 / 2048 / 16.384 / 1024` | `163.5 MB` / `100.3 MB` / `58.9 MB` | `12.0 / 6.0 MiB` | **Inferencia OK:** `Q8_0` (~`100 MB`) es **3× más rápido** que `Q4_K_M` en CPUs sin AVX2. Merge multi-rama usar Rust streaming `< 200 MB` | `L4` (`bf16`, ~`20k tok/s`) o `T4` (`fp16`) |
| **`120M`** | `122,710,784` | `768 / 16 / 12:4 / 2304 / 16.384 / 1024` | `234.1 MB` / `124.1 MB` / `67.9 MB` | `32.0 / 16.0 MiB` | **Solo inferencia cuantizada** (`GGUF` o NumPy `int8`). Merge `fp32` requiere Rust *streaming* o Colab | `A100` o `L4` (`bf16` + `--grad_checkpoint`) |
| **`150M`** | `148,667,264` | `896 / 16 / 14:2 / 2432 / 16.384 / 1024` | `283.6 MB` / `150.3 MB` / `82.2 MB` | `16.0 / 8.0 MiB` | **Solo inferencia cuantizada** (`GGUF` o NumPy `int8`) | `A100` o `L4` (`bf16` + `--grad_checkpoint`) |
| **`250M` (`→ 300M`)** | `246,982,016` *(base `250M`)* | `1024 / 19 / 16:4 / 2816 / 32.000 / 2048` | `471.1 MB` / `249.7 MB` / `136.6 MB` | `76.0 / 38.0 MiB` | **`GGUF Q4/Q8_0`** entra ajustado en `4 GB`; ideal **`8–16 GB RAM`** para comodidad y entrenamiento | **`A100`** (`bf16` + `--grad_checkpoint` + `--compile` + backup Drive) |

### Estado actual de capacidades del motor Python/PyTorch

| Estado | Área | Módulos y alcance real |
| :--- | :--- | :--- |
| **Estable** | Core Transformer, Datos y Tokenizador | `model.py`, `muon.py`, `tokenizer_train.py`, `data_pipeline.py` (`--profile v1|v2`, `--val_mb`), `train_pretrain.py`, `train_sft.py` (completo y `lora.py`), `metrics.py` (`val_bpb`, `metrics.jsonl`). |
| **Estable** | Formatos seguros, GGUF, Evaluación y UI Local | `safetensors_io.py` (sin `pickle`), `export_gguf.py` (`f32`/`f16`/`q8_0`, mapeo `qwen3`/`llama`, `--modelfile`, `--chunk_mb`), `tools/verify_gguf_parity.py`, `numpy_engine.py` (`fp32`/`int8`), `benchmark.py` (`--golden`), `chat_cli.py` (`/pensar`, `/debug`, ANSI Windows seguro), `web_ui.py` (`127.0.0.1:7860`), `tui_dashboard.py`. |
| **Implementado** | Post-entrenamiento RL, Fusión BTM y Fase 4 | `train_dpo.py`, `train_grpo.py` + `grpo_tasks.py` (`40` tareas Python AST verificables), `train_reasoning.py` + `reasoning.py` (`<think>`), `merge_models.py` (`Linear`, `SLERP`, `Task Arithmetic`, `TIES`, `DARE-TIES`), **`SparseMoE`**, **`RoPE YaRN`** y **KV-cache `int8`** (`tests/test_phase4_moe_yarn.py` verdes; entrenamiento GPU completo de MoE/YaRN pendiente). |
| **Verificado en CI** | Workspace Rust (`v2.0` + Tokenizador) | `crates/millm-studio/` y `crates/millm-tokenizer/` verificados en Colab CPU (`rust-1.100.1`, **`fmt=0`**, **`clippy=0`**, **`16/16` tests** verdes) y listos para compilación en la nube con `.github/workflows/rust-release.yml`. |

---

## 4. Estudio Nativo en Rust (`millm.exe` y `millm-tokenizer.exe`) y Sistema BYOK

Como Windows en PCs de 4 GB de RAM no soporta compilar crates pesados localmente sin saturar memoria, **el código Rust vive en el repo y se compila gratis en GitHub Actions** ([.github/workflows/rust-release.yml](./.github/workflows/rust-release.yml)), generando binarios listos para descargar sin instalar Rust ni Python:

- `millm.exe` (**Windows x64 Portable sin AVX2** — compatible con CPUs antiguos `SSE3/SSSE3`, **Windows x64 AVX2**, y binario **Linux x64**).
- `millm-tokenizer.exe` (tokenizador Byte-Level BPE 100 % independiente).

### Lo que ya está implementado y verificado en Rust (`v2.0`)

1. **`crates/millm-studio/` — 5 subcomandos reales (`src/main.rs`):**
   - `millm serve`: servidor HTTP OpenAI compatible (`axum` + `rust-embed`) exponiendo `/health`, `/v1/models` y `/v1/chat/completions` (JSON y streaming SSE), con filtro anti-DNS rebinding en `Host`/`Origin` (incluyendo CORS acotado a `localhost` para `MiLLM-Web`) y puente a `llama-cli`/`llama-completion` cuando esté disponible.
   - `millm merge`: **Merge BTM en *streaming*** usando `safetensors` + **`memmap2`**. Lee y mezcla tensor por tensor (`Linear`, `SLERP`, `Task Arithmetic`, `TIES`, `DARE-TIES`), manteniendo en RAM **un solo tensor por vez (`< 200 MB`)** — permitiendo fusionar modelos `120M–250M+` en PCs de 4 GB donde NumPy `fp32` haría OOM.
   - `millm models`: inventario de checkpoints locales (`.gguf` / `.safetensors`) con chequeo de ajuste a RAM del equipo.
   - `millm keygen`: generación y revocación de claves locales **`millm_sk_*`** almacenadas **únicamente como hash SHA-256** (verificación constante `subtle::ConstantTimeEq`).
   - `millm verify-sha256`: verificación de integridad con canonicalización anti-*path traversal*.
   - **Web UI embebida (`crates/millm-studio/web/index.html`):** Chat con `<think>` colapsable, **X-Ray Inspector** (entropía y Top-3 por token), **Split Compare** secuencial A vs B, **Model Manager**, **Colab Sync** leyendo `metrics.jsonl` y gestor de API Keys.
2. **`crates/millm-tokenizer/` — 4 subcomandos reales (Fase 6 parcial):**
   - `train`, `encode`, `decode` e `info` implementados en Rust puro con `5/5` tests unitarios verdes.

### Lo que sumaremos en `v2.1` y `v2.2` dentro de `millm.exe` (Roadmap UX + Autonomía)

Para que **cualquier usuario** —desde un estudiante hasta un ingeniero— pueda entrenar y desplegar su propio modelo sin pelearse con consolas ni configuraciones frágiles:

1. **Introducción rápida de 60 segundos (`v2.1` Onboarding en 3 pasos):** al abrir `millm.exe` por primera vez, detecta automáticamente la RAM y CPU del equipo, informa qué tamaños corren cómodos (`53M`–`88M` en 4 GB) y guía en 3 clics entre *"Probar una IA"* o *"Entrenar la mía"*.
2. **Inicio de sesión unificado con Google (`v2.1`, OAuth 2.0 + PKCE):** flujo oficial `millm login` mediante navegador + servidor loopback local en `127.0.0.1` **sin contraseñas ni secretos guardados en el binario**, compartiendo perfil entre `MiLLM-Web` y `millm.exe` y conservando siempre el **Modo Invitado offline**.
3. **Plantillas de personalidad en 1 clic ("Recetas sin jerga", `v2.1`):** elegir entre *Charla cotidiana ES*, *Tutor escolar*, *Asistente de Python* o *Cuentos/Rol*, configurando automáticamente corpus, filtros y pruebas sin obligar al usuario a tocar `lr`, `muon_lr` o `top_p`.
4. **Auto-cuantizador inteligente ("Modo 4 GB", `v2.1`):** alerta visual en amarillo/rojo si el usuario baja un modelo que supera su RAM disponible y botón de 1 clic para comprimirlo a `Q4_K_M` (`llama-quantize`).
5. **Copiloto Entrenador BYOK + Generador de Datasets + GPU Cloud Autónoma (`v2.1`):**
   - **¿Tiene un chat propio adentro de `millm.exe`?** **Sí:** una pestaña separada del chat con tu modelo propio. Ahí pegás **tu propia API Key (BYOK)** de Gemini, OpenAI, Claude o DeepSeek *(guardada solo en local)* y le hablás en español normal (ej.: *"Usá mis apuntes, armá un dataset limpio, entrená un `88M` con tope de USD 2 y bajamelo listo"*).
   - **¿Cómo sabe qué hacer la IA por API? (Arquitectura profesional en 3 capas):**
     1. **Manual operativo en Markdown (`.md` / System Prompt + Skills):** reglas estrictas embebidas que le enseñan criterio técnico (*primero medí el hardware, cotizá costo antes de prender GPU, nunca borres checkpoints sin validar `Release Gate` y SHA-256*).
     2. **Contrato JSON `tools` (JSON Schema):** lista cerrada de herramientas seguras que la IA puede invocar (no tiene shell libre ni acceso arbitrario a tu Windows): `inspect_hardware`, `list_models`, `read_metrics`, `build_dataset_from_files` (convierte `.pdf`/`.txt`/`.md` en Q&A limpios), `estimate_training_cost`, `launch_gpu_job` / `watch_job` / `stop_gpu_job` sobre APIs oficiales (**Modal / RunPod / HF Jobs** o **Colab 1-Clic** abriendo `MiLLM_Studio_Colab.ipynb`), `run_release_gate`, `merge_btm`, `export_and_quantize`, `publish_to_hf`.
     3. **Árbitro ejecutor en Rust con 3 interruptores de permisos:** 🟢 Lectura/diagnóstico automático · 🟡 Acciones locales (curar datos, fusionar, cuantizar) · 🔴 Acciones con costo o publicación externa (**siempre frenan pidiendo tu clic de confirmación + tope duro en dólares + vigilancia de `loss`/`val_bpb` + apagado automático de la GPU**).
6. **Publicación en 1 clic a Hugging Face + Model Card automática (`v2.2`):** empaqueta `.gguf`, `.safetensors`, `tokenizer.json`, `Modelfile` y una ficha generada desde los resultados reales del Release Gate, creando un enlace directo para importar o probar en `MiLLM-Web`.
7. **Botón inline *"Corregir y Enseñar"* (`v2.2`):** lápiz junto a cada respuesta dentro del chat para corregir al instante cómo debería haber respondido; al juntar `50–100` correcciones reales, un botón ejecuta un ajuste rápido LoRA/DPO.
8. **Semáforo de calidad entendible (`v2.2`):** traduce `val_bpb` y métricas técnicas a indicadores inmediatos 🟢/🟡/🔴 por categoría (`Charla`, `Python`, `Alucinaciones`) más velocidad estimada en la PC del usuario.
9. **Conectores en 2 clics a Discord, Telegram y VS Code (`v2.2`):** genera la configuración lista apuntando al servidor local `millm serve` autenticado con `millm_sk_*`.

### Diferencia clara: Herramientas del **Usuario** en `.exe` vs Herramientas del **Modelo de IA**

- **Herramientas del Usuario (para operar el software desde `millm.exe`):** Servidor OpenAI `/v1/*`, API Keys SHA-256, Merge BTM `< 200 MB`, Tokenizador Rust, X-Ray Inspector, Split Compare, Colab Sync, más las futuras BYOK Copiloto, GPU Cloud Autónoma, Google OAuth PKCE, Modo 4 GB, Publicar HF y Conectores.
- **Herramientas y Capacidades del Propio Modelo de IA (`MiLLM`):**
  - *Hoy listas en código/entrenamiento:* razonamiento paso a paso **`<think>...</think>`**, RL verificable **`GRPO`** con sandbox Python AST (`40` tareas), diálogo multi-turno + **`DPO`**, mezcla **`SparseMoE`**, contexto **`RoPE YaRN`** y caché KV `int8`.
  - *Agénticas en hoja de ruta (`v2.2–v3.0`, nivel DeepSeek):* **Tool Calling JSON nativo**, **Sandbox de ejecución Python en vivo** (para calcular o testear antes de contestar), **lectura de archivos / RAG local** sobre repositorios y apuntes sin subir datos, **búsqueda web verificada**, **conectores MCP (*Model Context Protocol*)** y **salida JSON estricta por esquema**.

---

## 5. Portal Web (`MiLLM-Web`) y Despliegue Público Gratuito

En la carpeta paralela del Escritorio (`MiLLM-Web/`, **100 % HTML + CSS + JavaScript vanilla sin `npm`, sin paso de compilación y segura contra XSS**) vive la interfaz web pública y local:

- **Vista `Plataforma` (Principal):** presentación del proyecto (*Quiénes somos* y *Qué hacemos*), botón **Descargar MiLLM-Studio Setup (.exe)** apuntando a GitHub Releases, catálogos separados de **Herramientas del Usuario en `.exe`** vs **Herramientas del Modelo**, y tabla de escalado hacia **estándar DeepSeek**.
- **Vista `Chat Studio` multi-hilo:** historial persistido en `localStorage`, búsqueda de hilos, presets en español, `System Prompt` editable, streaming SSE (`AbortController`) y **Modo Demo Offline** si no hay backend levantado.
- **Vista `Arena A vs B`:** ejecución **secuencial** (A y luego B para no saturar PCs de 4 GB RAM), **Modo ciego**, votación (`Ganó A`, `Ganó B`, `Empate`, `Ambos malos`), tabla en vivo de **Ranking Elo local** y guardado **opt-in** a pares DPO.
- **Vista `Laboratorio DPO`:** edición inline de pares, formulario *"¿Cómo debería haber respondido?"* y descarga en 1 clic de `preferencias_arena_dpo.jsonl` y `sft_curado_es.jsonl`.
- **Vista `MiLLM Lab`:** carga local mediante `FileReader` (sin subir archivos a ningún servidor) para graficar curvas `train_loss`, `val_loss` y `val_bpb` de `metrics.jsonl` en `<canvas>` nativo y comparar reportes `release_gate.json`.
- **Vista `Conexión y Auth`:** presets 1-clic (`MiLLM-Studio Rust :7860`, `llama.cpp server :8081`, `Ollama OpenAI :11434/v1`), Bearer Key `millm_sk_*`, **Google Identity Services (GIS)** + **Modo Invitado** y tema **Oscuro / Claro**.

### Cómo publicarla por internet gratis para otros usuarios

1. **Poner la página online (`$0`):** arrastrar `MiLLM-Web` a **Cloudflare Pages** (o activarla con **GitHub Pages**), obteniendo URL pública con HTTPS en minutos.
2. **Conectar la página a GitHub Releases:** al hacer `git push` de `MiLLM-Studio`, [rust-release.yml](./.github/workflows/rust-release.yml) compila `millm.exe` y `millm-tokenizer.exe` y el botón de descarga queda operativo.
3. **Levantar inferencia pública 24/7 (`$0`):** subir el archivo GGUF (`~100 MB`) + `millm_chat.jinja` a un **Hugging Face Space** con Docker + `llama-server` en CPU gratuita (16 GB RAM) y protegerlo con un **Cloudflare Worker** como proxy con validación real de JWT de Google Sign-In y *rate limit* por usuario (documentado también en `MiLLM-Web/docs/ARQUITECTURA_FASE5.md`).

---

## 6. Resultados Medidos y Diagnóstico Honesto de Modelos

### Ablaciones científicas verificadas (Fase 1, `53.5M`, 300 pasos, `seq_len=512`)

- **Optimizador y arquitectura:** `Muon + QK-Norm + z-Loss` redujo `val_bpb` de `1.9289` (`AdamW` puro, `val_ppl = 208.05`) a **`1.7768`** (`val_ppl = 136.60`, **`-34.3 %` de perplejidad**).
- **Tamaño de vocabulario:** `16,384` tokens superó a `8,192` en compresión real por byte sobre los mismos bytes held-out (`val_bpb 1.6597` vs `1.6908`).

### Comparativa histórica: `MiLLM-ES 150M` (v1) vs `MiLLM-ES v2` (`88M` Chat Limpio)

| Métrica / Resultado | `MiLLM-ES 150M` *(v1, retirado)* | `MiLLM-ES v2` (`88M` Chat Limpio, **vigente**) |
| :--- | :--- | :--- |
| **Parámetros exactos** | `148,667,264` | **`85,741,824`** |
| **Tokens de entrenamiento** | `~196.6M` (`1.32 tok/param`, sub-entrenado) | **`298,036,272` tokens limpios** (`262.1M` consumidos en `4,000` pasos en `L4 bf16` a `~20,200 tok/s`) |
| **Curación SFT** | Mezcla ruidosa + `<think>` forzado (`19,697` filas) | **`34,740` filas limpias** (descartados **`43,466`** ejemplos ruidosos de HF: `17,590` UltraChat, `22,769` SmolTalk, `1,359` OASST1, `1,748` OASST2) |
| **Pre-entrenamiento `val_bpb` / `val_ppl`** | `1.1890` / `27.44` (`3,000` pasos L4) | **`1.1348`** / **`27.08`** (`val_loss = 3.2988`, `4,000` pasos L4) |
| **Ganador Release Gate (`val_bpb`, golden, código)** | `millm_es_150m_reason_fp16.pt` (`8/20` golden, `3/7` AST, `val_ppl=42.57`) | **`millm_v2_sft_clean_fp16.pt`** (**`9/20` golden**, **`4/7` AST**, `distinct_2 = 0.835`, `val_bpb = 1.2661` vs `light_mixed` `7/20` y `1/7`) |
| **Paridad GGUF (`qwen3`)** | `179/179` tensores (`max_abs_diff = 0.003429`) | **`135/135` tensores** (`max_abs_diff = 0.003502 < 0.02`) |
| **Velocidad CPU local (`win-cpu-x64` sin AVX2, 2 hilos)** | `0.55 – 0.6 tok/s` (`Q8_0`) | **`Q8_0` (`100.25 MB`): `7.6–9.0 t/s` prompt · `1.6–2.1 t/s` gen** (`Q4_K_M`: `58.93 MB`, `0.3–0.7 t/s` gen en CPU sin AVX2) |
| **Prueba `"tengo hambre"` en `llama.cpp`** | Alucinaba `"enfermedad mental"` / `<think>` | **Limpio en español y sin `<think>`:** *"¿Querés algo rápido o cocinarte algo? Con poco tiempo podés armar unas tostadas con queso, huevo revuelto o fruta con yogur..."* |
| **Prueba Python `"sumar dos números"`** | Código corrupto/mezclado en charla libre | **`def sumar(a, b): return a + b`** limpio en `Q8_0` |

### Diagnóstico honesto de qué le falta todavía a `88M` v2

En pruebas reales por terminal (`llama-cli.exe`), cuando una charla se alarga varios turnos o el usuario escribe mensajes ambiguos, `v2` todavía tiende a **repetir frases ancla** de su SFT (por ejemplo *"¿Querés algo rápido y rico..."* al haber pasado `2` épocas sobre plantillas repetidas) o **cambiar de tema**:

1. **Presupuesto de tokens (`262M` vs `2B–4B+`):** por ley de Chinchilla y práctica moderna de modelos compactos, un `88M–300M` necesita **`2B–4B+` tokens limpios** para consolidar comprensión semántica estable y diálogo largo sin perder el hilo.
2. **SFT en `1` sola época variada + DPO real:** entrenar SFT `1` época con mucha mayor diversidad de preguntas de seguimiento (y sin sobre-muestrear frases ancla idénticas), seguido de DPO contra derrapes. Este diagnóstico es el insumo directo de la próxima corrida **`MiLLM-ES v3` (`250M–300M`) en `A100`** (Fase 3 + Fase 7).

---

## 7. Catálogo Completo de las 42 Recetas (`training_scripts/`)

Carpeta con **42 scripts numerados** (`01_…` a `42_…`) más `_common.py`. Cada script usa **solo stdlib** para validación (`--dry_run`), acepta argumentos extras de notebooks (`parse_known_args`) y ejecuta la CLI real (`python -m millm_studio ...`).

### Convenciones comunes

- **`--dry_run`:** imprime el plan y comando exacto sin ejecutar ni escribir en disco.
- **`--work_dir`:** carpeta de trabajo / checkpoints (en scripts `18`/`19`/`20`/`36`/`37` acepta `--models_dir`).
- **`--chunk_mb`:** tamaño máximo por fragmento `.partN` (default `50` en CLI; `45` en recetas largas; `0` desactiva `.partN`).
- **`--verifier_timeout`:** límite por test AST en `GRPO` (`10.0s` en `10`, `5.0s` en `38`).
- **`--fresh`:** limpia `checkpoints/pretrain_resume.pt` o `sft_resume.pt` antes de reiniciar (`05`, `07`, `08`, `09`, `28`, `29`, `31`, `32`).

### 7.1 Preparación, Datos y Tokenizador (`01`–`04`, `22`, `25`–`27`, `33`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 01 | `01_preparar_entorno.py` | Diagnóstico: Python, paquetes, GPU/VRAM, disco, repo. Con `--install` instala `tokenizers` y `datasets`. | Ninguna (repo subido) | Diagnóstico por pantalla | 1–2 min |
| 02 | `02_datos_base_es.py` | `millm_studio data`: descarga Wikipedia ES + Alpaca/bertin ES + código, entrena BPE `16.384` y arma dataset v1. | Ninguna (opcional `--custom_jsonl`) | `<work_dir>/tokenizer.json`, `pretrain_tokens.bin`, `sft_chat.jsonl` | 25–50 min |
| 03 | `03_datos_codigo_jsonl.py` | Genera JSONL propio en español: Python, JS, HTML/CSS y depuración. | Ninguna | `<work_dir>/data/code_sft_extra.jsonl` | < 1 min |
| 04 | `04_curar_sft_codigo.py` | Filtra pares de código de `sft_chat.jsonl`, deduplica, suma extras de `03` y hace *staging* seguro. | `sft_chat.jsonl`, `tokenizer.json`, pretrain, extras | `/content/millm_code/data/sft_chat.jsonl`, `sft_codigo_problemas.jsonl` | 2–5 min |
| 22 | `22_datos_razonamiento_es.py` | Genera `sft_razonamiento_es_multiturno.jsonl`: matemática/lógica `<think>`, `TRAIN_TASKS` sin fuga y multi-turno. | Ninguna (`datasets` con `--hf_mix`) | `<work_dir>/data/sft_razonamiento_es_multiturno.jsonl` | < 1 min (`2–4 min` con HF) |
| 25 | `25_datos_v2_heldout_es.py` | `data --profile v2 --val_mb 2.0`: FineWeb-2 (`spa_Latn`), UltraChat/SmolTalk ES, OASST1/2, código + split *held-out*. | Ninguna (opcional `--custom_jsonl`) | `tokenizer.json`, `pretrain_tokens.bin`, `val_tokens.bin`, `val_meta.json` | 30–60 min |
| 26 | `26_datos_curriculum_estrecho_es.py` | Generador 100 % stdlib estilo *TinyStories* en ES (relatos, diálogos, lógica y Python) sin fuga en held-out. | Ninguna (opcional `--train_tokenizer`) | `data/curriculum_estrecho_es.txt`, `curriculum_estrecho_sft.jsonl` | < 2 s CPU |
| 27 | `27_tokenizer_bpe_custom.py` | Entrena tokenizador Byte-Level BPE (`--preset 8k\|12k\|16k\|32k`) y mide compresión `bytes/token`. | Archivos UTF-8 `--inputs` | `<work_dir>/tokenizer.json` + reporte | 1–5 min |
| 33 | `33_datos_preferencias_dpo_es.py` | Generador stdlib de `150` pares DPO anti-bucles, identidad honesta, código seguro y `<think>` genuino. | Ninguna | `<work_dir>/data/dpo_preferencias_es.jsonl` | < 1 s CPU |

### 7.2 Pre-entrenamiento y Escalado (`05`–`06`, `21`, `28`–`31`, `41`–`42`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 05 | `05_pretrain_base_53m.py` | Pretrain base **`53.5M`** desde cero: Muon+AdamW, QK-Norm, z-Loss, `2.500` de `7.500` pasos. | `pretrain_tokens.bin` (`02`/`25`) | `out/millm_pretrain_fp16.pt` + `pretrain_resume.pt` | 50–75 min (T4) |
| 06 | `06_pretrain_continuacion.py` | Continúa `53.5M` desde `pretrain_resume.pt` hasta el paso `5.000`. | `checkpoints/pretrain_resume.pt` | `out/millm_pretrain_fp16.pt` actualizado | 50–75 min (T4) |
| 21 | `21_pretrain_120m_es.py` | Pretrain **`MiLLM-ES 120M`** (`122.7M` params: `768 / 16 / 12:4 / 2304`, `seq=1024`, `--grad_checkpoint`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + resume | 45–70 min (A100) / 2.5–3.5 h (L4) |
| 28 | `28_pretrain_88m_es.py` | Pretrain **`MiLLM-ES 88M`** (`85.7M` params: `768 / 12 / 12:2 / 2048`, `rope_theta=100000`, `--eval_every`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | 30–50 min (A100) / 1.5–2.5 h (L4) |
| 29 | `29_pretrain_250m_es.py` | Pretrain **`MiLLM-ES 250M`** (`247.0M` params: `1024 / 19 / 16:4 / 2816 / 32k`, `seq=2048`, `bf16` + `--compile`). | Corpus extenso + `tokenizer.json` (`32k`) | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | `A100` recomendado |
| 30 | `30_contexto_largo_rope.py` | Extiende contexto (`2048+`) desde `--init_from` con `--rope_scaling_factor` (default `2.0`), `--rope_theta 100000`. | `--init_from` + `pretrain_tokens.bin` | `out/millm_pretrain_fp16.pt` | 20–45 min (L4/A100) |
| 31 | `31_pretrain_cooldown_wsd.py` | Fase corta de **cooldown WSD** desde `--init_from` (`--lr 1.5e-4 -> 1e-5`, `--eval_every 100`). | `--init_from` | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | 15–30 min |
| 41 | `41_pretrain_moe_compacto_es.py` | Pretrain **SparseMoE** v3.0 (`--preset compacto\|400m`, `8` expertos `top-2` SwiGLU + `--moe_aux_loss_weight`). | `pretrain_tokens.bin` + `tokenizer.json` | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | 1.5–4 h (T4/L4/A100) |
| 42 | `42_contexto_largo_yarn_16k.py` | Extensión progresiva hasta **16K** (`--seq_len 16384`, `--rope_scaling_type yarn`, `--rope_scaling_factor 16.0`). | `--init_from` + `pretrain_tokens.bin` | `out/millm_pretrain_fp16.pt` + `metrics.jsonl` | 40–120 min (L4/A100) |

### 7.3 Post-entrenamiento: SFT, LoRA, Especialistas, Razonamiento, GRPO y DPO (`07`–`12`, `32`, `34`–`35`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 07 | `07_sft_chat_es.py` | SFT de chat en español (rama `chat`). | `sft_chat.jsonl` + `millm_pretrain_fp16.pt` | `out/millm_sft_fp16.pt` + `sft_resume.pt` | 40–60 min (T4) |
| 08 | `08_sft_codigo_especialista.py` | **Especialista código 1** (Python/JS/HTML, `code1`). | `code_curation.json` (`04`) + pretrain | `/content/millm_code/out/millm_sft_fp16.pt` | 30–50 min (T4) |
| 09 | `09_sft_codigo_problemas.py` | **Especialista código 2 (parte 1):** SFT de problemas Python (`code2`). | `sft_codigo_problemas.jsonl` (`04`) + pretrain | `/content/millm_code_grpo/out/millm_sft_fp16.pt` | 20–35 min (T4) |
| 10 | `10_grpo_codigo_verificador.py` | **Especialista código 2 (parte 2):** GRPO verificador AST (`60` pasos, grupo `4`, KL `0.04`, timeout `10s`). | `millm_sft_fp16.pt` (`09`) + `tokenizer.json` | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 15–30 min (T4) |
| 11 | `11_reason_r1_corto.py` | Razonamiento R1 corto (`250` pasos, `think_weight=2.0`). | Chat SFT | `/content/millm_reason/out/millm_reason_corto_fp16.pt` | 10–25 min (T4) |
| 12 | `12_reason_r1_largo.py` | Razonamiento R1 largo (`700` pasos, `think_weight=2.5`). Rama `reason` recomendada. | Chat SFT | `/content/millm_reason/out/millm_reason_largo_fp16.pt` | 30–55 min (T4) |
| 32 | `32_sft_lora_eficiente.py` | SFT con **LoRA** (`--lora_rank 16`, `--lora_alpha 32`, `--grad_checkpoint`, fusiona al exportar). | `sft_chat.jsonl` + `millm_pretrain_fp16.pt` | `out/millm_lora_adapter.pt` + `millm_sft_fp16.pt` | 15–30 min |
| 34 | `34_dpo_alineacion_es.py` | Alineación **DPO** (`--beta 0.1`, `--lr 5e-6`, `--steps 150`, `--use_builtin` opcional). | `--base_ckpt` + `dpo_preferencias_es.jsonl` | `out/millm_dpo_fp16.pt` | 10–20 min |
| 35 | `35_sft_especialistas_conocimiento_y_redaccion.py` | Especialistas `knowledge` y `writing` filtrados de `sft_chat.jsonl` (`--domain conocimiento\|redaccion\|ambos`). | `sft_chat.jsonl` + pretrain | `.../out/millm_sft_fp16.pt` | 25–45 min/rama |

### 7.4 Ablaciones y Smoke Test (`13`–`15`, `17`, `24`)

| N° | Archivo | Qué hace / entrena | Entrada / base | Salida | Costo / Notas |
|----|---------|--------------------|----------------|--------|---------------|
| 13 | `13_ablacion_adamw.py` | Control `Muon+AdamW` vs `AdamW` puro (`800` pasos). | `pretrain_tokens.bin` + `tokenizer.json` | `…/out/millm_pretrain_fp16.pt` | 15–25 min/corrida |
| 14 | `14_ablacion_sin_qknorm_zloss.py` | Ablación `use_qk_norm=0`, `z_loss=0` (`800` pasos) vs control de `13`. | Datos de `13` | `/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt` | 15–25 min |
| 15 | `15_ablacion_lr.py` | Barrido de LR (`3e-4`, `6e-4`, `1.2e-3`, `400` pasos c/u). | Datos base | `/content/millm_abl_lr/lr_<tag>/out/millm_pretrain_fp16.pt` | 10–15 min/corrida |
| 17 | `17_smoke_test_pipeline.py` | Smoke test rápido end-to-end (`256 / 4` capas / `seq 128`): `pretrain 30 → sft 10 → reason 10 → grpo 2 → eval`. | Datos de `02` | `reporte_smoke.md` + checkpoints prueba | 10–20 min |
| 24 | `24_ablacion_vocab_y_baseline.py` | Compara `AdamW` baseline vs `Muon+QK-Norm+z-Loss` y vocabularios (`8192 \| 12288 \| 16384`) por `val_bpb`. | `val_tokens.bin`, `val_heldout.txt` | `reportes/eval_abl_*.json` | 15–25 min/corrida |

### 7.5 Fusión Branch-Train-Merge (`18`–`20`, `36`–`37`)

| N° | Archivo | Qué hace / fusiona | Entrada / base | Salida | Notas RAM |
|----|---------|--------------------|----------------|--------|-----------|
| 18 | `18_merge_linear.py` | Fusión Linear Soup (chat `0.40`, code1 `0.25`, code2 `0.20`, reason `0.15`). | Checkpoints en `--work_dir` | `millm_final_linear_fp16.pt` | `53.5M` entra en **4 GB** |
| 19 | `19_merge_slerp.py` | Fusión SLERP entre `chat` y `code1` (`t=0.45`). | 2 checkpoints en `--work_dir` | `millm_slerp_chat_code_fp16.pt` | `53.5M` entra en **4 GB** |
| 20 | `20_merge_task_arithmetic.py` | Task Arithmetic (`base + Σ scales*(rama - base)`). | `base` + ramas en `--work_dir` | `millm_final_ta_fp16.pt` | `53.5M` entra en **4 GB** |
| 36 | `36_merge_ties_especialistas.py` | **TIES-Merging** (`--method ties --density 0.5`) con `knowledge` y `writing`. | `base` + ramas | `millm_final_ties_fp16.pt` | `>= 120M`: Colab / Rust *streaming* |
| 37 | `37_merge_dare_ties_especialistas.py` | **DARE-TIES** (`--method dare_ties --density 0.5 --drop_rate 0.3 --seed 42`). | `base` + ramas | `millm_final_dare_ties_fp16.pt` | `>= 120M`: Colab / Rust *streaming* |

### 7.6 Evaluación, Release y Pipelines Maestros (`16`, `23`, `38`–`40`)

| N° | Archivo | Qué hace / orquesta | Entrada / base | Salida | Costo / Notas |
|----|---------|---------------------|----------------|--------|---------------|
| 16 | `16_eval_comparativo.py` | `eval --mode local` comparando ramas en `general`, `codigo` y `razonamiento`. | `tokenizer.json` + checkpoints | `/content/reportes/eval_comparativo.md` | 5–15 min |
| 23 | `23_pipeline_razonamiento_es_150m.py` | Pipeline integral hasta `<= 150M` (`148.7M`): `data → pretrain → sft → reason → export-gguf`. | `22_datos_razonamiento_es.py` | `millm_es_150m_reason_fp16.pt` + `.gguf` | 1.5–2 h (A100) / 4–5 h (L4) |
| 38 | `38_eval_golden_y_val_bpb.py` | **Release Gate**: `20` prompts golden + tests AST + `val_bpb`/`val_ppl` sobre `val_tokens.bin` o `--val_text`. | `--model_dir`, `--ckpts` | `release_gate.md` + `release_gate.json` | 1–5 min CPU (`--int8`) |
| 39 | `39_exportar_release_hf_ollama.py` | Empaquetado HF + Ollama: `.safetensors` (`f16`), GGUF `q8_0`, `Modelfile` y `verify_gguf_parity.py`. | Checkpoint + `tokenizer.json` | `.safetensors`, `-q8_0.gguf`, `Modelfile` | < 1 min CPU |
| 40 | `40_pipeline_btm_5_ramas_completo.py` | **Orquestador maestro BTM 5 ramas** (`--preset 53m\|88m\|120m\|150m`, `--merge_method ties\|dare_ties`, `--stage ...`). | `millm_studio` + recetas `22`, `33` | Pipeline completo hasta Release Gate | Por etapas T4/L4/A100 |

### Mapa y Orden Recomendado de Fusión (`1 → 42`)

```text
base  (/content/mi_llm/out/millm_pretrain_fp16.pt)
 ├─ chat         (/content/mi_llm/out/millm_sft_fp16.pt)               <- 07 (o 32 LoRA)
 │    ├─ reason_corto (/content/millm_reason/out/millm_reason_corto_fp16.pt) <- 11
 │    └─ reason_largo (/content/millm_reason/out/millm_reason_largo_fp16.pt) <- 12 ("reason")
 ├─ code1        (/content/millm_code/out/millm_sft_fp16.pt)           <- 08 (Python/JS/HTML)
 ├─ code2        (/content/millm_code_grpo/out/millm_grpo_fp16.pt)     <- 09 + 10 (GRPO AST)
 ├─ knowledge    (/content/millm_knowledge/out/millm_sft_fp16.pt)      <- 35 (conocimiento ES)
 ├─ writing      (/content/millm_writing/out/millm_sft_fp16.pt)        <- 35 (redacción ES)
 └─ merge (18/19/20/36 TIES/37 DARE-TIES) -> DPO (33 + 34) -> Release Gate (38) -> Release (39)
```

Mapeo de nombres planos al descargar los `.pt` localmente (`--work_dir`): `base` → `millm_pretrain_fp16.pt`, `chat` → `millm_sft_fp16.pt`, `code1` → `millm_code_sft_fp16.pt`, `code2` → `millm_code_grpo_fp16.pt`, `knowledge` → `millm_knowledge_sft_fp16.pt`, `writing` → `millm_writing_sft_fp16.pt`, `reason`/`reason_largo` → `millm_reason_largo_fp16.pt`, `reason_corto` → `millm_reason_corto_fp16.pt`.

*Notas:* `04` y `35` hacen *staging* seguro mediante `_common.prepare_specialist_work_dir`; `26` y `33` son 100 % determinísticos sin internet y nunca filtran ejemplos de validación ni `EVAL_TASKS`.

---

## 8. Hoja de Ruta Completa (Fases 1 a 8, Horizonte DeepSeek y Plan de Retome)

### Fases Completadas y en Curso (`1 → 6`)

- **Fase 1 (`v1.4.0`) — Credibilidad ML, Métricas Reales y Primer Modelo ES:** ✅ **COMPLETADA** (`.safetensors`, `val_bpb`, `golden_prompts.json`, GGUF v3 `qwen3` + paridad `tools/verify_gguf_parity.py`, 40 recetas y ablaciones reales).
- **Hito `MiLLM-ES v2` (`88M` Chat Limpio 100 % desde cero):** ✅ **COMPLETADO Y VERIFICADO** (`4,000` pasos L4 `bf16`, `298.0M` tokens, `val_bpb=1.1348`, ganador SFT limpio `9/20` golden y `4/7` AST, paridad `135/135`, probado en `llama.cpp` a `1.6–2.1 tok/s` en `Q8_0`).
- **Fase 2 (`v2.0`) — Núcleo Nativo en Rust para PCs de 4 GB:** ✅ **IMPLEMENTADA Y VERIFICADA** (`crates/millm-studio/` con `fmt=0`, `clippy=0`, `11/11` tests, compilación en la nube lista en `.github/workflows/rust-release.yml`).
- **Fase 3 — Salto a `MiLLM-ES v3` (`250M–300M`), Fluidez Conversacional y Hugging Face Hub:** 📅 **PRÓXIMA** (`~247M–300M` entrenado desde cero en `NVIDIA A100`/`H100` sobre **`2B–4B+` tokens limpios**, respaldo en Drive, cooldown WSD `31`, SFT `1` época variada + DPO + publicación oficial en HF Hub con `.safetensors`, `Q8_0`/`Q4_K_M` y Model Card).
- **Fase 4 (`v3.0`) — `SparseMoE` Compacto y Contexto Largo `YaRN`:** ✅ **CÓDIGO Y RECETAS IMPLEMENTADAS (entrenamiento GPU pendiente)** (`SparseMoE` `~400M` totales / `~100M` activos, `RoPE YaRN` hasta `16K–32K+`, KV-cache `int8`, recetas `41` y `42`, `tests/test_phase4_moe_yarn.py` verdes).
- **Fase 5 — `MiLLM-Web` (`MiLLM Studio & Arena ES`):** ✅ **COMPLETA EN ESCRITORIO** (`C:\Users\valen\Desktop\MiLLM-Web\`: Plataforma + descarga `.exe` + catálogos, Chat Studio multi-hilo, Arena A vs B ciega + Elo, Laboratorio DPO, MiLLM Lab canvas, GIS + Invitado + Oscuro/Claro).
- **Fase 6 — Soberanía Total (100 % Herramientas Propias desde Cero):** 🚧 **PARCIALMENTE IMPLEMENTADA**
  - Tokenizador BPE en Rust (`crates/millm-tokenizer/`): ✅ **IMPLEMENTADO Y VERIFICADO** (`5/5` tests).
  - Motor de inferencia cuantizada `Q8_0`/`Q4_0` en Rust puro dentro de `millm.exe` (sin `llama.cpp`, Ollama ni Python): 📅 **PENDIENTE**.
  - Datasets propios curados ES + código retroalimentados desde DPO/chat: 🚧 **EN PROGRESO**.

### Fases Propuestas (`7 → 8`) y Horizonte Frontera

- **Fase 7 *(Propuesta)* — Fábrica de Datos Limpios y Destilación Verificada (*Data Factory*):** deduplicación global `MinHash / LSH`, filtrado estricto de naturalidad en español eliminando anclas repetitivas, SFT en `1` sola época enseñando a **hablar y hacer preguntas básicas de seguimiento**, y pares sintéticos verificados por AST/rúbrica.
- **Fase 8 *(Propuesta)* — Benchmark Público (`MiLLM-Bench ES`) y Despliegue Cloud 24/7:** publicación gratuita en **Cloudflare Pages / GitHub Pages**, inferencia continua en **Hugging Face Spaces (CPU 16 GB RAM)**, proxy **Cloudflare Worker** con Google JWT + *rate limit*, y batería pública de `100+` pruebas reales anti-alucinación.
- **Horizonte Frontera *(Estándar DeepSeek — `1B → 7B+ MoE` & Agentes)*:** atención latente **MLA** (*Multi-Head Latent Attention*), **SparseMoE** con balanceo *aux-loss-free*, entrenamiento mixto `FP8`/`bf16` multi-GPU (`FSDP`/`TP`/`PP`), `YaRN 32K–128K`, RL verificable a escala en matemáticas y código, y herramientas agénticas nativas del modelo (**Function Calling JSON**, **Sandbox Python ejecutable**, **RAG local**, **búsqueda web verificada** y conectores **MCP**).

### Plan de Retome (cuando los límites de sesión vuelvan al 100 %)

1. **Separación limpia de tus 3 modelos locales actuales (no mezclar pesos viejos):**
   - **Principal hoy (`MiLLM-ES v2`, `88M`):** `C:\Users\valen\.gemini\antigravity\scratch\mi-llm-es-v2-chat\` (`Q8_0` `100.25 MB`, `Q4_K_M` `58.93 MB`, `.safetensors` `163.55 MB`) — para demostrar en clase y usar de referencia en Arena A vs B.
   - **Histórico (`MiLLM-Pro 53M`):** `C:\Users\valen\.gemini\antigravity\scratch\mi-llm-pro-53m\` (`1,855.7 MB`).
   - **Referencia externa (`MiniMind`):** `C:\Users\valen\.gemini\antigravity\scratch\minimind-modelo-entrenado\` (`64 MB`).
2. **Entrenar `MiLLM-ES v3` (`~250M–300M`) 100 % desde cero en `NVIDIA A100` (o `H100` en cloud):** `2B–4B+` tokens limpios con respaldo en Google Drive + local, SFT `1` época multi-turno variada + DPO para hablar fluido y hacer preguntas básicas sin cambiar de tema.
3. **Integrar el logo creado por Valentino:** cabecera + favicon en `MiLLM-Web`, ícono `.ico` en `millm.exe` y encabezado de este `README.md`.
4. **Publicar e inaugurar el ecosistema:** `git push` limpio a GitHub (`0` binarios) para disparar la compilación automática de `millm.exe` en **Releases**, desplegar `MiLLM-Web` y levantar el **Hugging Face Space** público.

---

## 9. Estructura del Proyecto, Archivo Histórico (`legacy/`) y Pruebas

```text
MiLLM-Studio/
├── README.md                     # Documentación única y unificada del proyecto
├── LICENSE                       # Licencia MIT y cláusula estándar de exención de responsabilidad
├── pyproject.toml                # Empaquetado PEP 621 (dependencia runtime mínima: numpy)
├── .gitignore                    # Excluye .pt, .pth, .bin, .gguf, .safetensors, .part*, out/, checkpoints/
├── .github/workflows/
│   ├── ci.yml                    # CI Ubuntu: compileall (incl. tools), unittest, validate_training_scripts
│   └── rust-release.yml          # CI & Release Rust: millm.exe (portable/AVX2) y millm-tokenizer.exe
├── crates/
│   ├── Cargo.toml                # Workspace Cargo
│   ├── millm-studio/             # Servidor OpenAI, merge BTM streaming, X-Ray, Web UI embebida (11 tests)
│   └── millm-tokenizer/          # Tokenizador Byte-Level BPE nativo en Rust (train/encode/decode/info, 5 tests)
├── notebooks/
│   └── MiLLM_Studio_Colab.ipynb  # Notebook autónomo oficial para entrenar/exportar en Colab
├── eval/
│   └── golden_prompts.json       # 20 prompts fijos con rúbrica (chat, código Python, lógica, ES)
├── tools/
│   └── verify_gguf_parity.py     # Verificación de paridad NumPy/.safetensors vs GGUF / llama.cpp
├── legacy/
│   └── millm_core.py             # Núcleo histórico archivado (NO importar; ver nota debajo)
├── training_scripts/             # 42 recetas numeradas (01..42) + _common.py
├── start_chat.bat / .sh          # Lanzadores chat terminal offline
├── start_web_ui.bat / .sh        # Lanzadores Web UI Python :7860
├── millm_studio/                 # Paquete Python principal (cli, model, muon, data_pipeline, sft/dpo/grpo/reason, merge, export_gguf, numpy_engine...)
└── tests/                        # Suite completa (114 tests stdlib unittest)
```

### Archivo histórico `legacy/millm_core.py` *(NO importar)*

La carpeta `legacy/` conserva únicamente `millm_core.py` — el núcleo antiguo de *"MiLLM-ES-Pro"* (v1 inicial). Se movió fuera de la raíz porque mantiene API incompatible con `millm_studio/model.py` (`input_layernorm` / `post_attention_layernorm` en lugar de `input_norm` / `post_attn_norm`), los checkpoints generados con uno **no cargan** en el otro sin discrepancia de claves y no participa en la suite de pruebas ni en modelos nuevos. Regla estricta: **no importar** desde `millm_studio/`, `tests/` ni `training_scripts/`.

### Verificación local completa (PowerShell, PC de 4 GB RAM)

Correr siempre los comandos **en secuencia** (nunca en paralelo):

```powershell
python -B -m compileall -q millm_studio tests training_scripts tools
python -B .agents/skills/millm-training-recipes/scripts/dump_cli_contract.py --repo . --check
python -B .agents/skills/millm-training-recipes/scripts/sync_skill.py --repo . --check
python -B .agents/skills/millm-training-recipes/scripts/validate_training_scripts.py --repo .
python -B -m unittest discover -s tests -v
```

*(Para verificar el workspace Rust en un entorno con `cargo` / Colab CPU / CI: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.)*

---

## 10. Datasets y Licencias Verificadas

Consulta verificada contra la API de Hugging Face (`cardData.license`, `tags`) y cada Dataset Card con fecha **2026-12-16**. Cuando ninguna fuente declara licencia, se indica explícitamente; **nunca se asume uso libre sin verificar**.

### Perfil estándar (`--profile v1`)

| Dataset (ID de Hugging Face) | Uso en MiLLM-Studio | Licencia verificada | Fuente | Notas de atribución / uso comercial |
| :--- | :--- | :--- | :--- | :--- |
| `wikimedia/wikipedia` (`20231101.es`) | Pretrain ES (`--wiki_mb`) | `cc-by-sa-3.0` y `gfdl` | <https://huggingface.co/datasets/wikimedia/wikipedia> | Requiere atribución y compartir igual (**CC BY-SA**) si se redistribuye texto derivado. |
| `FreedomIntelligence/alpaca-gpt4-spanish` | Pretrain ES + SFT ES (≤24k) | No declarada en API/card | <https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-spanish> | Usado en *MultilingualSIFT*; revisar procedencia/términos antes de uso comercial. |
| `bertin-project/alpaca-spanish` | Pretrain ES + SFT ES (≤20k) | `cc-by-4.0` | <https://huggingface.co/datasets/bertin-project/alpaca-spanish> | La card advierte uso de `gpt-3.5-turbo` y restricción contra competir directamente con OpenAI. |
| `iamtarun/python_code_instructions_18k_alpaca` | Pretrain + SFT código (≤12k) | No declarada en API/card | <https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca> | Sin licencia declarada; verificar antes de uso comercial. |
| `sahil2801/CodeAlpaca-20k` | Pretrain + SFT código (≤8k) | `cc-by-4.0` | <https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k> | Permisiva con atribución (BY); lenguaje `en`. |
| `TokenBender/code_instructions_122k_alpaca_style` | Pretrain (≤70k) + SFT (≤20k) código | `apache-2.0` | <https://huggingface.co/datasets/TokenBender/code_instructions_122k_alpaca_style> | Uso comercial permitido conservando avisos y `NOTICE` Apache 2.0. |
| `nickrosh/Evol-Instruct-Code-80k-v1` | Pretrain (≤35k) + SFT (≤12k) código | **`cc-by-nc-sa-4.0`** | <https://huggingface.co/datasets/nickrosh/Evol-Instruct-Code-80k-v1> | **No Comercial (NC) + Compartir Igual (SA) + Atribución**. Excluir para usos comerciales. |

### Fuentes adicionales del perfil limpio (`--profile v2`)

| Dataset (ID de Hugging Face) | Uso en MiLLM-Studio (`v2`) | Licencia verificada | Fuente | Notas de atribución / uso comercial |
| :--- | :--- | :--- | :--- | :--- |
| `HuggingFaceFW/fineweb-2` (`spa_Latn`) | Pretrain ES web (`75 %` `--wiki_mb`) | `odc-by` | <https://huggingface.co/datasets/HuggingFaceFW/fineweb-2> | Open Data Commons Attribution (ODC-By): requiere atribución al derivar o redistribuir. |
| `latam-gpt/es-ultrachat` | Pretrain + SFT ES (≤24k) | No declarada en API/card | <https://huggingface.co/datasets/latam-gpt/es-ultrachat> | Traducción al español de `ultrachat_200k` vía Llama Instruct 3; verificar términos antes de uso comercial. |
| `latam-gpt/es-smoltalk` | Pretrain + SFT ES (≤24k) | No declarada en API/card | <https://huggingface.co/datasets/latam-gpt/es-smoltalk> | Traducción de las primeras 150k filas de `smoltalk`; verificar términos antes de uso comercial. |
| `OpenAssistant/oasst1` (`lang == "es"`) | Pretrain + SFT ES (≤10k) | `apache-2.0` | <https://huggingface.co/datasets/OpenAssistant/oasst1> | Uso comercial permitido conservando avisos Apache 2.0. |
| `OpenAssistant/oasst2` (`lang == "es"`) | Pretrain + SFT ES (≤10k) | `apache-2.0` | <https://huggingface.co/datasets/OpenAssistant/oasst2> | Uso comercial permitido conservando avisos Apache 2.0. |
| `mariagrandury/SpanishCasualChat` | Pretrain + SFT ES casual (≤5k × 3) | `apache-2.0` | <https://huggingface.co/datasets/mariagrandury/SpanishCasualChat> | Dataset sintético de diálogo casual en español bajo Apache 2.0. |

*Datos propios adicionales:* `DEFAULT_HANDCRAFTED_QA` y `DEFAULT_CASUAL_ANCHORS_ES` están definidos dentro de `millm_studio/data_pipeline.py` (sin licencia de terceros), y `--custom_jsonl` procesa archivos aportados bajo responsabilidad del usuario. Esta sección es informativa y no constituye asesoramiento legal formal.

---

## 11. Seguridad, Licencia MIT, Uso Responsable y Citación

- **Seguridad por diseño:** `.safetensors` libre de `pickle`; cargas `.pt` restringidas con `weights_only=True` o unpickler bloqueado contra zip-bombs; rutas portables resueltas vía `Path.home()`, `MILLM_MODEL_DIR` y `MILLM_MODEL_DIRS` con bloqueo de *path traversal*; servidor Rust/Python escuchando solo en `127.0.0.1` con validación de `Host`/`Origin`, `Content-Type` y API Keys guardadas únicamente como hash SHA-256.
- **Licencia MIT:** código fuente distribuido bajo [LICENSE](./LICENSE). El software se entrega *"tal cual"* (*"AS IS"*), sin garantías ni responsabilidad de los autores por usos derivados.
- **Uso responsable:** `MiLLM-Studio` provee herramientas de ingeniería, entrenamiento y evaluación de LLMs y **no distribuye pesos ni corpus dañinos**. Quien entrene, ajuste, publique o despliegue un modelo derivado asume plena responsabilidad por sus datos, licencias y cumplimiento ético/legal.

```bibtex
@software{millm_studio_2026,
  author  = {Valentino and MiLLM-Studio Contributors},
  title   = {MiLLM-Studio: Plataforma modular desde cero en PyTorch y Rust para entrenar, evaluar, fusionar y ejecutar LLMs propios en español y código},
  year    = {2026},
  version = {2.0.0},
  license = {MIT}
}
```
