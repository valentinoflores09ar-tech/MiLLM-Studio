# Roadmap de MiLLM-Studio (Fases 1 a 6)

---

## Fase 1 (`v1.4.0`) — Credibilidad ML, Métricas Reales y Primer `MiLLM-ES 150M` ✅ COMPLETADA

1. **Formato seguro `.safetensors` (`millm_studio/safetensors_io.py`):**
   - Lectura, escritura atómica e inspección de cabecera (`export-safetensors`) sin PyTorch ni `pickle`, integrado en `numpy_engine.py`, `web_ui.py`, `merge_models.py` y `export_gguf.py`.
2. **Métricas científicas invariantes al vocabulario (`millm_studio/metrics.py`):**
   - Split held-out determinístico en `data --val_mb` (`val_tokens.bin`, `val_heldout.txt`, `val_meta.json`), cálculo de `val_bpb`, `val_ppl` y `val_loss` puro sin `z-Loss`, más logs `out/metrics.jsonl`.
   - **Ablación medida (`53.5M`, 300 pasos, `seq_len=512`):** `Muon + QK-Norm + z-Loss` redujo `val_bpb` de `1.9289` (`AdamW`, `val_ppl=208.05`) a **`1.7768`** (`val_ppl=136.60`, `-34.3 %` ppl), y el vocabulario `16,384` superó a `8,192` en compresión por byte (`val_bpb 1.6597` vs `1.6908`).
3. **Evaluación con rúbrica (`millm_studio/benchmark.py`, `eval/golden_prompts.json`, 40 recetas):**
   - Conjunto fijo de **20 prompts golden** (`keywords`, `python_tests` en sandbox AST y `regex_answer`) y expansión a **40 recetas** validadas en `training_scripts/`.
4. **Exportación GGUF v3 + Ollama + Paridad (`export_gguf.py`, `tools/verify_gguf_parity.py`):**
   - Mapeo `qwen3` con `QK-Norm`, `--modelfile <ruta>`, `--chunk_mb` y verificación numérica de paridad tensor a tensor.
5. **Modelo entrenado `MiLLM-ES 150M` (`148,667,264` parámetros únicos, 0 % pesos prestados):**
   - Pre-entrenamiento `3,000` pasos (`~196.6M` tokens, L4 `bf16`): `val_loss = 3.3120`, `val_ppl = 27.44`, **`val_bpb = 1.1890`**.
   - Post-entrenamiento: SFT multi-turno (`19,697` diálogos con máscara `-100`), Reason R1 `<think>` (`500` pasos) y prueba DPO (`120` pasos), seleccionando `millm_es_150m_reason_fp16.pt` vía Release Gate (`8/20` golden, `3/7` código Python AST, `distinct_2=0.893`, paridad GGUF `179/179` tensores `max_abs_diff = 0.003429 < 0.02 OK`).

---

## `MiLLM-ES v2` (`88M` Chat Limpio 100 % desde cero) ✅ COMPLETADO Y VERIFICADO

Entrenamiento limpio enfocado en conversación cotidiana en español y programación básica (`100 %` pesos propios, sin `<think>` forzado en charla casual):

- **Arquitectura y corpus:** `85,741,824` parámetros (`88M` preset: `768 / 12 / 12:2 / 2048`, vocabulario BPE `16,384`, contexto `1024`) entrenado en Colab Pro `NVIDIA L4` (`bf16`, `~20,200 tok/s`) sobre corpus filtrado (`298,036,272` tokens train, `925,653` tokens val `val_bpt=4.183848` y `34,740` diálogos SFT limpios tras descartar `43,466` ejemplos ruidosos de HF).
- **Métricas finales:** Pre-entrenamiento `4,000` pasos → **`val_loss = 3.2988`**, **`val_ppl = 27.08`**, **`val_bpb = 1.1348`**. Ganador tras SFT (`2` épocas, `2,170` pasos): **`millm_v2_sft_clean_fp16.pt`** con **`9/20` golden**, **`4/7` código Python AST**, `distinct_2 = 0.835`, `val_bpb = 1.2661` (superando tanto al `150M` anterior como a `light_mixed` `7/20`).
- **Exportación, paridad y CPU (`llama.cpp b13418` en 4 GB RAM sin AVX2):** paridad GGUF `qwen3` verificada **`135/135` tensores** (`max_abs_diff = 0.00350189 < 0.02`); **`Q8_0`** (`100.25 MB`) a **`1.6–2.1 tok/s` generación / `7.6–9.0 tok/s` prompt** (y `Q4_K_M` en `58.93 MB`). Verificado localmente respondiendo con coherencia en español (`"tengo hambre"`, funciones Python, cero `<think>` y cero alucinaciones).

---

## Fase 2 (`v2.0`) — Núcleo Nativo en Rust para PCs de 4 GB ✅ IMPLEMENTADA Y VERIFICADA

Crate en **[crates/millm-studio/](./crates/millm-studio/Cargo.toml)** con compilación automática en nube vía **[.github/workflows/rust-release.yml](./.github/workflows/rust-release.yml)** (Windows x64 AVX2 / portable sin AVX2 y Linux x64, verificado con `fmt=0`, `clippy=0` y `11/11` tests pasando):

- **Servidor HTTP compatible OpenAI + Seguridad (`axum` + `rust-embed`):** `/v1/models`, `/v1/chat/completions` (JSON y SSE streaming), filtro anti-DNS rebinding en `Host`/`Origin` (incluyendo CORS acotado a `localhost` para `MiLLM-Web`), API Keys `millm_sk_*` guardadas **solo como hash SHA-256** (`subtle::ConstantTimeEq`) y canonicalización anti-*path traversal* (`Serve`, `Merge`, `Models`, `Keygen`, `VerifySha256`).
- **Merge BTM en *streaming* (`safetensors` + `memmap2`):** fusión tensor por tensor (`Linear`, `SLERP`, `Task Arithmetic`, `TIES`, `DARE-TIES`) manteniendo en RAM un solo tensor a la vez (`< 200 MB` incluso en modelos `120M–250M`), resolviendo el OOM de NumPy `fp32`.
- **Web UI embebida liviana (`crates/millm-studio/web/index.html`):** Chat con `<think>` colapsable, **X-Ray Inspector** (entropía/Top-3), **Split Compare** secuencial (carga A → libera → carga B), **Model Manager** con alerta de ajuste en 4 GB RAM, **Colab Sync** leyendo `metrics.jsonl` y generador de API Keys.
- **Puente nativo `llama.cpp`:** integración con `llama-cli` / `llama-completion` cuando esté en `PATH`, más modo vista previa determinístico para tests y CI.

---

## Fase 3 — Salto a `MiLLM-ES 250M`, Calidad Conversacional y Hugging Face Hub 📅 PRÓXIMA

Objetivo: dar el salto real de fluidez y seguimiento de instrucciones manteniendo pesos 100 % propios y compatibilidad GGUF:

- **Pre-entrenamiento a escala Chinchilla (`29_pretrain_250m_es.py`):** `~247M` parámetros (`1024 / 19 / 16:4 / 2816`, vocab `32k` o `16k` medido por `val_bpb`, contexto `2048`), entrenado sobre **`1.5B–3B+` tokens limpios** en español + código Python en múltiples tramos reanudables respaldados en Google Drive (A100/L4).
- **Cooldown WSD (`31_pretrain_cooldown_wsd.py`) + Fusión BTM/TIES de especialistas (`40_pipeline_btm_5_ramas_completo.py`):** mezcla de ramas (Chat, Código+GRPO, Razonamiento `<think>`, Conocimiento/Redacción) sin anclas duplicadas de saludo.
- **Publicación oficial en Hugging Face Hub:** subida de `.safetensors`, `GGUF Q8_0` y `Q4_K_M` (`llama-quantize`), `tokenizer.json`, `Modelfile` y Model Card reproducible con benchmarks completos.

---

## Fase 4 (`v3.0`) — MoE Compacto y Contexto Largo Progresivo ✅ CÓDIGO Y RECETAS IMPLEMENTADAS (ENTRENAMIENTO GPU PENDIENTE)

1. **Arquitectura MoE compacta (`SparseMoE`) desde cero:**
   - Implementada en `millm_studio/model.py` con receta lista en **[training_scripts/41_pretrain_moe_compacto_es.py](./training_scripts/41_pretrain_moe_compacto_es.py)** para modelos `~400M` totales activando solo **`~100M` activos por token** (`top-2` expertos ligeros SwiGLU + router balanceado).
2. **Contexto largo progresivo (`4K → 16K → 32K+`) y KV-cache `int8`:**
   - Implementado **`RoPE YaRN`** + `_QuantKVCache` (`--kv-int8`) en `millm_studio/model.py`, receta **[training_scripts/42_contexto_largo_yarn_16k.py](./training_scripts/42_contexto_largo_yarn_16k.py)** y pruebas en `tests/test_phase4_moe_yarn.py`. Pendiente de corrida completa en GPU.

---

## Fase 5 — `MiLLM-Web` (`MiLLM Arena ES` Pública) ✅ COMPLETA EN ESCRITORIO

Aplicación web independiente 100 % estática en carpeta propia (`C:\Users\valen\Desktop\MiLLM-Web\`), sin paso de compilación y optimizada para PCs de 4 GB:

- **Chat Studio multi-hilo:** historial en `localStorage`, presets en español, streaming SSE (`AbortController`), bloques `<think>` colapsables, resaltado seguro anti-XSS y **Modo Demo Offline**.
- **Arena A vs B + Ranking Elo local:** evaluación secuencial (A y luego B), **Modo ciego**, votación (`Ganó A`, `Ganó B`, `Empate`, `Ambos malos`) y guardado **opt-in** directo a `.jsonl`.
- **Laboratorio DPO & Curador:** edición inline, filtro, formulario *“¿Cómo debería haber respondido?”* y descarga en 1 clic de `preferencias_arena_dpo.jsonl` y `sft_curado_es.jsonl`.
- **MiLLM Lab + Conexión + Auth:** visor local (`FileReader`) para graficar `metrics.jsonl` en `<canvas>` y comparar `release_gate.json`, presets rápidos (`:7860`, `llama-server :8081`, Ollama `:11434/v1`), Google Identity Services (GIS) opcional + **Modo Invitado**, y tema Oscuro/Claro.

---

## Fase 6 — Soberanía Total (100 % Herramientas Propias desde Cero) 🚧 PARCIALMENTE IMPLEMENTADA

Eliminar progresivamente dependencias externas de terceros en tokenización, inferencia y datasets:

1. **Tokenizador Byte-Level BPE 100 % propio en Rust (`crates/millm-tokenizer/`):** ✅ IMPLEMENTADO Y VERIFICADO (`train`, `encode`, `decode`, `info`, `5/5` tests unitarios verdes en Workspace CI + compilación en `rust-release.yml`).
2. **Motor de inferencia cuantizada `Q8_0` / `Q4_0` propio en Rust puro:** 📅 PENDIENTE — ejecución nativa de `.gguf`/`.safetensors` dentro de `millm.exe` con SIMD portable, sin depender de `llama-cli`, Ollama ni Python.
3. **Datasets propios curados en español y programación:** 🚧 EN PROGRESO — filtrado estricto anti-ruido ya aplicado en `MiLLM-ES v2` y recetas `25`/`26`/`33`, listo para retroalimentarse con correcciones y pares curados desde `MiLLM-Web`.

---

## Próximas Versiones: `v2.1` y `v2.2` — Plataforma Autónoma & UX sin Fricción (TODO)

Hoja de ruta acordada para transformar `millm.exe` + `MiLLM-Web` en una plataforma accesible para cualquier persona sin conocimientos de programación:

### `v2.1` — Autonomía, BYOK y Onboarding cero fricción

1. **Onboarding rápido de 60 segundos (3 pasos):** al abrir `millm.exe`, detecta automáticamente la RAM y CPU del equipo, recomienda qué tamaños corren bien (ej. `53M`–`88M` en PCs de 4 GB) y guía en 3 clics entre *"Probar una IA"* o *"Entrenar la mía"*.
2. **Copiloto Entrenador BYOK + Generador de Datasets + GPU Cloud Autónoma:**
   - Conexión segura por API Key propia del usuario (Gemini, OpenAI, Claude o DeepSeek, guardada solo localmente).
   - Conversión automática de apuntes del usuario (`.pdf`, `.txt`, `.md`) en preguntas y respuestas limpias para SFT.
   - Orquestación con lenguaje natural (*"Armame un modelo de 88M de mis apuntes con tope de \$2"*): estima costo/tiempo, pide **1 clic de confirmación con tope duro de gasto**, alquila GPU por API oficial (**Modal / RunPod / HF Jobs** + **Modo Colab 1-Clic** oficial abriendo `MiLLM_Studio_Colab.ipynb`), monitorea `loss` y `val_bpb` con freno automático si diverge, corre el Release Gate, exporta a `.gguf`, verifica SHA-256 y **apaga la GPU automáticamente** al finalizar.
3. **Plantillas de personalidad en 1 clic ("Recetas sin jerga"):** selector visual entre *Charla cotidiana ES*, *Tutor escolar*, *Asistente de Python* o *Cuentos/Rol*, configurando corpus, filtros y pruebas sin exponer `lr`, `muon_lr` ni `top_p`.
4. **Auto-cuantizador inteligente ("Modo 4 GB"):** alerta visual (amarillo/rojo) cuando un modelo supera la memoria cómoda del equipo y botón en 1 clic para comprimirlo a `Q4_K_M`.
5. **Inicio de sesión unificado con Google (`MiLLM-Web` + `millm.exe`):** Google Identity Services (GIS, **ya activo en `MiLLM-Web`**) sincronizado con flujo nativo **OAuth 2.0 + PKCE vía loopback local `127.0.0.1`** en `millm.exe` (`millm login`, sin contraseñas ni secretos embebidos en el binario, perfil guardado en almacenamiento local seguro y manteniendo siempre el **Modo Invitado offline**).

### `v2.2` — Mejora Continua, Publicación y Ecosistema

6. **Compartir tu modelo en 1 clic ("Publicar & Tarjeta"):** empaqueta únicamente `.gguf` (`Q4_K_M`/`Q8_0`), `.safetensors`, `tokenizer.json`, `Modelfile` y una **Model Card automática** con los resultados reales del Release Gate, lo sube en 1 clic a **Hugging Face Hub** y genera un enlace/código para importarlo directo en `millm.exe` o `MiLLM-Web`.
7. **Botón inline "Corregir y Enseñar" dentro del chat:** botón con lápiz en cada respuesta del modelo para escribir la respuesta correcta y guardar el par al instante; al juntar `50–100` correcciones, un botón **"Mejorar mi IA con mis correcciones"** ejecuta un ajuste rápido LoRA/DPO.
8. **Semáforo de calidad entendible (junto a `val_bpb`):** panel claro con indicadores 🟢/🟡/🔴 por categoría (`Charla`, `Python`, `Alucinaciones`) y velocidad estimada en el equipo local.
9. **Conector en 2 clics a Discord / Telegram / VS Code:** asistente que genera la configuración lista apuntando a `millm serve` local protegido con API Key `millm_sk_*`.

---

## Horizonte Frontera (Estándar DeepSeek — `1B → 7B+ MoE` & Agentes) 🎯 LARGO PLAZO

Hoja de ruta de ingeniería seria para competir técnicamente en arquitectura, datos y capacidad real con laboratorios abiertos de primera línea:

1. **Arquitectura nivel DeepSeek (`1B → 7B+ MoE` sobre `100B–1T+` tokens):**
   - **MLA (*Multi-Head Latent Attention*):** compresión de caché KV de bajo rango para escalar longitud de contexto y velocidad de decodificación sin explotar VRAM/RAM.
   - **SparseMoE con balanceo *aux-loss-free*:** enrutamiento fino de expertos ligeros SwiGLU en `FP8` / `bf16` con pipeline distribuido multi-GPU (`FSDP` / `TP` / `PP`).
   - **`YaRN` 32K–128K + RL verificable (GRPO a escala):** entrenamiento por refuerzo en matemáticas simbólicas, compilación/tests reales y síntesis de código largo sin saturación de recompensa.
2. **Herramientas nativas del modelo de IA (*Tool Calling* y Agentes):**
   - **Function Calling tipado:** invocación JSON estructurada controlada por gramática/esquema.
   - **Sandbox Python ejecutable:** ejecución aislada para verificar cálculos, scripts y análisis antes de responder.
   - **Lectura de archivos y RAG local:** indexación directa de repositorios, PDFs y apuntes en disco con citas de líneas reales.
   - **Búsqueda web verificada y conectores MCP:** integración estándar de herramientas externas mediante *Model Context Protocol*.
3. **Empaquetado Setup Windows `.exe` + Portal Web (`MiLLM-Web`):**
   - Instalador oficial compilado desde GitHub Releases (`rust-release.yml`) con botón directo de descarga en `MiLLM-Web`, catálogo transparente de **Herramientas del Usuario en `.exe`** vs **Herramientas del Modelo**, APIs BYOK, GPU Cloud Autónoma y trazabilidad científica de métricas (`metrics.jsonl` + `release_gate.json`).

---

## Fase 7 (Propuesta) — Fábrica de Datos Limpios y Destilación Verificada (*Data Factory*) 🧪 PROPUESTA

La mayor diferencia entre un modelo chico que repita muletillas y un `250M–300M` que converse con fluidez está en los datos:

1. **Deduplicación global (`MinHash / LSH`) + filtrado de naturalidad ES:** eliminar respuestas robóticas repetitivas (como anclas duplicadas que monopolizan preguntas simples) antes de tokenizar.
2. **SFT en `1` sola época con alta variedad multi-turno:** enseñar al modelo a **hablar y hacer preguntas básicas de seguimiento**, aclaraciones y repreguntas naturales en español sin sobreajustar frases plantilla.
3. **Destilación sintética verificada:** generación de pares pregunta/respuesta, lógica y código verificados automáticamente con sandbox AST y rúbricas estrictas antes de entrar al corpus.

---

## Fase 8 (Propuesta) — Benchmark Público (`MiLLM-Bench ES`), Despliegue Cloud y Comunidad 🌐 PROPUESTA

Publicar el proyecto para que cualquier persona (y docentes) prueben el modelo en vivo sin depender de tu PC de 4 GB:

1. **Frontend en Cloudflare Pages / GitHub Pages:** subir `MiLLM-Web` gratis con HTTPS (botón de descarga de `millm.exe`, Chat Studio, Arena A vs B y MiLLM Lab).
2. **Inferencia pública 24/7 en Hugging Face Spaces (CPU):** contenedor Docker liviano con `llama-server` exponiendo `/v1/chat/completions` para el modelo GGUF.
3. **Proxy de seguridad (Cloudflare Worker):** validación real de JWT de Google Sign-In, rate limiting por usuario y almacenamiento seguro opt-in de votos para DPO continuo.
4. **`MiLLM-Bench ES` (100+ casos):** evaluación pública estandarizada de conversación cotidiana, seguimiento de tema, comprensión de preguntas básicas y tasa de alucinación para comparar cada versión (`53M` → `88M` → `300M` → `MoE`).

---

## Plan de Retome (Cuando la cuota de Antigravity vuelva al 100 %)

1. **Inventario y separación limpia de los 3 modelos locales actuales (no mezclar pesos viejos en el nuevo entrenamiento):**
   - **Activo principal hoy (`MiLLM-ES v2`, `88M`):** `C:\Users\valen\.gemini\antigravity\scratch\mi-llm-es-v2-chat\` (`millm-es-v2-88m-q8_0.gguf` `100.25 MB`, `q4_k_m` `58.93 MB`, `.safetensors` `163.55 MB`) — mejor métrica actual (`val_bpb = 1.1348`, `9/20` golden, `4/7` código AST, ~`2 tok/s` local).
   - **Histórico para archivo / comparación en Arena (`MiLLM-Pro 53M`):** `C:\Users\valen\.gemini\antigravity\scratch\mi-llm-pro-53m\` (`1,855.7 MB`). Se puede archivar aparte o comparar en Arena A vs B.
   - **Referencia externa (`MiniMind`):** `C:\Users\valen\.gemini\antigravity\scratch\minimind-modelo-entrenado\` (`64 MB`). Referencia aislada, no mezclar en checkpoints propios.
2. **Entrenamiento 100 % desde cero de `MiLLM-ES v3` (`~250M–300M` parámetros) en `NVIDIA A100` (o `H100` en cloud):**
   - *(Nota hardware: en Colab Pro la GPU tope de gama es **`A100`** — o **`H100`** en proveedores cloud como Modal/RunPod — no `T100`.)*
   - Arrancar **desde 0** (`~250M–300M` parámetros, vocabulario BPE propio `32K` o `16K` medido por `val_bpb`, contexto `2048`), entrenado sobre **`2B–4B+` tokens limpios** en tramos con respaldo en Google Drive + disco local para que aprenda español fluido, preguntas básicas y conversación estable sin cambiar de tema.
   - Post-entrenamiento: **`1` época de SFT** multi-turno variado (aprendiendo a preguntar y repreguntar con naturalidad) + **DPO** curado.
3. **Integrar el logo creado por Valentino:** incorporarlo en `MiLLM-Web` (cabecera + favicon), en `millm.exe` (`.ico`) y en `README.md`.
4. **Publicación inicial:** hacer `git push` limpio de `MiLLM-Studio` a GitHub (compila `millm.exe` y `millm-tokenizer.exe` en GitHub Releases), subir `MiLLM-Web` a **Cloudflare Pages** / **GitHub Pages**, y levantar el **Hugging Face Space** para pruebas públicas.

---

*Historial previo preservado: hitos `v1.3.0` (`TIES`, `DARE-TIES`, `export-gguf`, `LoRA`, `data v2`, `DPO`, `upload_chunked`) y `v1.4.0` completados en el código base.*
