# Arquitectura y análisis de mejoras (`MiLLM-Studio`)

Este documento resume qué se tomó como referencia conceptual del código abierto de **MiniMind** (`jingyaogong/minimind`), de **nanoGPT / modded-nanogpt** y de **`google-colab-cli` (`0.8.1`)**, qué limitaciones reales tenían, y qué construimos desde cero en **MiLLM-Studio**.

> **Nota sobre REA (`reverse-engineer-anything`):** tanto MiniMind como `google-colab-cli` son proyectos open-source en Python cuyo código fuente ya es legible directamente, por lo que no se requirió ingeniería inversa de binarios cerrados: se inspeccionaron las fuentes y se reescribió una arquitectura superior limpia desde cero.

---

## 1. Diagnóstico de las referencias inspeccionadas

### A. MiniMind (`jingyaogong/minimind`)
- **Lo bueno:** arquitectura Transformer moderna compacta (RMSNorm, RoPE, SwiGLU) en PyTorch puro, fácil de leer y modificar.
- **Limitaciones encontradas al usarlo en Colab para español + código:**
  1. **Vocabulario de 6.400 tokens dominado por chino (~80 %):** palabras comunes en español como `hola`, `como`, `para` o `una` se parten en caracteres/bytes individuales, multiplicando la longitud de las secuencias y dificultando el aprendizaje.
  2. **Pérdida de cómputo por padding en pre-entrenamiento:** cada ejemplo se rellena con tokens `<|pad|>` hasta `max_seq_len`.
  3. **Sin estabilizadores modernos de entrenamiento:** usa `AdamW` clásico sin `QK-Norm` ni `z-Loss`, lo cual obliga a usar learning rates conservadores y converge más lento.
  4. **Organización dispersa:** scripts repartidos entre raíz y `trainer/` con rutas relativas frágiles (`../out`, `../dataset`).

### B. `google-colab-cli` (`0.8.1`)
- **Lo bueno:** permite crear sesiones T4, ejecutar código en el kernel remoto y bajar archivos desde Windows sin instalar WSL 2.
- **Limitaciones encontradas en uso real con PC de 4 GB de RAM:**
  1. **`subprocess.run(...)` silencia la salida:** dentro del kernel IPython de Colab, los subprocesos sin `stdout=PIPE` escriben al descriptor del contenedor y no devuelven el progreso (`loss`, `wget`, `nvidia-smi`) al cliente.
  2. **Timeout por silencio de `30s`:** el valor por defecto corta `colab exec` apenas un script tarda medio minuto sin imprimir.
  3. **`colab download` carga el archivo completo en JSON base64:** descargar un archivo grande (>100 MB) de golpe consume demasiada memoria en equipos con 4 GB de RAM.
  4. **`ipykernel` inyecta `-f .../kernel-*.json` en `sys.argv`:** cualquier script que use `parser.parse_args()` falla al iniciarse si no usa `parse_known_args()`.

---

## 2. Soluciones implementadas desde cero en `MiLLM-Studio`

| Área | Versión base anterior | Mejora en `MiLLM-Studio` |
|---|---|---|
| **Tokenizador** | 6.400 tokens (~80 % chino) | **Byte-Level BPE propio de 16.384 tokens** entrenado en español + código, con IDs especiales fijos `0..6`. |
| **Atención & Estabilidad** | Atención estándar sin normalizar `Q/K` | **GQA + RoPE + SDPA + QK-Norm** (RMSNorm sobre `Q` y `K` por cabeza antes de RoPE) + **z-Loss** (`1e-4 * logsumexp(logits)^2`). |
| **Optimizador** | Solo `AdamW` | **Híbrido `Muon + AdamW`** (`muon.py`): Newton-Schulz de 5 pasos sobre matrices 2D ocultas + `AdamW` en embeddings/normas. |
| **Dataset Pretrain** | JSONL leído línea a línea con padding | **Empaquetado binario `uint16` (`np.memmap`)**: 100 % de tokens útiles, RAM mínima y lectura aleatoria por bloques. |
| **Auto-mejora RL** | Sin verificador automático de código | **Bucle GRPO (`train_grpo.py`)** con banco de ejercicios en español y **verificador real en subproceso aislado**: validación AST (allowlist de imports, sin dunders ni atributos peligrosos), `builtins` restringidos, resultado por archivo temporal privado (no se confía en `stdout`), timeout configurable `--verifier_timeout` (default `10.0` s) y recompensa = fracción de tests pasados (`0.0` si no pasa ninguno). |
| **Carga de checkpoints** | `torch.load(..., weights_only=False)` sin límites | **`weights_only=True`** en `model.py`, `merge_models.py`, `train_pretrain.py`, `train_sft.py` y el script Colab de `chat_cli.py`; `numpy_engine.py` con unpickler restringido + límites anti zip-bomb y validación de tensores. |
| **Orquestador Colab** | Llamadas crudas a `colab` | **`colab_runner.py`**: streaming línea a línea, `--timeout 0`, timeout local en `exec_streaming` (`124` si vence; `0` = sin límite), descarga por fragmentos (`--chunk_mb`, default `50 MB`) con `expected_sha256` opcional (borra el archivo si no coincide) y reensamblado en streaming (<2 MB RAM); `colab.exe` se resuelve con `COLAB_EXE` o `PATH`. |
| **Web UI local** | Sin interfaz local | **`web_ui.py`** en `127.0.0.1:7860` valida `Content-Type` JSON, `Content-Length`, `Host`/`Origin` locales y rangos de muestreo; `ckpt` acotado a nombres dentro de `model_dir` y `params_m` real (`0` sin modelo). |
| **Experiencia de usuario** | Script CLI en chino | **`chat_cli.py` + `start_chat.bat`**: chat interactivo en español en terminal, modo `--colab` o `--local` (con cuantización `int8`), streaming UTF-8 incremental y thinking visible en streaming. |

---

## 3. Compatibilidad hacia atrás (`v1` y `v2`)

`MiLLM.from_checkpoint()` detecta automáticamente si un checkpoint pertenece a la primera arquitectura (`MiLLM-ES v1`, sin claves `q_norm`/`k_norm`, `use_qk_norm=False`) o a la arquitectura mejorada (`v2`, `use_qk_norm=True`), permitiendo cargar e inspeccionar cualquier modelo entrenado sin errores.

- **Historial:** el antiguo `millm_core.py` (API de "MiLLM-ES-Pro", con capas `input_layernorm`/`post_attention_layernorm`) quedó archivado en `legacy/`; no lo importa `millm_studio` y sus nombres de capas no coinciden con la arquitectura actual (`input_norm`/`post_attn_norm`).
