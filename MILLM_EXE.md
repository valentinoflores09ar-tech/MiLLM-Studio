# `millm.exe` — Documento propio del ejecutable

Estado: **2026-12-22** · Repo: `MiLLM-Studio` · Sin commit ni push.

Este documento es la referencia dedicada al ejecutable `millm.exe` (y su binario hermano
`millm-tokenizer.exe`): qué hace hoy, cómo está construido, qué límites tiene y qué se
diseñó para la siguiente etapa. El resto del proyecto (entrenamiento, datasets, web,
notebooks) sigue documentado en `README.md`.

> **Cuidado con los estados:** este repo tiene cambios de la Fase 6a (motor nativo Rust)
> en el *working tree*, todavía sin commitear. El `README.md` puede mostrar la Fase 6a
> como pendiente; la fuente de verdad del binario es este documento y el código en
> `crates/`.

---

## 1. Qué es

`millm.exe` es el runtime local en Rust de MiLLM-Studio, pensado para PCs con pocos
recursos (objetivo: 4 GB de RAM sin GPU). No requiere Python ni `llama.cpp` cuando usa el
motor nativo, y se distribuye compilado desde GitHub Actions en tres variantes:

- Windows x64 portable (sin AVX2, compatible con SSE3/SSSE3)
- Windows x64 con AVX2
- Linux x64

El flujo de release está en `.github/workflows/rust-release.yml`: corre `fmt`, `clippy` y
`test`, compila `cargo build --release --workspace` y sube los binarios como artefactos.

---

## 2. Estado actual verificado (motor incluido en working tree)

### 2.1 Subcomandos

| Subcomando | Qué hace | Estado |
|---|---|---|
| `millm serve` | Servidor HTTP OpenAI-compatible (`/health`, `/v1/models`, `/v1/chat/completions` JSON y SSE) + Web UI embebida. Opciones: `--models-dir`, `--metrics`, `--keys-file`, `--port`, `--allow-lan`, `--require-auth`, `--preview-only`. | Implementado |
| `millm generate` | Genera texto con el motor nativo Rust desde un `.gguf`: `--model`, `--prompt`, `--max-tokens`, `--temperature`, `--top-p`, `--repeat-penalty`, `--seed`, `--xray`, `--raw-prompt`. | Implementado en working tree (Fase 6a) |
| `millm merge` | Merge BTM en streaming tensor por tensor (`linear`, `slerp`, `task_arithmetic`, `ties`, `dare_ties`) con pico de RAM menor a 200 MB. | Implementado |
| `millm models` | Inventario de `.gguf` / `.safetensors` y estimación de ajuste a RAM de 4 GB. | Implementado |
| `millm keygen` | Genera una API key local `millm_sk_...`; guarda solo su hash SHA-256. | Implementado |
| `millm verify-sha256` | SHA-256 en streaming de un archivo, con comparación opcional contra el hash esperado. | Implementado |
| `millm steer` | Abliteración Direccional Multi-Rango (ARA) y Weight Steering en streaming (`< 200 MB` RAM, 100 % MIT) sobre `.safetensors`. | Implementado |

`millm-tokenizer.exe` es un binario separado con cuatro subcomandos: `train`, `encode`,
`decode` e `info`.

### 2.2 Motor y backends

- **Parser GGUF v3** (`src/gguf.rs`) con `memmap2`: cabecera, metadatos tipados y tabla de
  tensores; separa `InvalidGguf` de `UnsupportedGguf`.
- **Cuantizaciones** (`src/quant.rs`): `F32`, `F16`, `Q4_0` y `Q8_0`; matvec/matmul sobre
  bloques sin descomprimir la matriz completa.
- **Motor nativo** (`src/native_engine.rs`): modelos densos `llama` y `qwen3` con GQA,
  QK-Norm opcional, RoPE `linear` (o sin scaling), RMSNorm, SwiGLU, `lm_head` atado o
  separado, KV-cache incremental y plantilla de chat MiLLM-ES.
- **Sampler** (`src/sampler.rs`): greedy, temperatura, top-p, repeat penalty, `seed` y
  traza X-Ray por token (probabilidad, entropía, top-K).
- **Cadena de backends** (`AutoBackend`): motor nativo Rust → `llama-cli`/`llama-completion`
  si el GGUF es válido pero no soportado y el binario está en `PATH` → `EchoTestBackend`.
  Un GGUF inválido propaga el error, no hace fallback. `--preview-only` fuerza Echo.
- **Web UI embebida** (`web/`, embebida con `rust-embed` con ruta corregida `/assets/*` y `/favicon.ico`): chat, `<think>` colapsable, X-Ray Inspector, pestaña **Copiloto BYOK** con confirmaciones 🟡, Split Compare A vs B, **Modelos y Hardware** multi-PC (4–64 GB), Colab Sync (lee `metrics.jsonl`), **Vincular Web (Pairing 6 dígitos)**, gestor de API keys y botón **Buscar actualización** (consulta GitHub Releases).
- **Icono nativo Windows (`build.rs`):** `winresource` embebe `web/assets/favicon.ico` en `millm.exe` durante las compilaciones Windows (`windows-latest`).

### 2.3 Autenticación local (lo que existe hoy)

- Claves locales `millm_sk_*` generadas con `millm keygen`; el archivo guarda únicamente
  el hash SHA-256 y la verificación es en tiempo constante (`subtle`).
- `Authorization: Bearer ...` protege las rutas `/v1/*` cuando la auth está activa (y acepta sesiones de Pairing loopback `X-Pairing-Token`).
  `--allow-lan` exige al menos una clave configurada. El filtro de `Host`/`Origin` anti-DNS-rebinding permite loopback y el origen oficial `https://millm-studio-web.web.app`. Las rutas `/api/copilot/*` y `/api/pairing/*` están bloqueadas estrictamente a loopback incluso con `--allow-lan`.
- **Almacén de credenciales BYOK (`src/secrets.rs`):** usa Windows Credential Manager (`keyring` `windows-native`) en Windows, archivo privado `0600` en Linux headless y `InMemorySecretStore` en tests. Ninguna clave aparece en logs, errores, SSE ni respuestas HTTP.

### 2.4 Límites conocidos del motor nativo

- Solo modelos densos `llama` / `qwen3`; **MoE** (`expert_count > 0`, tensores `_exps` /
  `ffn_gate_inp`) devuelve `UnsupportedGguf` y hace fallback.
- RoPE solo `linear` o ausente; **YaRN** se rechaza con `UnsupportedGguf`.
- Cuantizaciones `Q4_K` / `Q6_K` no soportadas por el motor nativo (fallback).
- Forward escalar sin SIMD/GPU explícito: en perfil `dev` mide ~0.12 tok/s con el 88M
  `Q8_0`; falta medir un build optimizado.
- Sin streaming token a token (el SSE del servidor arma la respuesta completa).
- KV-cache sin ventana deslizante ni *context shifting*: al llenar `context_length` corta.
- Un solo modelo en caché nativa a la vez.

### 2.5 Comandos de verificación

Desde `crates/` (con `cargo` en el `PATH`):

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo test --workspace --offline
```

La última corrida verificada (2026-12-21): `fmt` OK, `clippy` sin warnings, `cargo test --workspace --offline`
OK (22 tests de la lib core —incluye 5 de `update_check`—, 7 del motor nativo, 4 de
seguridad/API y 7 del tokenizador; 40 en total).
`cargo test` genera artefactos en `crates/target/` (ignorado por git); el `.exe`
distribuible se compila solo en el workflow de release.

---

## 3. Tres capas que no hay que mezclar

| Capa | Qué es | Estado |
|---|---|---|
| **Herramientas del usuario** | Lo que el binario ya ofrece para operar MiLLM-Studio: servidor OpenAI, auth local, merge BTM, tokenizador, X-Ray, Split Compare, Colab Sync, inventario de modelos. | Implementadas en su mayoría |
| **Copiloto / agente BYOK** | Un chat dentro de `millm.exe` donde el usuario carga su propia API key de un proveedor externo y le pide tareas; el agente llama a una lista cerrada de herramientas seguras ejecutadas por Rust. | **Implementado en working tree (Etapas 1–2)** |
| **Herramientas del modelo MiLLM** | Capacidades agénticas propias del modelo entrenado (tool calling JSON, sandbox Python, RAG local, búsqueda web, MCP). | **Hoja de ruta** (salvo GRPO/razonamiento, que son entrenamiento, no runtime) |

`millm.exe` ahora incluye el **Copiloto BYOK (Etapas 1–2)**, **Pairing loopback de 6 dígitos**, **detección real de hardware multi-PC (4–64 GB RAM)** y **`ColabHandoffBackend`** (URL oficial + `run.json`, nunca `colab.exe`). Quedan para etapas futuras OAuth PKCE de Drive (Etapa 3) y `CloudGpuBackend` pago (Etapa 4).

---

## 4. Diseño propuesto — Copiloto BYOK + entrenamiento remoto

> Estado: **Etapas 1–2 implementadas en working tree (2026-12-22)** según el spec en
> [`docs/superpowers/specs/2026-12-20-copiloto-byok-colab-design.md`](docs/superpowers/specs/2026-12-20-copiloto-byok-colab-design.md).
> El notebook de Colab incluye `MODO = "300m"` (receta `47`) + Colab Live QR para `MiLLM-Box`.
> Restricción explícita cumplida: **no se usa la sesión de Colab del usuario ni del
> desarrollador**, ni cookies, ni `colab.exe`, ni `google-colab-cli`.

### 4.1 Piezas

Módulos previstos en `crates/millm-studio/src/`:

- `copilot/` — bucle del agente: mensaje del usuario → LLM → `tool_call` JSON → ejecutor
  Rust → resultado → repetir, con máximo de pasos y cancelación.
- `copilot/providers.rs` — adaptadores de proveedor. Para v1: **OpenAI-compatible**
  (OpenAI, DeepSeek, OpenRouter, Ollama/vLLM local) y **Gemini**.
- `secrets.rs` — API keys y tokens guardados en el **Administrador de credenciales de
  Windows** / Secret Service de Linux (crate `keyring`). Nunca se escriben en archivos de
  configuración, logs, eventos SSE ni en la UI. La API solo informa `configured: true`.
- `compute/` — trait `ComputeBackend` con dos implementaciones (ver 4.3).
- `runs/` — manifiesto y log auditable de cada corrida (`run.json`, `events.jsonl`) sin
  secretos ni contenido sensible.

La interfaz será una pestaña mínima “Copiloto” en la Web UI embebida más endpoints
`/api/copilot/*`; el diseño visual final queda libre para hacerlo después.

### 4.2 Herramientas y permisos

Lista cerrada con JSON Schema y tres niveles, sin shell libre ni acceso arbitrario a
Windows:

| Nivel | Herramientas v1 |
|---|---|
| 🟢 automático | `inspect_hardware`, `list_models`, `read_metrics`, `run_status` |
| 🟡 confirmación | `prepare_training_run`, `build_dataset_from_files`, `merge_btm`, `export_and_quantize`, `open_colab_notebook` |
| 🔴 confirmación + tope | `launch_cloud_gpu_job`, `stop_cloud_gpu_job`, `publish_to_hf` (v2) |

Cada acción amarilla o roja devuelve `pending_confirmation` con un resumen legible; el
usuario aprueba o rechaza con un token de un solo uso que expira. Las rojas llevan tope
duro en dólares y registro de costo.

### 4.3 Backends de cómputo

**`ColabHandoffBackend` (v1, gratis, semi-automático):** el `.exe` prepara y valida el
notebook parametrizado y el manifiesto del run, abre la URL oficial de Colab en el
navegador del usuario y espera. El único clic manual es *Conectar GPU*: Google Colab no
tiene una API oficial que permita a una app de escritorio despertar una GPU gratuita sin
una sesión de navegador. El `.exe` monitorea checkpoints y métricas, y ofrece reanudar si
la sesión se corta.

**`CloudGpuBackend` (v2, pago, automático):** adaptador contra una API oficial con token
propio del usuario (a definir: Modal, RunPod, HF Jobs o Vertex AI) para lanzar, monitorear
y detener el entrenamiento con tope de gasto. El cómputo corre en la nube del proveedor,
nunca en la PC del usuario.

**Respaldo y reanudación del notebook (implementado en `notebooks/MiLLM_Studio_Colab.ipynb`):**
un hilo watchdog copia a Drive cada `BACKUP_EVERY_SECONDS` (120 s) `checkpoints/pretrain_resume.pt`,
`checkpoints/sft_resume.pt`, `checkpoints/reason_resume.pt`, `checkpoints/dpo_resume.pt`,
`checkpoints/grpo_resume.pt`, `out/metrics.jsonl`, `out/*_metrics.jsonl`, `out/*.pt`, `tokenizer.json`,
`data/val_meta.json`, los tokens de entrenamiento y los logs. Las copias son atómicas (`.tmp` +
`os.replace`), solo de archivos que cambiaron y, para pesos, solo si el archivo está estable (no se
está escribiendo). Cada etapa corre con `run_stage(...)`: escribe `logs/<etapa>.log`, respalda en
`finally` aunque falle y, al arrancar, restaura desde Drive lo que falte o haya quedado truncado
(por ejemplo, tras un reinicio de la VM de Colab). El entrenamiento quedó partido en celdas
idempotentes: 4 etapas para `53m` (`05` → `07` → `22` → `reason`), 5 para `150m`
(`23_pipeline... --stage data|pretrain|sft|reason|gguf`) y 5 para `250m` en A100
(`46_pipeline_250m_a100_es.py`, `246,982,016` params, vocab `32k`, `seq_len 2048`). Los
subcomandos `sft`, `reason`, `dpo` y `grpo` guardan su `*_resume.pt` (modelo, optimizador, scaler y
paso; DPO además cursor y época) con `--save_every` y al final; al arrancar retoman solos del
checkpoint y `--reset_resume` los reinicia. `sft`/`reason`/`dpo`/`grpo` escriben además
`out/*_metrics.jsonl` (`--metrics_out`). El OAuth de Drive con PKCE es solo para la etapa 3 del
copiloto (leer/escribir checkpoints desde el `.exe`); el notebook usa el montaje estándar de Drive
de Colab.

### 4.4 Reglas de seguridad

- Endpoints del copiloto solo en loopback y protegidos por la auth local existente.
- Archivos limitados a un `work_dir` permitido, con canonicalización anti-path traversal.
- Las salidas de herramientas se tratan como datos no confiables frente a prompt injection.
- Sin secretos en logs, errores, SSE ni en el contexto enviado al modelo.
- Tests con proveedor y backend falsos; cero llamadas reales a Colab o APIs externas en CI.

### 4.5 Dependencias nuevas a evaluar

`reqwest` con `rustls` y `semver` **ya están agregados** (se usan en el chequeo de
actualizaciones). Falta evaluar y agregar `keyring` (almacén del sistema) al arrancar la
etapa 1 del copiloto; verificar que compile en Windows/Linux y que los tests no requieran
una sesión gráfica.

### 4.6 Fuera de alcance v1

- `google-colab-cli` / `colab.exe`, cookies o sesiones existentes de Colab.
- OAuth para “controlar Colab” (no existe tal permiso oficial).
- Búsqueda web, MCP y tool calling nativo del modelo MiLLM.
- API keys de proveedores LLM en `MiLLM-Web`: el secreto vive en el `.exe`, nunca en el
  navegador.

### 4.7 Etapas de implementación

1. Núcleo: secretos (`secrets.rs`) + bucle (`copilot/mod.rs`) + proveedores OpenAI/Gemini (`copilot/providers.rs`) + herramientas 🟢 (`inspect_hardware` multi-PC, `list_models`, `read_metrics`, `run_status`) + pestaña Copiloto + tests offline (`tests/copilot_and_pairing.rs`) — **implementado en working tree (2026-12-22)**.
2. Acciones 🟡 (`prepare_training_run`, `build_dataset_from_files`, `merge_btm`, `export_and_quantize`, `open_colab_notebook`) + confirmaciones de un solo uso (`copilot/confirm.rs`) + Pairing 6 dígitos (`pairing.rs`) + `runs.rs` + `ColabHandoffBackend` (`compute/colab_handoff.rs`) + notebook endurecido (`300m` + Colab Live QR) — **implementado en working tree (2026-12-22)**.
3. OAuth Drive PKCE opcional + monitoreo automático de checkpoints en Drive — *pendiente*.
4. `CloudGpuBackend` + topes de gasto — *pendiente*.

Criterio de aceptación mínimo de la etapa 1: con una key OpenAI-compatible configurada,
el usuario pide “¿qué modelos tengo?” y el agente llama `list_models` y responde; ningún
secreto aparece en logs ni respuestas; todo corre sin red externa en los tests.

---

## 5. Brainstorm — selección del usuario y duelos aleatorios

Estado: **decisiones tomadas el 2026-12-20**. El chequeo de actualizaciones está
implementado en el working tree (ver 5.4), el spec del copiloto está escrito (ver §4) y el
notebook de Colab está endurecido (ver 4.3); el copiloto, los duelos y la app móvil
todavía no tienen código.

### 5.1 Qué eligió el usuario

| Tema del brainstorm | Decisión |
|---|---|
| **A. Identidad y seguridad** | **Pairing web ↔ exe** aprobado: la web pide un código de 6 dígitos y el `.exe` autoriza la sesión por loopback, sin copiar tokens ni claves al navegador. |
| **B. Copiloto BYOK** | El usuario deja la elección al asistente. |
| **C. Entrenamiento remoto** | El usuario deja la elección al asistente. |
| **D. Enseñarle a hablar al modelo** | Aprobados los tres: **dataset desde documentos**, **SFT liviano** (receta 44 + DPO) y **ciclo completo desde la web** (Arena/votos → export → 45 → 43 → 44). |

Criterios que aplican a D en todos los casos: vista previa y revisión antes de entrenar,
deduplicación de datos, y comparación **antes/después** con golden prompts + `val_bpb`.
El agente no puede afirmar “mejoró” sin números.

### 5.2 Favoritas del asistente (primer sprint sugerido)

1. **Sacar la API key de `MiLLM-Web`**: las claves de proveedores viven solo en el `.exe`
   (Credential Manager); la web muestra “configurado”, nunca el valor.
2. **Copiloto BYOK plan-first** con presupuesto de tokens/dólares, fallback entre
   proveedores, modo local con MiLLM 88M y auditoría “Explicame qué hiciste”.
3. **`ColabHandoff` + notebook endurecido**: respaldo incremental a Drive, reanudación
   automática, paquete portable de run y watchdog de cortes.
4. **“Corregir y enseñar”**: lápiz en cada respuesta, dataset de correcciones y ajuste
   con SFT/DPO cuando haya suficientes ejemplos.
5. **Run manifest con SHA-256 + certificado de run**: trazabilidad barata y vendible.

### 5.3 Idea nueva del usuario: **Duelos aleatorios entre usuarios**

Idea textual (sin corregir): *“en el .exe haya un botón para desafiar a otro usuario al
azar y el .exe elige al azar; vos podés elegir tu modelo que querés que participe y el
.exe elige qué prompt se usará para medir quién lo hizo mejor; y en otro botón la gente
pueda ver las peleas que hay y elijan quién ganó.”*

**Cómo funciona (decisiones del 2026-12-20):**

- **El duelo ocurre en el `.exe`**: el usuario elige cuál de sus modelos locales (`.gguf`)
  participa y el `.exe` carga el modelo, recibe el prompt y genera la respuesta en su PC;
  la Web UI embebida muestra el duelo (A/B). **La web pública es solo para votar y ver**:
  no ejecuta modelos, no empareja y no entrena nada.
- **Intermediario online mínimo**: el `.exe` no puede solo encontrar a un rival aleatorio
  ni recibir votos de otros, así que hay un servicio que hace de puente entre los `.exe`
  y la web (empareja, guarda las peleas y los votos). El sorteo de rival y prompt se
  resuelve ahí cuando el `.exe` pide “Desafiar”.
- **Botón “Desafiar”** (en el `.exe`): el usuario elige su modelo; el servicio sortea
  rival y prompt del pool curado. El rival genera su respuesta en su propio `.exe`; ambas
  se publican ciegas (A/B) sin mostrar modelo ni autor.
- **Web de votar y ver**: página pública con la lista de duelos abiertos y cerrados
  (respuestas A/B ciegas, prompt y estado) donde la gente vota cuál respuesta fue mejor.
  No tiene botón de desafiar ni corre modelos; solo muestra y recibe votos.
- **Votación solo popular**: decide la gente. **Sin juez LLM.**
- **Pool de prompts curado por el proyecto**: preguntas en español variadas, con respuesta
  verificable o criterio claro, sin temas sensibles. En modo offline el usuario puede
  usar prompts propios.
- **Resultado**: ganador, votos, prompt y parámetros iguales para ambos (temperatura,
  máximo de tokens, seed si aplica). Exportable como dataset de preferencias para DPO
  (conecta con el ciclo D: 45 → 43 → 44).
- **Privacidad**: no se sube el `.gguf`; se comparten las respuestas y un
  identificador/hash del modelo. Subir pesos es opt-in.
- **Anti-abuso**: límite de desafíos por usuario, detección de respuestas repetidas o
  plagiadas, reglas de contenido y moderación.
- **Cuándo (decisión del asistente)**: los duelos van como milestone propio **después**
  del núcleo del copiloto BYOK y de `ColabHandoff`; el modo duelo offline local puede
  adelantarse como demo si se quiere. No entran en el núcleo v1.

**Decisiones cerradas sobre los duelos:**

- **Identidad**: anónima por dispositivo para desafiar y votar; cuenta Google opcional
  más adelante.
- **Emparejamiento**: asíncrono (contra respuestas ya guardadas), para no hacer esperar a
  nadie. El modo en vivo puede sumarse después.
- **Dónde vive “votar y ver”**: página aparte que consulta al servicio; es detalle de
  implementación. `MiLLM-Web` solo enlaza.
- **Cuándo**: después del núcleo del copiloto BYOK y de `ColabHandoff`; el duelo offline
  local puede adelantarse como demo.

### 5.4 Actualizaciones del `.exe`: cómo se entera la gente

Pregunta del usuario: si el `.exe` pasa de 1.0 a 1.1, ¿cómo sabe la gente que se actualizó?

**Lo que existe hoy:**

- La versión está en `crates/millm-studio/Cargo.toml` (`version = "2.0.0-alpha.1"`) y
  `millm --version` ya la imprime (clap usa `#[command(version)]` en `main.rs`).
- El workflow `.github/workflows/rust-release.yml` compila y sube artefactos
  (`millm-windows-x64-portable.exe`, `millm-windows-x64-avx2.exe`, los tokenizadores y
  `millm` para Linux).

**Implementado en el working tree (2026-12-21):**

1. **Botón “Buscar actualización”** en la cabecera de la Web UI embebida, con estado
   visible: consultando, al día, versión nueva, sin releases o error de red.
2. **Endpoint `GET /api/update-check`** (`src/update_check.rs` + `server.rs`): consulta
   `https://api.github.com/repos/valentinoflores09ar-tech/MiLLM-Studio/releases/latest`
   con `User-Agent` propio, timeout de 8 s y comparación semver (`v` opcional,
   pre-releases). Devuelve `current_version`, `latest_version`, `latest_tag`,
   `update_available`, `status`, notas, URL del release y assets. Un 404 de GitHub se
   informa como `no_releases`. Sin telemetría: solo corre cuando el usuario aprieta el
   botón.
3. **Job de Release** en el workflow: al pushear un tag `v*`, descarga los artefactos de
   Windows y Linux, renombra los binarios Linux, genera `SHA256SUMS.txt` y crea el
   GitHub Release con los binarios y notas automáticas.
4. **Tests**: comparación de versiones (pre-releases incluidas), parseo de la respuesta de
   GitHub y endpoint con un servidor mock (release nueva y 404 sin releases).

**Pendiente (hoja de ruta):**

- Publicar el primer tag `v2.0.0-alpha.1` para que el botón tenga una release real.
- **Instalación asistida**: descargar el binario, verificar el hash contra
  `SHA256SUMS.txt` (reutilizando `verify-sha256`), pedir confirmación y reemplazar al
  reiniciar (en Windows no se puede sobrescribir el `.exe` en ejecución: se renombra/mueve
  y se relanza). Firma Authenticode para evitar el cartel de SmartScreen.
- **Duelos online**: el backend expone `min_client_version`; si un `.exe` viejo intenta
  jugar, recibe “actualizá a la última versión” con el link.
- **Sin actualización silenciosa**: nunca se reemplaza el binario sin que el usuario
  acepte.

### 5.5 Orden de trabajo acordado

1. **A.** Botón de actualización + job de Release (hecho en working tree).
2. **B.** Spec y núcleo del copiloto BYOK: spec **hecho**; implementación de la etapa 1 pendiente.
3. **C.** Notebook de Colab a prueba de cortes (hecho en working tree; falta probarlo en una corrida real con GPU).
4. **D.** Duelos aleatorios, al final.
5. **E.** App móvil propia tipo PocketPal (Fase 8, ver 5.6).

**Ronda modelo/datos/notebook (2026-12-21, working tree sin commit):** además de C, quedaron
hechos el checkpoint de reanudación de `reason`/`dpo`/`grpo`/`sft`, `--seed` y `--metrics_out`
en todos los entrenadores, deduplicación SHA-1 y topes ampliados en `data_pipeline`
(60 MB ES/código, 30k SFT por fuente, 60k SFT de código), `golden_prompts.json` ampliado de
20 a 30 prompts (rubric + código AST), el gate de calidad en la sección 6 del notebook y la
receta `46_pipeline_250m_a100_es.py` con modo `250m` en el notebook. Falta: corrida real en
Colab con GPU (T4/L4 para `53m`/`150m`, A100 para `250m`), commit/push y publicar la web.

### 5.6 Fase nueva (2026-12-21): app móvil tipo PocketPal

Pedido del usuario: crear una app propia tipo **PocketPal** que se conecte —además de
Hugging Face— al `.exe`.

Interpretación (corregir si no es exacta): una app móvil (Android/iOS) con dos modos:

1. **Modelo en el teléfono**: descarga GGUF desde Hugging Face (o importa un archivo
   local) y corre la inferencia en el dispositivo.
2. **Cliente del `.exe`**: se conecta por Wi-Fi/LAN al servidor OpenAI-compatible de
   `millm.exe` (`/v1/chat/completions` y SSE) usando una API key `millm_sk_...`.
   El `.exe` corre con `--allow-lan` y al menos una key; la app nunca recibe claves de
   proveedores LLM.

Alcance tentativo:

- Chat con historial, streaming y selección de modelo.
- Descubrimiento del `.exe` en la red local (mDNS o QR) y pairing con código.
- Gestión de modelos: descargar GGUF de Hugging Face o por URL, importar archivo local,
  borrar, ver tamaño/cuantización y si cabe en el teléfono.
- Ajustes: temperatura, top-p, máximo de tokens, system prompt y plantilla de chat MiLLM.
- Sin nube obligatoria ni telemetría por defecto.

Decisiones pendientes:

- Stack: Flutter, React Native o nativo (Kotlin/Swift).
- ¿La app corre modelos en el teléfono desde el día uno o la v1 es solo cliente del
  `.exe`?
- ¿Descarga de Hugging Face con token opcional del usuario?
- ¿Pairing por QR o por código de 6 dígitos?

No se implementa ahora: queda como **Fase 8**, después de los duelos. PocketPal es una app
existente: se toma como referencia de producto, sin copiar código ni diseño.

---

## 6. Decisiones cerradas y preguntas restantes

**Cerradas el 2026-12-20:**

- Alcance del copiloto: **Colab Handoff en v1** (gratis, un clic manual de “Conectar GPU”)
  y **Cloud GPU en v2** (pago, automático).
- Proveedores iniciales: **OpenAI-compatible + Gemini**.
- OAuth de Drive: **etapa 3, opcional**, con PKCE y alcance mínimo `drive.file`.
- Proveedor de Cloud GPU para v2: **RunPod** (elección provisional del asistente; se
  puede cambiar antes de implementar).
- Versión para el primer release: **`v2.0.0-alpha.1`** (semver, coherente con el crate).

**Preguntas que quedan:**

- Crear el proyecto de Google Cloud y el Client ID público para el OAuth de Drive.
- Confirmar RunPod (o cambiarlo por Modal / HF Jobs / Vertex) antes de la etapa 4.
- Dónde se hostea el servicio online de duelos (Cloudflare Worker + D1/KV, por ejemplo) y
  con qué límites de uso.

---

## 7. Referencias en el repo

- `crates/millm-studio/src/main.rs` — subcomandos.
- `crates/millm-studio/src/native_engine.rs` — motor y cadena de backends.
- `crates/millm-studio/src/server.rs` — rutas HTTP y guardas.
- `crates/millm-studio/src/auth.rs` — claves locales `millm_sk_*`.
- `crates/millm-studio/src/update_check.rs` — chequeo semver contra GitHub Releases.
- `crates/millm-studio/tests/native_engine.rs` — tests del motor.
- `crates/millm-studio/tests/security_and_api.rs` — tests de endpoints (incluye
  `/api/update-check` con servidor mock).
- `.github/workflows/rust-release.yml` — CI, builds y publicación de Releases por tag.
- `docs/superpowers/specs/2026-12-20-copiloto-byok-colab-design.md` — spec completo del copiloto
  BYOK, cómputo remoto y etapas 1–4.
- `notebooks/MiLLM_Studio_Colab.ipynb` — notebook endurecido (watchdog de respaldo, restauración
  y etapas idempotentes).
- `CAMBIOS_FASE_6A.md` — detalle de implementación de la Fase 6a.
- `README.md` — contexto general del proyecto y §4 (nota: puede estar desactualizado
  respecto de la Fase 6a).
