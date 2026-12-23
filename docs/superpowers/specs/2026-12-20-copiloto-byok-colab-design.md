# Spec — Copiloto BYOK + entrenamiento remoto (Colab / Cloud GPU)

- **Estado:** aprobado para implementar por etapas (2026-12-20/21). Nada de este spec
  está implementado todavía, salvo `reqwest` que ya se sumó para el chequeo de
  actualizaciones.
- **Repo:** `MiLLM-Studio` · **Crate:** `crates/millm-studio` · **Binario:** `millm.exe`
- **Documento hermano:** [`MILLM_EXE.md`](../../../MILLM_EXE.md) (estado del ejecutable).

---

## 1. Objetivo

Que el usuario pueda, desde `millm.exe`:

1. Configurar su propia API key de un proveedor LLM (BYOK) y conversar con un copiloto
   que ejecuta herramientas seguras sobre MiLLM-Studio.
2. Pedirle “entrená mi modelo en Colab” y recibir un handoff validado (notebook +
   manifiesto + datos), con monitoreo y reanudación tras cortes.
3. Más adelante (v2), lanzar el entrenamiento en una GPU cloud paga con tope de gasto.

El copiloto **no reemplaza** al modelo MiLLM: es una capa de orquestación que usa un LLM
externo (o local compatible) como cerebro y herramientas Rust como manos.

## 2. Decisiones cerradas

| Tema | Decisión |
|---|---|
| Alcance v1 | **Colab Handoff** (gratis, un clic manual de “Conectar GPU”). |
| Alcance v2 | **Cloud GPU** automático y pago, con tope de gasto. |
| Proveedores iniciales | **OpenAI-compatible** (OpenAI, DeepSeek, OpenRouter, Ollama/vLLM) y **Gemini**. |
| Secretos | Guardados en el almacén del sistema (Windows Credential Manager / Secret Service) con el crate `keyring`. Nunca en archivos, logs, SSE ni en la UI. |
| Claves en la web | Ninguna. `MiLLM-Web` no pide API keys de proveedores; el secreto vive solo en el `.exe`. |
| Pairing web ↔ exe | Código de 6 dígitos que muestra el `.exe`, se ingresa en la web local y expira a los 5 minutos. Solo loopback. |
| Drive | OAuth 2.0 PKCE propio del usuario, alcance mínimo `drive.file`, en la etapa 3 (opcional). |
| Cloud GPU v2 | **RunPod** como primera opción (provisional; se puede cambiar a Modal, HF Jobs o Vertex antes de implementar). |
| Sesión de Colab ajena | **Prohibido** usar `colab.exe`, `google-colab-cli`, cookies o la sesión del usuario/desarrollador. |
| Duelos aleatorios | Fuera de este spec; se implementan después (ver `MILLM_EXE.md` §5.3). |

## 3. Alcance

### v1 (etapas 1–3)

- Bucle de agente con máximo de pasos, cancelación y presupuesto.
- Proveedores OpenAI-compatible y Gemini.
- Almacén de secretos del sistema y UI para configurar/borrar claves (sin mostrarlas).
- Herramientas verdes automáticas y amarillas con confirmación.
- Pestaña “Copiloto” mínima en la Web UI embebida + endpoints `/api/copilot/*`.
- `ColabHandoffBackend`: prepara el run, abre el notebook oficial y monitorea.
- Notebook de Colab endurecido (respaldo incremental + reanudación).
- Pairing web ↔ exe.

### v2 (etapa 4)

- `CloudGpuBackend` con RunPod (token propio), tope duro de gasto, kill switch y registro
  de costo.
- `publish_to_hf` (si se aprueba).

### Fuera de alcance

- Control de Google Colab por API no oficial, cookies o sesión existente.
- Búsqueda web, MCP y tool calling nativo del modelo MiLLM.
- Entrenamiento en la PC local.
- Duelos online.
- Auto-actualización silenciosa del `.exe`.

## 4. Arquitectura

### 4.1 Módulos nuevos

```text
crates/millm-studio/src/
├── copilot/
│   ├── mod.rs          # bucle del agente, límites, cancelación
│   ├── providers.rs    # trait Provider + OpenAI-compatible + Gemini
│   ├── tools.rs        # registro, JSON Schema, ejecución, permisos
│   ├── confirm.rs      # tokens de confirmación de un solo uso con TTL
│   └── budget.rs       # tokens/dólares por sesión, corte automático
├── secrets.rs          # keyring: guardar/leer/borrar; nunca serializa valores
├── compute/
│   ├── mod.rs          # trait ComputeBackend + tipos de run
│   ├── colab_handoff.rs
│   └── cloud_gpu.rs    # v2 (RunPod)
├── runs.rs             # run.json + events.jsonl, sin secretos
└── pairing.rs          # código de 6 dígitos, TTL, loopback
```

### 4.2 Estado y endpoints

`AppState` suma:

- `copilot: Arc<CopilotState>` (proveedor activo, sesión, presupuesto, cancelación).
- `secrets: Arc<dyn SecretStore>` (implementación real y fake para tests).
- `runs_dir: PathBuf` (por defecto `./runs`).

Endpoints (todos solo loopback y detrás de las guardas de `Host`/`Origin` existentes):

| Método | Ruta | Función |
|---|---|---|
| `GET` | `/api/copilot/status` | Proveedor configurado (sin clave), presupuesto, tools disponibles. |
| `POST` | `/api/copilot/chat` | Un turno del agente; devuelve mensaje, tool calls y `pending_confirmation`. |
| `POST` | `/api/copilot/confirm` | Aprueba/rechaza una acción amarilla o roja con token de un solo uso. |
| `POST` | `/api/copilot/cancel` | Cancela el turno en curso. |
| `POST` | `/api/copilot/secrets` | Guarda una API key (body nunca se loguea ni se devuelve). |
| `DELETE` | `/api/copilot/secrets/{provider}` | Borra la key del almacén. |
| `POST` | `/api/pairing/start` | Genera el código de 6 dígitos (TTL 5 min). |
| `POST` | `/api/pairing/claim` | La web canjea el código por una sesión local. |

La UI embebida suma una pestaña **Copiloto** con: selector de proveedor, campo para la key
(solo escritura), chat, plan del agente, confirmaciones y presupuesto visible.

### 4.3 Pairing web ↔ exe

1. La web local (servida por el propio `.exe`) muestra “Vincular dispositivo”.
2. El `.exe` genera un código de 6 dígitos, lo muestra en su UI y lo guarda con TTL 5 min.
3. La web lo ingresa y recibe una sesión de solo lectura/control limitada por loopback.
4. No se copian API keys al navegador: el navegador nunca ve el secreto.

## 5. Proveedores y secretos

### 5.1 Contrato interno

Mensajes normalizados:

```rust
enum Role { System, User, Assistant, Tool }
struct Message { role: Role, content: String, tool_call_id: Option<String> }
struct ToolCall { id: String, name: String, arguments: serde_json::Value }
struct ProviderReply { content: Option<String>, tool_calls: Vec<ToolCall>, usage: Usage }
```

- **OpenAI-compatible:** `POST /v1/chat/completions` con `tools` y `tool_choice: auto`.
- **Gemini:** `generateContent` con `functionDeclarations`; se traduce a/desde el formato
  interno.
- **Límites:** máximo 8 pasos por turno, timeout de 60 s por llamada, cancelación
  cooperativa y presupuesto de tokens/dólares por sesión.

### 5.2 Secretos

- `secrets.rs` usa `keyring` con servicio `millm-studio` y usuario `provider:<nombre>`.
- La UI solo recibe `{ "configured": true, "provider": "gemini" }`; jamás el valor.
- El valor se lee justo antes de la llamada al proveedor y se descarta.
- Tests con `SecretStore` en memoria; el CI no toca el almacén real.

## 6. Herramientas y permisos

Lista cerrada con JSON Schema; sin shell libre.

| Nivel | Herramientas | Comportamiento |
|---|---|---|
| 🟢 automático | `inspect_hardware`, `list_models`, `read_metrics`, `run_status` | Solo lectura; se ejecutan sin preguntar. |
| 🟡 confirmación | `prepare_training_run`, `build_dataset_from_files`, `merge_btm`, `export_and_quantize`, `open_colab_notebook` | Devuelven `pending_confirmation` con resumen; el usuario aprueba con token de un solo uso (TTL 5 min). |
| 🔴 confirmación + tope | `launch_cloud_gpu_job`, `stop_cloud_gpu_job`, `publish_to_hf` (v2) | Igual que 🟡, más tope duro de gasto y registro de costo. |

Reglas:

- Rutas de archivo limitadas a un `work_dir` permitido, canonicalizado contra path
  traversal.
- Las salidas de herramientas son **datos no confiables**: se muestran al usuario y se
  pasan al LLM marcadas como tales (defensa contra prompt injection).
- Cada ejecución deja un evento en `runs/<run_id>/events.jsonl` sin secretos.

## 7. Cómputo remoto

### 7.1 `ColabHandoffBackend` (v1)

1. Valida hardware local, modelo, datos y presupuesto.
2. Genera el manifiesto del run (`run.json`) con versión del repo, hashes de datos, seed y
   configuración.
3. Prepara el notebook parametrizado y, si corresponde, un `.zip` portable del run.
4. Abre la URL oficial de Colab en el navegador del usuario.
5. Le pide el único clic manual: **Conectar GPU**.
6. Monitorea checkpoints y `metrics.jsonl` (local o Drive) y ofrece reanudar si se corta.

El `.exe` **no** controla la sesión de Colab ni usa el CLI no oficial.

### 7.2 Notebook endurecido

Requisitos (se implementan en `notebooks/MiLLM_Studio_Colab.ipynb`):

- Respaldo atómico a Drive de `pretrain_resume.pt` / `sft_resume.pt` y `metrics.jsonl`
  cada 120 s mientras entrena, más al final y en `finally` aunque falle.
- Restauración automática desde Drive si `/content` se vació.
- Una celda por etapa, idempotente y reanudable.
- Logs por etapa en `/content/logs` y copia a Drive.
- Sin tocar los scripts de `training_scripts/`.

### 7.3 Drive OAuth (etapa 3)

- OAuth 2.0 PKCE con Client ID público (sin secreto embebido).
- Alcance `drive.file` (solo archivos creados por la app).
- Tokens en el almacén del sistema, nunca en la UI.

### 7.4 `CloudGpuBackend` (v2)

- Proveedor inicial: **RunPod** (provisional).
- Token propio del usuario en el almacén del sistema.
- Lanzar, monitorear, descargar artefactos y **detener** con tope de gasto.
- Kill switch visible y registro de costo por run.

## 8. Seguridad y privacidad

- Endpoints del copiloto solo en loopback; pairing con TTL.
- Sin telemetría: las únicas salidas son las que el usuario pide (proveedor LLM, GitHub
  Releases al buscar actualización, Colab/Drive/Cloud cuando corresponda).
- Sin secretos en logs, errores, SSE, `events.jsonl` ni en el contexto enviado al modelo.
- El contenido de herramientas y páginas se trata como no confiable.
- Tests con proveedor, almacén y backend falsos; cero llamadas reales en CI.

## 9. Dependencias

| Crate | Uso | Estado |
|---|---|---|
| `reqwest` + `rustls` | HTTP a proveedores y APIs | **Ya agregado** para el chequeo de actualizaciones. |
| `semver` | Comparación de versiones | **Ya agregado**. |
| `keyring` | Almacén de secretos del sistema | A agregar en la etapa 1. |
| `serde`/`serde_json` | Contratos | Ya presentes. |

Antes de agregar `keyring`, verificar que compile en Windows/Linux y que los tests no
requieran una sesión gráfica.

## 10. Etapas y criterios de aceptación

### Etapa 1 — Núcleo

- Secretos + bucle + OpenAI-compatible/Gemini + herramientas 🟢 + pestaña mínima + tests.
- **Aceptación:** con una key configurada, el usuario pide “¿qué modelos tengo?” y el
  agente llama `list_models` y responde; ningún secreto aparece en logs ni respuestas; los
  tests corren sin red externa.

### Etapa 2 — Acciones

- Herramientas 🟡 + confirmaciones con token + notebook endurecido.
- **Aceptación:** una acción amarilla no se ejecuta sin aprobación; el token expira y no
  se reutiliza; el notebook respalda y reanuda en una prueba simulada.

### Etapa 3 — Colab Handoff + Drive

- Handoff completo y OAuth PKCE opcional.
- **Aceptación:** el `.exe` prepara el run, abre el notebook y detecta checkpoints; no usa
  sesión de Colab ni `colab.exe`.

### Etapa 4 — Cloud GPU

- RunPod con tope de gasto y kill switch.
- **Aceptación:** un run de prueba se lanza y se detiene sin superar el tope; el costo
  queda registrado.

## 11. Testing

- Unitarios: parseo de respuestas de proveedores, normalización de tool calls, comparación
  de presupuesto, tokens de confirmación, canonicalización de rutas.
- Integración: endpoints con proveedor fake y almacén en memoria.
- Notebook: `json.loads`, `ast.parse` de cada celda y prueba de respaldo/restauración con
  directorios temporales.
- Nada de llamadas reales a proveedores, Colab, Drive o RunPod en CI.

## 12. Riesgos

| Riesgo | Mitigación |
|---|---|
| Prompt injection desde archivos o tool outputs | Tratar como datos, mostrar al usuario, lista cerrada de tools, confirmaciones. |
| Fuga de API keys | `keyring`, sin logs, UI solo `configured`, tests con fake. |
| Cortes de Colab | Notebook con respaldo incremental, `finally` y reanudación. |
| Costo descontrolado en Cloud GPU | Tope duro, kill switch, presupuesto por sesión. |
| Dependencias pesadas en PC de 4 GB | Compilar en CI; el usuario descarga el binario. |
| Cambios de API de proveedores | Adaptadores aislados y tests con fixtures. |

## 13. Preguntas restantes

- Crear el proyecto de Google Cloud y el Client ID público para Drive.
- Confirmar RunPod (o cambiarlo) antes de la etapa 4.
- Definir el host del servicio online de duelos (fuera de este spec).

## 14. Referencias

- `MILLM_EXE.md` — estado actual del `.exe` y decisiones.
- `crates/millm-studio/src/server.rs` — rutas y guardas existentes.
- `crates/millm-studio/src/auth.rs` — claves locales `millm_sk_*`.
- `notebooks/MiLLM_Studio_Colab.ipynb` — notebook a endurecer.
- `training_scripts/` — scripts de entrenamiento (no se modifican).
