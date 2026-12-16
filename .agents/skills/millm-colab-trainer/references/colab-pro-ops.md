# Guía Operativa: Google Colab Pro y MiLLM-ES en Windows

Referencia práctica derivada de las corridas reales de `MiLLM-ES 53.5M` y pensada para escalar a `120M` / `250M`.

## 1. Reglas de PowerShell 5.1 y `google-colab-cli`

- En Windows PowerShell 5.1 **no existen `&&` ni `||`**: encadená con `;` y verificá `$LASTEXITCODE`.
- Mandá siempre código **ASCII puro por `stdin`** a `colab.exe exec -s <sesion> --timeout 0` para evitar errores de codificación o `-c` no soportado.
- Definí un `timeout=` explícito en `subprocess.run(...)` para comandos cortos (`files upload`, `files download`, `status`), ya que los WebSockets de Colab pueden colgarse ante caídas momentáneas de red.

## 2. Subida y bajada por fragmentos (conexiones residenciales lentas)

- **Subida (`files upload`):** dividí checkpoints grandes en bloques de **`2 MB`** (`chunk_mb=2`) con reintentos y `timeout=120`.
- **Bajada (`files download`):** dividí exports `.pt` en fragmentos de **`45 MB`** (`.part0`, `.part1`, ...), descargalos con `timeout=240` y reintentos, reensamblá y verificá:
  1. Cabecera ZIP de PyTorch (`open(path, "rb").read(2) == b"PK"`).
  2. Coincidencia exacta de `SHA-256` entre Colab y la PC local antes de apagar la VM.

## 3. Respaldo en nube para corridas de varias horas (`120M` / `250M`)

Al subir a `120M` (~245 MB export `fp16`, ~1.2+ GB checkpoint reanudable con optimizador) o `250M` (~500 MB `fp16`, ~2.5+ GB resume):
- **No dependas de subir/bajar gigabytes por internet residencial** si la VM se corta.
- Configurá `--save_every 500` y copiá `checkpoints/pretrain_resume.pt` hacia **Google Drive montado** (`/content/drive/MyDrive/millm_ckpts/`) o a un repositorio privado con `upload_chunked`.
- Si la sesión cae, reanudá en otra VM copiando el último `pretrain_resume.pt` (o usando `--init_from` con `LR` reducido si cambiás `seq_len` / `rope_theta`).

## 4. Checklist de datos para evitar regresiones en SFT multi-turno y BTM/TIES

1. **Pretrain base rico (`120M`):** apuntar a ≥1.5B–2.5B tokens (`FineWeb-2 spa_Latn` filtrado + Wikipedia ES + código Python limpio + diálogos limpios), en tramos reanudables de `5000` pasos con `21_pretrain_120m_es.py`.
2. **SFT multi-turno (`{"messages": [...]}`):** incluir al menos 40–60% de conversaciones reales de **2 a 6 turnos** para que `train_sft.py` enmascare (`-100`) turnos de usuario y `<|assistant|>\n` anteriores, evitando que el modelo copie su propio saludo.
3. **Separación por especialista antes de TIES:**
   - **Chat ES / Identidad:** única rama con saludos variados, tono natural y respuestas de identidad/creador + abstención honesta (*"No tengo esa información"*).
   - **Código ES + GRPO:** solo programación, depuración y tests AST (sin anclas de saludo).
   - **Razonamiento `<think>`:** mezcla equilibrada con `<think>` conciso multi-turno y respuestas cortas directas cuando no hace falta pensar largo.
   - **Conocimiento / Tutor:** resúmenes y explicaciones factuales verificables.
4. **Cierre obligatorio de sesión:** después de descargar y verificar el SHA-256, ejecutá `& $colab stop -s <sesion>` (o `& $colab stop --all` si no queda ningún subagente en otra GPU) y validá `Usage rate: 0.00/hr` y `Active assignments: 0`.
