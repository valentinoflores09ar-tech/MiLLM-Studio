# Guía de Entrenamiento con Google Colab en MiLLM-Studio

Esta guía explica paso a paso cómo entrenar tus propios modelos **MiLLM-ES** (100 % desde cero, sin Qwen ni pesos externos) usando la GPU de **Google Colab / Colab Pro** desde tu PC Windows de **4 GB de RAM**.

> **Idea clave:** Tu PC solo manda órdenes y baja el archivo `.pt` final en partes chicas (`<= 50 MB` por defecto, configurable con `--chunk_mb`; `--chunk_mb 0` guarda solo el `.pt`). Todo lo pesado (`PyTorch`, `datasets`, tokenización masiva y GPU) corre en Google Colab.

---

## 0. Antes de empezar (en tu PC con PowerShell)

Abrí PowerShell dentro de `C:\Users\valen\Desktop\MiLLM-Studio` y verificá que todo esté listo:

```powershell
cd C:\Users\valen\Desktop\MiLLM-Studio
python -m millm_studio check
```

Definí la variable `$colab` para usar la CLI de Google Colab más cómodo en esa ventana. El paquete busca `colab.exe` en `COLAB_EXE` y, si no está definido, en el `PATH`; acá usamos esa misma resolución (sin rutas de usuario hardcodeadas):

```powershell
# Si colab.exe está en el PATH alcanza con "$colab = 'colab'" o dejarlo vacío para que lo resuelva PATH;
# si no, definí $env:COLAB_EXE con la ruta completa a colab.exe.
$colab = if ($env:COLAB_EXE) { $env:COLAB_EXE } else { "colab" }
& $colab usage
```

- Si te pide iniciar sesión porque venció el token:
  ```powershell
  & $colab login
  ```
- Revisá que tengas saldo de unidades de cómputo (Colab Pro) y `Active assignments: 0` antes de arrancar.

---

## 1. Encender una GPU en Google Colab

En Colab Pro algunas GPUs (`G4`, `A100`, `L4`) a veces devuelven `HTTP 503` por falta de cupo temporal, mientras que `T4 --high-mem` suele estar disponible casi siempre.

Este bloque prueba GPUs en orden automático y falla rápido (en segundos en vez de esperar 3 minutos por cada intento):

```powershell
$env:COLAB_CLI_ASSIGN_RETRIES = "1"
$env:COLAB_CLI_RETRY_BACKOFF = "3"

$intentos = @(
    @("new", "-s", "millm-pro", "--gpu", "L4"),
    @("new", "-s", "millm-pro", "--gpu", "T4", "--high-mem"),
    @("new", "-s", "millm-pro", "--gpu", "T4")
)

foreach ($argsList in $intentos) {
    Write-Host ">>> Probando: colab $($argsList -join ' ')"
    & $colab @argsList
    if ($LASTEXITCODE -eq 0) { break }
}

& $colab status -s millm-pro
& $colab usage
```

Cuando veas `Session READY` y `Hardware: T4` (o `L4`/`A100`), tu GPU remota ya está encendida.

---

## 2. Subir MiLLM-Studio (o scripts propios / de Claude) a Colab

Tenés dos formas de entrenar: usando los módulos integrados de `MiLLM-Studio` o corriendo scripts independientes (por ejemplo las 20 recetas de `training_scripts/`, documentadas en `training_scripts/README.md`, o scripts propios).

### Forma A: Subir el paquete completo `MiLLM-Studio`

1. Empaquetá la carpeta `millm_studio` desde tu PC y subila:
   ```powershell
   Compress-Archive -Path .\millm_studio -DestinationPath .\millm_studio_pkg.zip -Force
   & $colab upload .\millm_studio_pkg.zip content/millm_studio_pkg.zip -s millm-pro
   Remove-Item .\millm_studio_pkg.zip
   ```

2. Descomprimí el paquete e instalá las librerías livianas necesarias en Colab:
   ```powershell
   "import zipfile, subprocess; zipfile.ZipFile('/content/millm_studio_pkg.zip').extractall('/content'); subprocess.check_call(['pip', 'install', '-q', 'tokenizers', 'datasets']); print('ENTORNO LISTO')" | & $colab exec -s millm-pro --timeout 0
   ```

### Forma B: Subir un script suelto (ej. una receta de `training_scripts/` o un script propio)

1. Subí los archivos base del modelo + tu script:
   ```powershell
   & $colab upload .\millm_studio\model.py content/model.py -s millm-pro
   & $colab upload .\millm_studio\muon.py content/muon.py -s millm-pro
   & $colab upload "$env:USERPROFILE\mi-llm-pro-53m\tokenizer.json" content/tokenizer.json -s millm-pro
   & $colab upload .\mi_script.py content/mi_script.py -s millm-pro
   ```

2. Si el script continúa desde un modelo previo (`.pt` de ~122 MB), **dividilo en partes de 50 MB** (valor por defecto de `--chunk_mb`) antes de subirlo para no saturar tu RAM local. Lo más legible es usar `millm_studio.merge_models.write_chunks`:
   ```powershell
   python -c "from pathlib import Path; from millm_studio.merge_models import write_chunks; print(write_chunks(str(Path.home() / 'mi-llm-pro-53m' / 'millm_pro_53m_base_fp16.pt'), chunk_mb=50))"
   ```
   Luego subí cada `*.part0`, `*.part1`, `*.part2` a `content/base_v1.pt.partN`.

3. **Cómo ejecutar scripts en Colab sin errores de codificación (muy importante en Windows):**
   - `colab exec` **no** tiene bandera `-c`.
   - Evitá pasar scripts con tildes o `ñ` usando `-f` en Windows (PowerShell/cp1252 puede romper UTF-8).
   - Subí siempre el archivo `.py` en UTF-8 con `colab upload` y lanzalo así por `stdin` en ASCII puro:
     ```powershell
     "import runpy; runpy.run_path('/content/mi_script.py', run_name='__main__'); None" | & $colab exec -s millm-pro --timeout 0
     ```
     *(El `; None` al final evita que IPython imprima todo el diccionario interno en pantalla.)*

---

## 3. Ejecutar las etapas de entrenamiento en Colab

### Opción 1: Pipeline completo integrado de `MiLLM-Studio`

Podés correr cada etapa llamando a `python -m millm_studio <comando>` dentro de Colab (`--timeout 0` evita cortes del cliente local en entrenamientos largos):

1. **Construir dataset + tokenizador BPE propio (16.384 tokens):**
   ```powershell
   "import subprocess; subprocess.check_call(['python3', '-m', 'millm_studio', 'data', '--work_dir', '/content/mi_llm', '--wiki_mb', '220', '--vocab_size', '16384'])" | & $colab exec -s millm-pro --timeout 0
   ```
   *(Podés sumar tus propios pares de preguntas/respuestas con `--custom_jsonl /content/mis_datos.jsonl`, donde cada línea es `{"user": "...", "assistant": "..."}`.)*
   *(El tokenizador muestrea como máximo **45 MB por fuente** —español y código—; las licencias de los datasets descargados están en [DATASETS_LICENSES.md](./DATASETS_LICENSES.md).)*

2. **Pre-entrenamiento desde cero (`Muon + AdamW`, `QK-Norm`, `z-Loss`):**
   ```powershell
   "import subprocess; subprocess.check_call(['python3', '-m', 'millm_studio', 'pretrain', '--work_dir', '/content/mi_llm', '--optimizer', 'muon', '--target_steps', '2500', '--total_steps', '7500', '--batch_size', '16', '--grad_accum', '4', '--seq_len', '512'])" | & $colab exec -s millm-pro --timeout 0
   ```
   - Guarda checkpoints de reanudación cada `500` pasos en `/content/mi_llm/checkpoints/pretrain_resume.pt`.
   - Al terminar exporta `/content/mi_llm/out/millm_pretrain_fp16.pt` y sus fragmentos `.part0`, `.part1`, ... (`<= 50 MB` por defecto con `--chunk_mb`; `--chunk_mb 0` guarda solo el `.pt`).

3. **Ajuste fino conversacional (SFT — pérdida solo en las respuestas del asistente):**
   ```powershell
   "import subprocess; subprocess.check_call(['python3', '-m', 'millm_studio', 'sft', '--work_dir', '/content/mi_llm', '--epochs', '2', '--batch_size', '8', '--grad_accum', '4', '--lr', '1e-4'])" | & $colab exec -s millm-pro --timeout 0
   ```
   - Reinicia la acumulación de gradientes al inicio de cada época y guarda checkpoint de reanudación cada `--save_every` pasos (default `200`).
   - Exporta `/content/mi_llm/out/millm_sft_fp16.pt` + fragmentos `.partN` (`--chunk_mb`, default `50 MB`; `0` = solo el `.pt`).

4. **Razonamiento visible estilo R1 (`<think>...</think>`) — opcional:**
   ```powershell
   "import subprocess; subprocess.check_call(['python3', '-m', 'millm_studio', 'reason', '--work_dir', '/content/mi_llm', '--base_ckpt', '/content/mi_llm/out/millm_sft_fp16.pt', '--out_name', 'millm_pro_53m_reason_fp16.pt', '--steps', '400', '--lr', '5e-5', '--think_weight', '2.0'])" | & $colab exec -s millm-pro --timeout 0
   ```

5. **Auto-práctica RL con verificador real de Python (GRPO — 40 tareas):**
   ```powershell
   "import subprocess; subprocess.check_call(['python3', '-m', 'millm_studio', 'grpo', '--work_dir', '/content/mi_llm', '--steps', '40', '--group_size', '4', '--lr', '1e-5', '--kl_beta', '0.04'])" | & $colab exec -s millm-pro --timeout 0
   ```
   - El verificador valida el código con AST (allowlist de imports, sin dunders ni atributos peligrosos), lo ejecuta con `builtins` restringidos y lee el resultado de un archivo temporal privado; `--verifier_timeout` (default `10.0` s) controla el timeout.
   - Exporta `/content/mi_llm/out/millm_grpo_fp16.pt` + fragmentos `.partN` (`--chunk_mb`, default `50 MB`).

---

### Opción 2: Entrenar varios especialistas en paralelo y fusionarlos (Branch-Train-Merge)

`google-colab-cli` maneja bloqueos seguros de sesiones, así que podés levantar varias sesiones con nombres distintos (por ejemplo `-s agent-chat`, `-s agent-code`, `-s agent-reason`) y entrenar cada especialista desde el mismo modelo base:

```powershell
& $colab new -s agent-chat --gpu T4 --high-mem
& $colab new -s agent-code --gpu T4 --high-mem
& $colab new -s agent-reason --gpu T4 --high-mem
```

> Si Colab Pro devuelve `HTTP 412` (límite de sesiones simultáneas), corré 2 en paralelo y el 3.º apenas termine uno.

Una vez que descargues los `.pt` de cada especialista a tu PC, **podés fusionarlos 100 % offline en tu PC de 4 GB sin PyTorch** (usa el motor NumPy integrado en `merge_models.py`):

- **Fusión Linear Soup (ideal para 2 o 3 especialistas):**
  ```powershell
  python -m millm_studio merge --method linear --ckpts spec_chat.pt spec_code.pt spec_reason.pt --weights 0.50 0.25 0.25 --out "$env:USERPROFILE\mi-llm-pro-53m\millm_pro_53m_v2_final_fp16.pt" --chunk_mb 50
  ```

- **Fusión SLERP (interpolación esférica entre 2 especialistas):**
  ```powershell
  python -m millm_studio merge --method slerp --ckpts spec_chat.pt spec_code.pt --t 0.45 --out "$env:USERPROFILE\mi-llm-pro-53m\millm_merged_slerp.pt" --chunk_mb 50
  ```

- **Fusión Task Arithmetic (suma deltas respecto al modelo base):**
  ```powershell
  python -m millm_studio merge --method task_arithmetic --base millm_pro_53m_base_fp16.pt --ckpts spec_chat.pt spec_code.pt --scales 0.7 0.5 --out "$env:USERPROFILE\mi-llm-pro-53m\millm_merged_ta.pt" --chunk_mb 50
  ```

*(`--chunk_mb` por defecto es `50`; con `--chunk_mb 0` se guarda solo el `.pt` sin partes `.partN`.)*

---

## 4. Cómo saber si el entrenamiento va bien

Mientras corre el script en Colab, mirá estas señales en pantalla:

- **Pre-entrenamiento:** `loss` arranca cerca de `9.5–10.0` (vocabulario de 16k) y debe bajar de forma sostenida hacia `3.5 -> 2.8 -> 2.3`. En una T4 con `53.5M` parámetros verás ~`14.000–17.000 tok/s`.
- **SFT (chat/código):** `loss` suele bajar hacia `1.0–2.0`. Si baja demasiado rápido a `< 0.3`, puede estar memorizando de más (bajá épocas o `--lr`).
- **GRPO:** `mean_reward` y `max_reward` deben subir gradualmente hacia `0.7–1.0`.
- **Señal de alerta:** si aparece `loss: nan` o `inf`, cortá el entrenamiento y bajá `--lr` a la mitad.
- Si guardaste la salida en un archivo `.log`, podés ver gráficos ASCII de progreso en tu terminal con:
  ```powershell
  python -m millm_studio watch --log "$env:USERPROFILE\mi-llm-pro-53m\pretrain_88m.log"
  ```

---

## 5. Descargar el modelo a tu PC de 4 GB (sin colgar la RAM)

Los checkpoints `fp16` de `53.5M` pesan ~`122 MB` (partes `<= 50 MB` con el `--chunk_mb` por defecto; `--chunk_mb 0` guarda solo el `.pt`). Bajalos por partes y reensamblalos en streaming (usa `< 2 MB` de RAM):

1. Verificá cuántas partes existen en Colab:
   ```powershell
   "import glob; print(sorted(glob.glob('/content/mi_llm/out/*.part*')))" | & $colab exec -s millm-pro
   ```

2. Descargá y reensamblá automáticamente con `download_chunked` (ajustá la ruta remota, la local y el número exacto de partes `num_parts`):
   ```powershell
   python -c "from pathlib import Path; from millm_studio.colab_runner import download_chunked; n = download_chunked('millm-pro', 'content/mi_llm/out/millm_sft_fp16.pt', str(Path.home() / 'mi-llm-pro-53m' / 'millm_pro_53m_v2_final_fp16.pt'), num_parts=3); print(f'OK: {n/(1024*1024):.2f} MB')"
   ```
   `download_chunked` acepta además `expected_sha256` (opcional) para verificar la integridad: si el hash no coincide, borra el archivo descargado y falla.

3. Verificá que el `.pt` descargado sea un archivo ZIP válido de PyTorch (debe imprimir `b'PK'`):
   ```powershell
   python -c "from pathlib import Path; print((Path.home() / 'mi-llm-pro-53m' / 'millm_pro_53m_v2_final_fp16.pt').open('rb').read(2))"
   ```

> **Dónde guardar el modelo:** `MiLLM-Studio` resuelve las rutas con `Path.home()` (sin usuario hardcodeado). El directorio por defecto se puede fijar con `$env:MILLM_MODEL_DIR` (por ejemplo `"$env:USERPROFILE\mi-llm-pro-53m"`), y se pueden sumar directorios extra en `$env:MILLM_MODEL_DIRS` (lista separada por `;` en Windows o `os.pathsep`); un `--model_dir` / `--work_dir` explícito siempre manda. Dentro del directorio, busca checkpoints automáticamente siguiendo este orden de prioridad:
> 1. `millm_pro_53m_v2_final_fp16.pt`
> 2. `millm_pro_53m_reason_fp16.pt`
> 3. `millm_pro_53m_final_fp16.pt`
> 4. `millm_pro_53m_merged_fp16.pt`
> 5. `millm_pro_53m_base_fp16.pt`

---

## 6. Probar el modelo offline en tu PC y APAGAR Colab

### Paso A — Apagar Colab PRIMERO (para no gastar unidades)

**Hacelo siempre apenas termines de bajar tu modelo:**

```powershell
& $colab stop --all
& $colab sessions
& $colab usage
```

Confirmá que aparezca:
- `No active sessions found on server.`
- `Usage rate: 0.00/hr`
- `Active assignments: 0`

### Paso B — Chatear offline en tu PC (sin internet ni PyTorch)

- **Interfaz Web (recomendado):** hacé doble clic en `start_web_ui.bat` o corré:
  ```powershell
  python -m millm_studio ui
  ```
  Se abre en `http://127.0.0.1:7860` con selector de modelo, panel de razonamiento `<think>` y barras de probabilidad Top-3 por token.

- **Chat por terminal:** hacé doble clic en `start_chat.bat` o corré:
  ```powershell
  python -m millm_studio chat --debug
  ```
  - Si querés gastar menos RAM (~90 MB en lugar de ~240 MB), agregá `--int8`.
  - Dentro del chat podés usar `/pensar` (forzar razonamiento `<think>`), `/debug` (ver probabilidades), `/temp 0.45`, `/limpiar` y `/salir`.

---

## 7. Solución rápida de problemas frecuentes

| Problema | Causa probable | Cómo solucionarlo |
| :--- | :--- | :--- |
| `Backend returned HTTP 503` al crear sesión | No hay cupo en ese momento para `A100`/`L4`/`G4` | Probá con `--gpu T4 --high-mem` o `--gpu T4`, con `COLAB_CLI_ASSIGN_RETRIES=1`. |
| `HTTP 412` al abrir varias GPUs | Límite de sesiones simultáneas de Colab Pro | Entrená en tandas de 2 sesiones paralelas y apagá las que terminen. |
| Se cortó Colab a mitad de camino | Límite de duración o inactividad | Volvé a prender la sesión y corré el mismo comando; `pretrain` y `sft` retoman desde `checkpoints/*_resume.pt` (si el disco `/content` se borró, subí tu último `.pt` y continuá desde ahí). |
| `CUDA out of memory` (OOM) en T4 | Batch demasiado grande para 15 GB VRAM | Bajá `--batch_size` a la mitad y duplicá `--grad_accum` (mantiene el mismo batch efectivo). |
| `Clase no permitida en checkpoint .pt` al abrir en NumPy | Un script externo (ej. de Claude) guardó objetos/dataclasses dentro del `.pt` | Guardá siempre con `torch.save({"config": dict_plano, "model": state_dict_fp16_cpu, "step": int}, path, _use_new_zipfile_serialization=True)` usando solo tipos básicos de Python y tensores PyTorch. |
| Un archivo `.md` bajado de Colab aparece como JSON raro | La API de Jupyter de Colab convierte `.md` a formato notebook (jupytext) | Guardá reportes como `.txt` en Colab antes de descargarlos. |
| `No such option: -c` en `colab exec` | `google-colab-cli` no soporta `-c` | Enviá el comando por pipe a `stdin` (`"..." \| & $colab exec -s <sesion> --timeout 0`). |
