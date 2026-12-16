# Prompt para Antigravity — entrenar, evaluar y fusionar MiLLM-ES 53M

> **Cómo usarlo:** pegá este archivo completo como instrucción en Antigravity con el
> workspace en `C:\Users\valen\Desktop\MiLLM-Studio` (Windows, PowerShell 5.1).
> Es autocontenido: incluye reconocimiento, subida a Colab, las 20 recetas en orden real,
> descarga por partes, fusión offline con `millm_studio merge`, evaluación y apagado de Colab.

---

## 1. Tu rol y objetivo

Sos el operador de entrenamiento de **MiLLM-Studio** (modelo MiLLM-ES de 53M parámetros,
`vocab_size=16384`, `hidden_size=640`, 10 capas, `max_pos=512`, entrenado 100 % desde cero).
Tu objetivo es, en este orden:

1. Verificar el entorno local y la sesión de Colab.
2. Subir `millm_studio/` y `training_scripts/` a Colab y ejecutar las recetas.
3. Entrenar las ramas: **base** (pretrain 05/06), **chat** (07), **code1** (08),
   **code2** (09 SFT + 10 GRPO con verificador), **reason_corto** (11) y **reason_largo** (12),
   más las ablaciones 13, 14 y 15.
4. Evaluar con la receta `16_eval_comparativo.py` (perfiles `general`, `codigo`, `razonamiento`).
5. Descargar los checkpoints `*.pt` por partes a la PC, verificando SHA-256.
6. Fusionarlos **offline en la PC** con `python -m millm_studio merge` en sus tres métodos:
   `linear`, `slerp` y `task_arithmetic` (recetas 18, 19 y 20).
7. Apagar Colab y confirmar que no queda ninguna sesión activa.

No te saltees compuertas: cada fase tiene una salida esperada. Si falla, detenete,
mostrá el error real y corregí antes de seguir. No inventes comandos ni resultados.

---

## 2. Reglas duras (guardrails)

- **Flags reales solamente.** Antes de usar un subcomando o flag, verificá con
  `python -B -m millm_studio <subcomando> --help`. Subcomandos válidos:
  `info`, `check`, `colab-status`, `colab-stop`, `data`, `tokenizer`, `pretrain`, `sft`,
  `grpo`, `reason`, `merge`, `eval`, `watch`, `chat`, `ui`.
- **`--perfil` NO es un flag de `millm_studio eval`.** Es un flag de la receta
  `16_eval_comparativo.py` (`choices: general, codigo, razonamiento`), que lo traduce a
  prompts o deja los de la CLI. Para personalizar prompts en `eval` se usa `--prompts`.
- **`colab exec` no tiene `-c`.** Se le pasa Python por `stdin` (pipe desde PowerShell) o
  con `-f archivo.py` UTF-8/ASCII. En PowerShell, terminá el código con `; None` o una
  línea `None` para que IPython no escupa el último valor.
- **`millm_studio.colab_runner` es un módulo de funciones, no un subcomando ni un CLI con
  parser.** Funciones reales: `find_colab_exe()`, `exec_streaming(session, script_path, timeout=0)`,
  `exec_code(session, python_code, timeout=120)`, `download_chunked(session, remote_base_path,
  local_out_path, num_parts, expected_sha256=None)`, `reassemble_chunks(part_paths, out_path)`,
  `sha256_file(path)`, `status(session)`, `stop_session(session)`.
- **No aflojes el verificador de GRPO** (`grpo_tasks.py` / allowlist AST / subproceso aislado):
  es un requisito de seguridad, no un obstáculo. Dejá `--verifier_timeout 10.0` (default).
- **No cambies hiperparámetros ni defaults** de las recetas sin avisar y esperar confirmación.
- **Datos nuevos**: solo con licencia verificada y registrada en `DATASETS_LICENSES.md`.
  No inventes URLs, datasets, papers ni resultados.
- **No commitees, pushees ni abras PRs** salvo pedido explícito (este repo no es git).
- **PowerShell 5.1**: no uses `&&`. Usá `;`, líneas separadas o `if ($?) { ... }`.
- **Dry-run no es evidencia de ejecución real**: `--dry_run` simula; para decir "listo"
  mostrá la salida real y el código de salida 0 de cada compuerta.
- **No imprimas tokens, contraseñas ni credenciales.** Si `colab` pide login, avisá al
  usuario para que complete `colab login` en su terminal.
- **Rutas sin usuario hardcodeado**: usá `$env:USERPROFILE`, `Path.home()`, y las variables
  `COLAB_EXE`, `MILLM_MODEL_DIR`, `MILLM_MODEL_DIRS`, `MILLM_REPO`.

---

## 3. Entorno, variables y convenciones

Ejecutá **todo** desde la raíz del repo (`C:\Users\valen\Desktop\MiLLM-Studio`) con
PowerShell 5.1. Al inicio de cada comando nuevo, refrescá el `PATH`:

```powershell
$env:Path = [Environment]::GetEnvironmentVariable("Path","User") + ";" + [Environment]::GetEnvironmentVariable("Path","Machine")

# CLI externo de Colab (google-colab-cli). Prioridad: COLAB_EXE > PATH > ruta conocida.
$colab = if ($env:COLAB_EXE) {
    $env:COLAB_EXE
} elseif (Get-Command colab -ErrorAction SilentlyContinue) {
    "colab"
} elseif (Test-Path "$env:USERPROFILE\.gemini\antigravity\scratch\minimind-colab\.venv\Scripts\colab.exe") {
    "$env:USERPROFILE\.gemini\antigravity\scratch\minimind-colab\.venv\Scripts\colab.exe"
} else {
    throw "No se encontro colab.exe. Defini `$env:COLAB_EXE con la ruta completa."
}
# Si el exe no esta en el PATH, exportalo para que los helpers Python usen el mismo:
if ($colab -ne "colab") { $env:COLAB_EXE = $colab }

$session = "millm-pro"   # sesion de Colab de este plan
```

### Variables de entorno que entiende el repo

| Variable | Para qué | Ejemplo |
|---|---|---|
| `COLAB_EXE` | Ruta a `colab.exe` (la usan `colab_runner` y los helpers) | `$env:COLAB_EXE = $colab` |
| `MILLM_MODEL_DIR` | Carpeta local de checkpoints/modelos por defecto para `chat`/`ui`/`eval` | `"$env:USERPROFILE\mi-llm-pro-53m"` |
| `MILLM_MODEL_DIRS` | Carpetas extra de modelos, separadas por `;` en Windows | `"$env:USERPROFILE\mi-llm-pro-53m;$env:USERPROFILE\modelos"` |
| `MILLM_REPO` | Raíz del repo si `training_scripts/` no está dentro de él | solo si hace falta |
| `COLAB_CLI_ASSIGN_RETRIES` | Intentos al pedir GPU (`1` = falla rápido) | `"1"` |
| `COLAB_CLI_RETRY_BACKOFF` | Segundos entre reintentos | `"3"` |

### Arbol de work_dirs (todo lo pesado vive en Colab, bajo `/content`)

```
/content/millm_studio/          paquete Python (se sube y descomprime)
/content/training_scripts/      las 20 recetas + _common.py (se suben y descomprimen)
/content/mi_llm/                work_dir base: datos, tokenizer.json, pretrain y SFT chat
/content/millm_code/            work_dir code1 (staging de 04 + SFT de 08)
/content/millm_code_grpo/       work_dir code2 (SFT de 09 + GRPO de 10)
/content/millm_reason/          work_dir razonamiento (11 y 12)
/content/millm_abl_muon/        ablacion control Muon+AdamW (13)
/content/millm_abl_adamw/       ablacion AdamW puro (13)
/content/millm_abl_sin_qknorm/  ablacion sin QK-Norm/z-Loss (14)
/content/millm_abl_lr/          barrido de learning rate (15)
/content/millm_smoke/           smoke test del pipeline (17)
/content/millm_eval/            staging de 16 para eval local
/content/reportes/              informes Markdown de evaluacion
```

### Mapa de ramas y nombres planos al descargar

| Token | Checkpoint remoto | Receta | Nombre plano local (`LOCAL_NAMES`) |
|---|---|---|---|
| `base` | `/content/mi_llm/out/millm_pretrain_fp16.pt` | 05/06 | `millm_pretrain_fp16.pt` |
| `chat` | `/content/mi_llm/out/millm_sft_fp16.pt` | 07 | `millm_sft_fp16.pt` |
| `code1` | `/content/millm_code/out/millm_sft_fp16.pt` | 08 | `millm_code_sft_fp16.pt` |
| `code2` | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 09 + 10 | `millm_code_grpo_fp16.pt` |
| `reason_corto` | `/content/millm_reason/out/millm_reason_corto_fp16.pt` | 11 | `millm_reason_corto_fp16.pt` |
| `reason_largo` | `/content/millm_reason/out/millm_reason_largo_fp16.pt` | 12 | `millm_reason_largo_fp16.pt` |

`reason` (alias en 18/19/20) apunta a `reason_largo` → `millm_reason_largo_fp16.pt`.
Cada `.pt` de 53M en `fp16` pesa ~122 MB. Los `.partN` son fragmentos de `<= 45 MB`
(recetas de entrenamiento/merge) o `<= 50 MB` (default de la CLI); con `--chunk_mb 0`
se guarda solo el `.pt` (ablaciones y smoke usan `0`).

---

## 4. Fase 0 — Reconocimiento (sin gastar GPU)

```powershell
python -B -m millm_studio info
python -B -m millm_studio check
python -B -m millm_studio pretrain --help
python -B -m millm_studio sft --help
python -B -m millm_studio grpo --help
python -B -m millm_studio reason --help
python -B -m millm_studio merge --help
python -B -m millm_studio eval --help
python -B -m millm_studio colab-status --help
python -B -m millm_studio colab-stop --help
```

Colab (esto puede pedir `colab login`; si falla por sesión vencida, pedile al usuario que
corra `& $colab login` y reintentá):

```powershell
& $colab usage        # saldo de unidades de computo; anotar Usage rate y Active assignments
& $colab sessions     # sesiones activas; confirmar que no hay basura de corridas viejas
& $colab status -s $session
```

Si `$session` no existe, creala probando GPUs en orden (falla rápido con los reintentos):

```powershell
$env:COLAB_CLI_ASSIGN_RETRIES = "1"
$env:COLAB_CLI_RETRY_BACKOFF = "3"
$intentos = @(
    @("new", "-s", $session, "--gpu", "L4"),
    @("new", "-s", $session, "--gpu", "T4", "--high-mem"),
    @("new", "-s", $session, "--gpu", "T4")
)
foreach ($a in $intentos) {
    & $colab @a
    if ($LASTEXITCODE -eq 0) { break }
}
& $colab status -s $session
```

Compuerta: `Session READY` y hardware `T4`/`L4` visible en `colab status`. Si Colab Pro
devuelve `HTTP 503`, es falta de cupo momentáneo de esa GPU: probá la siguiente del orden.
Si devuelve `HTTP 412`, hay demasiadas sesiones simultáneas: `colab stop` las que no uses.

---

## 5. Fase 1 — Subir MiLLM-Studio y training_scripts a Colab

Empaquetá ambas carpetas en la PC (en `%TEMP%`), subí el ZIP y descomprimilo en `/content`
instalando antes `tokenizers` y `datasets` (PyTorch ya viene en Colab):

```powershell
$pkg = Join-Path $env:TEMP "millm_pkg.zip"
if (Test-Path $pkg) { Remove-Item $pkg -Force }
Compress-Archive -Path .\millm_studio, .\training_scripts -DestinationPath $pkg -Force
& $colab upload $pkg content/millm_pkg.zip -s $session

@'
import os, subprocess, zipfile
zipfile.ZipFile('/content/millm_pkg.zip').extractall('/content')
subprocess.check_call(['pip', 'install', '-q', 'tokenizers', 'datasets'])
ok = os.path.isfile('/content/millm_studio/cli.py') and os.path.isfile('/content/training_scripts/_common.py')
print('ENTORNO_LISTO' if ok else 'FALTAN_ARCHIVOS')
None
'@ | & $colab exec -s $session --timeout 0
```

Compuerta: la salida debe decir `ENTORNO_LISTO`. A partir de acá, para ejecutar una receta
en Colab se usa este patrón (`--timeout 0` = sin límite de inactividad, obligatorio para
entrenamientos largos):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/NN_script.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK NN')
None
'@ | & $colab exec -s $session --timeout 0
```

La receta misma detecta la raíz `/content` (padre de `training_scripts/`), llama a
`python -m millm_studio ...` con `check=True` y, si algo falla, levanta excepción.
**Compuerta de cada paso:** la salida debe contener `RECETA_OK NN`. Si en su lugar hay
traceback o excepción, detenete, leé el error y no avances. Si tu terminal local corta
comandos largos (~1 h), generá un wrapper ASCII en `%TEMP%`, ejecutalo con
`& $colab exec -s $session --timeout 0 -f <wrapper.py>` en segundo plano redirigiendo a un
log y consultá el log con `Get-Content -Tail 20`; no uses `-f` con archivos que tengan
tildes ni `ñ`.

---

## 6. Fase 2 — Entrenamiento, ablaciones y evaluación en Colab

### 6.1 Tabla maestra de recetas (orden real de ejecución)

| Orden | Receta | Requiere | Salida principal | T4 aprox (orientativo) |
|---|---|---|---|---|
| 1 | `01_preparar_entorno.py` | repo subido | diagnóstico (Python, paquetes, GPU, disco) | 1–2 min |
| 2 | `02_datos_base_es.py` | nada (opcional `--custom_jsonl`) | `/content/mi_llm/{tokenizer.json, data/pretrain_tokens.bin, data/sft_chat.jsonl}` | 25–50 min |
| 3 | `03_datos_codigo_jsonl.py` | 02 (carpeta) | `/content/mi_llm/data/code_sft_extra.jsonl` | < 1 min |
| 4 | `17_smoke_test_pipeline.py` | 02 (tokenizer + data) | `/content/millm_smoke/out/*_fp16.pt` + `reporte_smoke.md` | 10–20 min |
| 5 | `05_pretrain_base_53m.py` | 02 | `/content/mi_llm/out/millm_pretrain_fp16.pt` + `checkpoints/pretrain_resume.pt` | 50–75 min |
| 6 | `06_pretrain_continuacion.py` | 05 (resume) | actualiza `/content/mi_llm/out/millm_pretrain_fp16.pt` (pisa el de 2.500) | 50–75 min |
| 7 | `04_curar_sft_codigo.py` | 02, 03 y 05/06 (pretrain) | `/content/millm_code/data/{sft_chat.jsonl, sft_codigo_problemas.jsonl, code_curation.json}` | 2–5 min |
| 8 | `07_sft_chat_es.py` | 02, 05/06 | `/content/mi_llm/out/millm_sft_fp16.pt` | 40–60 min |
| 9 | `08_sft_codigo_especialista.py` | 04, 05/06 | `/content/millm_code/out/millm_sft_fp16.pt` | 30–50 min |
| 10 | `09_sft_codigo_problemas.py` | 04, 05/06 | `/content/millm_code_grpo/out/millm_sft_fp16.pt` | 20–35 min |
| 11 | `10_grpo_codigo_verificador.py` | 09 | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 15–30 min |
| 12 | `11_reason_r1_corto.py` | 07 (chat SFT) | `/content/millm_reason/out/millm_reason_corto_fp16.pt` | 10–25 min |
| 13 | `12_reason_r1_largo.py` | 07 (chat SFT) | `/content/millm_reason/out/millm_reason_largo_fp16.pt` | 30–55 min |
| 14 | `13_ablacion_adamw.py` | 02 (tokens + tokenizer) | control `/content/millm_abl_muon/out/millm_pretrain_fp16.pt` + `/content/millm_abl_adamw/out/millm_pretrain_fp16.pt` | 15–25 min por corrida |
| 15 | `14_ablacion_sin_qknorm_zloss.py` | 02; reutiliza control de 13 | `/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt` | 15–25 min |
| 16 | `15_ablacion_lr.py` | 02 | `/content/millm_abl_lr/lr_{0p0003,0p0006,0p0012}/out/millm_pretrain_fp16.pt` | 10–15 min por corrida (3) |
| 17 | `16_eval_comparativo.py` | tokenizer y checkpoints a evaluar | `/content/reportes/*.md` | 5–15 min por perfil |

**Ojo con el orden:** `04` tiene número menor que `05`, pero en ejecución real exige que
exista `/content/mi_llm/out/millm_pretrain_fp16.pt` (receta 05 o 06). Por eso va **después**
de 05/06. El resto sigue la numeración natural.

Detalle de cada comando (todos con el patrón `@'...'@ | & $colab exec -s $session --timeout 0`):

### 6.2 Preparación, datos y smoke test

**01 — Diagnóstico del entorno en Colab** (verifica Python, paquetes, GPU y disco):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/01_preparar_entorno.py'])
print('RECETA_OK 01')
None
'@ | & $colab exec -s $session --timeout 0
```

**02 — Datos base (Wikipedia ES + Alpaca/bertin/alpaca ES + código) + tokenizer BPE 16.384**
(25–50 min; si tenés un JSONL propio `{user, assistant}` por línea, sumalo con
`--custom_jsonl /content/mi_datos.jsonl`):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/02_datos_base_es.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 02')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida esperada: `/content/mi_llm/tokenizer.json`, `/content/mi_llm/data/pretrain_tokens.bin`,
`/content/mi_llm/data/sft_chat.jsonl`.

**03 — JSONL extra de código en español** (< 1 min; no llama a la CLI, escribe
`/content/mi_llm/data/code_sft_extra.jsonl`):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/03_datos_codigo_jsonl.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 03')
None
'@ | & $colab exec -s $session --timeout 0
```

**17 — Smoke test del pipeline completo con modelo chico** (hidden 256, 4 capas, seq 128;
corre pretrain 30 pasos → sft 10 → reason 10 → grpo 2 → eval local 2 prompts/40 tokens;
`--chunk_mb 0`; 10–20 min). Hacelo **antes** de gastar horas en 05–12:

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/17_smoke_test_pipeline.py', '--work_dir', '/content/millm_smoke', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 17')
None
'@ | & $colab exec -s $session --timeout 0
```

Compuerta: `RECETA_OK 17` y `/content/millm_smoke/reporte_smoke.md` creado; si el smoke
falla, **no** lances 05–12 y diagnosticá primero.

### 6.3 Base 53M — recetas 05 y 06

**05 — Pretrain base 2.500/7.500 pasos** (Muon+AdamW, QK-Norm, z-Loss; `--chunk_mb 45`;
50–75 min). Guarda resume cada 500 pasos en `/content/mi_llm/checkpoints/pretrain_resume.pt`
y exporta `/content/mi_llm/out/millm_pretrain_fp16.pt` + `.part0..2`:

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/05_pretrain_base_53m.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 05')
None
'@ | & $colab exec -s $session --timeout 0
```

Cuando 05 termine, **descargá ya el export de 2.500 pasos** si lo querés conservar
(ver Fase 3: `base` → `millm_pretrain_fp16.pt`), porque 06 reescribe ese archivo.

**06 — Continuación hasta 5.000/7.500** (mismo schedule cosine; 50–75 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/06_pretrain_continuacion.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 06')
None
'@ | & $colab exec -s $session --timeout 0
```

Si se corta la sesión a mitad de 05 o 06, relanzá el mismo comando: retoma desde
`checkpoints/pretrain_resume.pt` (no uses `--fresh` salvo que quieras reiniciar de cero).
Repetí la descarga de `base` al terminar 06 si querés guardar el checkpoint final de 5.000
(sobrescribe el nombre plano; renombralo antes, p. ej. `millm_pretrain_2500_fp16.pt`).

### 6.4 Curaduría de código (04) y rama chat (07)

**04 — Curar SFT de código y preparar `/content/millm_code`** (2–5 min; exige 02, 03 y el
pretrain de 05/06). Escribe `sft_chat.jsonl`, `sft_codigo_problemas.jsonl` y
`code_curation.json`:

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/04_curar_sft_codigo.py', '--work_dir', '/content/millm_code', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 04')
None
'@ | & $colab exec -s $session --timeout 0
```

**07 — SFT de chat en español** (rama `chat`, base `/content/mi_llm/out/millm_pretrain_fp16.pt`;
40–60 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/07_sft_chat_es.py', '--work_dir', '/content/mi_llm'])
print('RECETA_OK 07')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/mi_llm/out/millm_sft_fp16.pt` (+ `.partN`) y `checkpoints/sft_resume.pt`.
Si se corta, el mismo comando retoma; `--fresh` borra el resume antes de entrenar.

### 6.5 Especialista código 1 — receta 08

**08 — SFT de Python/JS/HTML** en `/content/millm_code` (exige 04 y pretrain de 05/06;
30–50 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/08_sft_codigo_especialista.py', '--work_dir', '/content/millm_code', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 08')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_code/out/millm_sft_fp16.pt` (rama `code1`).

### 6.6 Especialista código 2 — recetas 09 y 10 (SFT + GRPO)

**09 — SFT de resolución de problemas** en `/content/millm_code_grpo` (exige 04 y pretrain
de 05/06; 20–35 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/09_sft_codigo_problemas.py', '--work_dir', '/content/millm_code_grpo', '--source_work_dir', '/content/mi_llm', '--code_work_dir', '/content/millm_code'])
print('RECETA_OK 09')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_code_grpo/out/millm_sft_fp16.pt`.

**10 — GRPO con verificador de tests** (60 pasos, grupo 4, KL 0.04, timeout 10 s;
15–30 min). Parte siempre de `out/millm_sft_fp16.pt` del mismo `work_dir`; no tiene resume:

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/10_grpo_codigo_verificador.py', '--work_dir', '/content/millm_code_grpo'])
print('RECETA_OK 10')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_code_grpo/out/millm_grpo_fp16.pt` (rama `code2`).
Señal de progreso esperada: `mean_reward`/`max_reward` suben; si el verificador falla,
revisá los tests y el entorno, **no** modifiques el verificador para "hacerlo pasar".

### 6.7 Razonamiento estilo R1 — recetas 11 y 12

Ambas parten del **chat SFT** (`/content/mi_llm/out/millm_sft_fp16.pt`, receta 07), no del
pretrain base, y usan `/content/mi_llm/tokenizer.json`. Regeneran
`/content/millm_reason/data/sft_reasoning.jsonl` en cada corrida y no tienen resume.
Podés correr una o ambas (la rama `reason` de la fusión usa **`reason_largo`**).

**11 — Razonamiento R1 corto** (250 pasos, `think_weight=2.0`; 10–25 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/11_reason_r1_corto.py', '--work_dir', '/content/millm_reason', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 11')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_reason/out/millm_reason_corto_fp16.pt`.

**12 — Razonamiento R1 largo** (700 pasos, `think_weight=2.5`; 30–55 min):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/12_reason_r1_largo.py', '--work_dir', '/content/millm_reason', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 12')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_reason/out/millm_reason_largo_fp16.pt`.

### 6.8 Ablaciones — recetas 13, 14 y 15

Solo necesitan los datos base de 02 (`pretrain_tokens.bin` + `tokenizer.json`); usan
`--chunk_mb 0` (sin `.partN`) y no entran a la fusión final: se comparan con 16.

**13 — Optimizador: control Muon+AdamW vs AdamW puro** (800 pasos c/u; 15–25 min por
corrida). El control se guarda en `/content/millm_abl_muon` y se omite si ya existe:

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/13_ablacion_adamw.py', '--work_dir', '/content/millm_abl_adamw', '--control_dir', '/content/millm_abl_muon', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 13')
None
'@ | & $colab exec -s $session --timeout 0
```

Salidas: `/content/millm_abl_muon/out/millm_pretrain_fp16.pt` (control) y
`/content/millm_abl_adamw/out/millm_pretrain_fp16.pt` (variante).

**14 — Sin QK-Norm ni z-Loss** (800 pasos; 15–25 min; reutiliza el control de 13):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/14_ablacion_sin_qknorm_zloss.py', '--work_dir', '/content/millm_abl_sin_qknorm', '--control_dir', '/content/millm_abl_muon', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 14')
None
'@ | & $colab exec -s $session --timeout 0
```

Salida: `/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt`.

**15 — Barrido de learning rate** (3e-4, 6e-4, 1.2e-3; 400 pasos c/u; 10–15 min por
corrida; escala `muon_lr` y usa `min_lr = lr/10`):

```powershell
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/15_ablacion_lr.py', '--work_dir', '/content/millm_abl_lr', '--source_work_dir', '/content/mi_llm'])
print('RECETA_OK 15')
None
'@ | & $colab exec -s $session --timeout 0
```

Salidas: `/content/millm_abl_lr/lr_0p0003/out/millm_pretrain_fp16.pt`,
`.../lr_0p0006/out/millm_pretrain_fp16.pt`, `.../lr_0p0012/out/millm_pretrain_fp16.pt`.

### 6.9 Evaluación comparativa — receta 16

`16_eval_comparativo.py` junta tokenizer + checkpoints en `/content/millm_eval` y corre
`millm_studio eval --mode local` con perfiles de prompts:

- `--perfil general` (default): los 8 prompts en español de la CLI.
- `--perfil codigo`: 8 prompts de programación (se pasan por `--prompts` a `eval`).
- `--perfil razonamiento`: 6 prompts de razonamiento paso a paso.

Por defecto evalúa las 6 ramas (`base chat code1 code2 reason_corto reason_largo`);
los checkpoints inexistentes se omiten con aviso en ejecución real. Los informes van a
`/content/reportes/`.

```powershell
# Perfil general (6 ramas)
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/16_eval_comparativo.py', '--work_dir', '/content/mi_llm', '--work_root', '/content', '--eval_dir', '/content/millm_eval', '--perfil', 'general', '--out_md', '/content/reportes/eval_general.md'])
print('RECETA_OK 16 general')
None
'@ | & $colab exec -s $session --timeout 0

# Perfil codigo
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/16_eval_comparativo.py', '--work_dir', '/content/mi_llm', '--work_root', '/content', '--eval_dir', '/content/millm_eval', '--perfil', 'codigo', '--out_md', '/content/reportes/eval_codigo.md'])
print('RECETA_OK 16 codigo')
None
'@ | & $colab exec -s $session --timeout 0

# Perfil razonamiento
@'
import subprocess
subprocess.check_call(['python3', '/content/training_scripts/16_eval_comparativo.py', '--work_dir', '/content/mi_llm', '--work_root', '/content', '--eval_dir', '/content/millm_eval', '--perfil', 'razonamiento', '--out_md', '/content/reportes/eval_razonamiento.md'])
print('RECETA_OK 16 razonamiento')
None
'@ | & $colab exec -s $session --timeout 0
```

Ablaciones y barrido de LR (rutas absolutas en `--ckpts`; se evalúan con perfil general):

```powershell
@'
import subprocess
ckpts = [
    '/content/millm_abl_muon/out/millm_pretrain_fp16.pt',
    '/content/millm_abl_adamw/out/millm_pretrain_fp16.pt',
    '/content/millm_abl_sin_qknorm/out/millm_pretrain_fp16.pt',
    '/content/millm_abl_lr/lr_0p0003/out/millm_pretrain_fp16.pt',
    '/content/millm_abl_lr/lr_0p0006/out/millm_pretrain_fp16.pt',
    '/content/millm_abl_lr/lr_0p0012/out/millm_pretrain_fp16.pt',
]
subprocess.check_call(['python3', '/content/training_scripts/16_eval_comparativo.py',
    '--work_dir', '/content/mi_llm', '--work_root', '/content', '--eval_dir', '/content/millm_eval',
    '--ckpts', *ckpts, '--out_md', '/content/reportes/eval_ablaciones.md'])
print('RECETA_OK 16 ablaciones')
None
'@ | & $colab exec -s $session --timeout 0
```

Compuerta: los informes existen en `/content/reportes/` y se imprimen las tablas
comparativas (`distinct_2`, `max_repeat`, `avg_tok_s`, muestra). Para bajar los informes
a la PC: `& $colab download content/reportes/eval_general.md "$env:USERPROFILE\mi-llm-pro-53m\eval_general.md" -s $session`
(y análogos). Si desde Colab un `.md` llega convertido a notebook, guardalo como `.txt` o
renombralo.

---

## 7. Fase 3 — Descargar checkpoints por partes a la PC

Usá el helper del repo (`millm_studio.colab_runner`), que baja `.part0..N-1`, reensambla
en streaming (<2 MB de RAM local) y verifica SHA-256. Requiere `COLAB_EXE` exportado si
`colab.exe` no está en el PATH. Los nombres planos son los que esperan las recetas 18–20.

**Antes de cerrar la sesión, descargá todo lo que quieras conservar** (si la sesión muere,
`/content` puede perderse). Podés re-ejecutar este bloque cuando quieras: omite ramas que
todavía no existen en Colab y saltea las que ya tenés con el mismo SHA local.

```powershell
@'
from pathlib import Path
from millm_studio.colab_runner import exec_code, download_chunked, sha256_file

SESSION = "millm-pro"
DEST = Path.home() / "mi-llm-pro-53m" / "modelos_entrenados"
DEST.mkdir(parents=True, exist_ok=True)
RAMAS = [
    ("base", "/content/mi_llm/out/millm_pretrain_fp16.pt", "millm_pretrain_fp16.pt"),
    ("chat", "/content/mi_llm/out/millm_sft_fp16.pt", "millm_sft_fp16.pt"),
    ("code1", "/content/millm_code/out/millm_sft_fp16.pt", "millm_code_sft_fp16.pt"),
    ("code2", "/content/millm_code_grpo/out/millm_grpo_fp16.pt", "millm_code_grpo_fp16.pt"),
    ("reason_corto", "/content/millm_reason/out/millm_reason_corto_fp16.pt", "millm_reason_corto_fp16.pt"),
    ("reason_largo", "/content/millm_reason/out/millm_reason_largo_fp16.pt", "millm_reason_largo_fp16.pt"),
]
for token, remote, flat in RAMAS:
    probe = f"""import glob, hashlib, os
p = {remote!r}
if not os.path.isfile(p):
    print('NO_EXISTE')
else:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    print('PARTS=%d SHA=%s' % (len(glob.glob(p + '.part*')), h.hexdigest()))
"""
    out = exec_code(SESSION, probe)
    if "PARTS=" not in out:
        print(f"[falta en Colab] {token}: {remote} (se omite)")
        continue
    n_parts = int(out.split("PARTS=")[1].split()[0])
    sha = out.split("SHA=")[1].split()[0]
    if n_parts == 0:
        remote_rel = remote.lstrip("/")
        print(f"[sin .partN] {token}: se exporto con --chunk_mb 0; bajalo con 'colab download {remote_rel} <local> -s {SESSION}'")
        continue
    local = DEST / flat
    if local.is_file() and sha256_file(str(local)) == sha:
        print(f"[ya estaba OK] {token}: {local}")
        continue
    size = download_chunked(SESSION, remote.lstrip("/"), str(local), n_parts, expected_sha256=sha)
    print(f"[bajado OK] {token}: {size / (1024 * 1024):.1f} MB -> {local}")
'@ | python -B -
```

Bajá también el tokenizer (liviano) para poder evaluar/probar localmente:

```powershell
& $colab download content/mi_llm/tokenizer.json "$env:USERPROFILE\mi-llm-pro-53m\modelos_entrenados\tokenizer.json" -s $session
```

Compuerta: cada rama deseada imprime `[bajado OK]` o `[ya estaba OK]` con su tamaño
(~122 MB). Si `download_chunked` lanza error de SHA-256, borra el archivo y falla:
repetí la descarga (no uses el archivo parcial). Si el `.pt` remoto se exportó con
`--chunk_mb 0` (sin `.partN`), descargalo directo con
`& $colab download content/mi_llm/out/millm_pretrain_fp16.pt "$modelos\millm_pretrain_fp16.pt" -s $session`;
las recetas 05–12 usan `--chunk_mb 45`, así que normalmente tienen 3 partes.

---

## 8. Fase 4 — Fusión offline en la PC (`millm_studio merge`)

Todo esto corre **local en la PC**, sin torch ni GPU: `merge_models.py` usa NumPy
(`load_pt_without_torch`), calcula en float32, guarda fp16 y escribe `.partN` de 45 MB
(`--chunk_mb 45`, default de las recetas). Definí:

```powershell
$modelos = "$env:USERPROFILE\mi-llm-pro-53m\modelos_entrenados"
```

### 18 — Linear ponderada (rama final recomendada)

Default: `chat` 0.40, `code1` 0.25, `code2` 0.20, `reason` 0.15. La CLI normaliza los pesos
a suma 1 (si no se pasan, son uniformes). Salida:
`$modelos\millm_final_linear_fp16.pt` (+ `.partN`).

```powershell
python -B training_scripts\18_merge_linear.py --work_dir $modelos
```

Equivalente directo con la CLI (lo que la receta emite; `--ckpts` acepta rutas o tokens con
`--work_dir`):

```powershell
python -B -m millm_studio merge --method linear `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" "$modelos\millm_code_grpo_fp16.pt" "$modelos\millm_reason_largo_fp16.pt" `
  --weights 0.40 0.25 0.20 0.15 --out "$modelos\millm_final_linear_fp16.pt" --chunk_mb 45
```

### 19 — SLERP entre 2 ramas (default `chat` + `code1`, `t=0.45`)

SLERP exige **exactamente 2** checkpoints; `--t` va de 0 (primer ckpt) a 1 (segundo) y si
los vectores son casi colineales o nulos cae a LERP. Salida:
`$modelos\millm_slerp_chat_code_fp16.pt` (+ `.partN`).

```powershell
python -B training_scripts\19_merge_slerp.py --work_dir $modelos
```

Equivalente directo:

```powershell
python -B -m millm_studio merge --method slerp `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" `
  --t 0.45 --out "$modelos\millm_slerp_chat_code_fp16.pt" --chunk_mb 45
```

### 20 — Task Arithmetic (`base + Σ scales[i]·(ckpt_i − base)`)

`--base` es **obligatorio** en `task_arithmetic` (la CLI falla sin él). Default: base
`base` (`millm_pretrain_fp16.pt`), ramas `chat code1 code2 reason` con escalas
`0.50 0.40 0.40 0.25`. Salida: `$modelos\millm_final_ta_fp16.pt` (+ `.partN`).

```powershell
python -B training_scripts\20_merge_task_arithmetic.py --work_dir $modelos
```

Equivalente directo:

```powershell
python -B -m millm_studio merge --method task_arithmetic `
  --base "$modelos\millm_pretrain_fp16.pt" `
  --ckpts "$modelos\millm_sft_fp16.pt" "$modelos\millm_code_sft_fp16.pt" "$modelos\millm_code_grpo_fp16.pt" "$modelos\millm_reason_largo_fp16.pt" `
  --scales 0.50 0.40 0.40 0.25 --out "$modelos\millm_final_ta_fp16.pt" --chunk_mb 45
```

Notas de `20`: `reason_largo` se entrenó desde `chat` SFT, así que su delta ya contiene
parte del cambio de chat (doble conteo intencional); por eso la escala de `chat` (0.50)
es mayor que la de `reason` (0.25). Ajustá las escalas si ves sobre-ajuste.

Compuertas de fusión:

- Los tres comandos terminan con exit 0 y crean sus `.pt` (+ `.part0`, `.part1`, ...).
- Si falta alguna rama, la receta falla con "Faltan checkpoints": en ese caso adaptá
  `--ckpts`/`--weights`/`--scales` a las ramas disponibles (misma cantidad de pesos/escalas
  que de checkpoints) o descargá la rama faltante; no inventes rutas.
- No uses como `--out` un checkpoint de entrada.
- Con `--chunk_mb 0` se omite la fragmentación (solo se guarda el `.pt`).

Evaluación local opcional de las fusiones (NumPy en CPU, puede tardar varios minutos;
necesita `$modelos\tokenizer.json`, ya bajado en la Fase 3):

```powershell
python -B -m millm_studio eval --mode local --model_dir $modelos `
  --ckpts millm_final_linear_fp16.pt millm_slerp_chat_code_fp16.pt millm_final_ta_fp16.pt `
  --out_md "$modelos\eval_fusiones.md" --max_new_tokens 120
```

(`eval --mode local` resuelve los nombres de `--ckpts` dentro de `--model_dir`; no existe
`--perfil` acá: si querés prompts propios, usá `--prompts ...`.)

---

## 9. Fase 5 — Apagar Colab y verificar

Hacelo **apenas termines de descargar**, para no quemar unidades de cómputo:

```powershell
python -B -m millm_studio colab-status --session $session
& $colab stop -s $session
# Alternativa via CLI de millm_studio:
python -B -m millm_studio colab-stop --session $session
# Si hubo sesiones extra (p. ej. de paralelizacion):
& $colab sessions
& $colab stop --all
& $colab sessions
& $colab usage
```

Compuerta: `colab sessions` / `colab usage` deben mostrar `No active sessions found on
server.`, `Usage rate: 0.00/hr` y `Active assignments: 0`. Si queda alguna, `colab stop
--all` de nuevo y verificá.

---

## 10. Fase 6 — Probar los modelos fusionados offline (PC, sin GPU)

Con `$modelos` apuntando a la carpeta de checkpoints fusionados (tiene `tokenizer.json`):

```powershell
$env:MILLM_MODEL_DIR = $modelos
python -B -m millm_studio chat --model_dir $modelos --ckpt millm_final_linear_fp16.pt --debug
python -B -m millm_studio ui --model_dir $modelos --ckpt millm_final_linear_fp16.pt --host 127.0.0.1 --port 7860
```

- `chat` usa `LocalChatBackend` (torch si está; si no, fallback `NumPyMiLLM`); probá
  `/pensar`, `/debug`, `/temp 0.45`, `/limpiar`, `/salir`. `--int8` reduce RAM (~90 MB vs
  ~240 MB) a costa de algo de velocidad.
- `ui` abre la interfaz web local en `http://127.0.0.1:7860` (con `--no-browser` no abre
  el navegador solo).
- `chat --mode auto` (default) elige offline/Colab; para forzar offline usá
  `--mode local` o `--mode numpy`.
- Para que `chat`/`ui` lo encuentren automáticamente sin pasar `--ckpt`, copiá el modelo
  elegido a `%USERPROFILE%\mi-llm-pro-53m\` con un nombre de prioridad, por ejemplo
  `millm_pro_53m_final_fp16.pt` (orden: `millm_pro_53m_v2_final_fp16.pt`,
  `millm_pro_53m_reason_fp16.pt`, `millm_pro_53m_final_fp16.pt`,
  `millm_pro_53m_merged_fp16.pt`, `millm_pro_53m_base_fp16.pt`).
- Si guardás la salida de un entrenamiento en un `.log` local, podés seguirla con
  `python -B -m millm_studio watch --log <archivo.log>` (en Colab el progreso sale en vivo
  por `colab exec`).

---

## 11. Paralelización, reanudación y costos

- **Costo total T4 orientativo** (sin paralelizar, todo el plan): ~6–11 h de GPU sumando
  02, 17, 05, 06, 07, 08, 09, 10, 11, 12, 13 (2 corridas), 14, 15 (3 corridas) y 16 (3
  perfiles + ablaciones).
- **Paralelizar** es posible con sesiones separadas de Colab (`colab new -s <otra-sesion> ...`),
  pero Colab Pro suele limitar sesiones simultáneas (`HTTP 412`): mantené como máximo **2**
  y apagá las que terminan. Cada sesión nueva necesita su propia subida del paquete y, si
  va a entrenar, de los datos base (`/content/millm_studio`, `/content/training_scripts`,
  `/content/mi_llm/tokenizer.json`, `/content/mi_llm/data/*` y, para 04/08/09/11/12, el
  pretrain o chat SFT correspondiente). El uso en `colab_runner`/recetas siempre se
  parametriza con `--session` (el default es `millm-pro`).
- **Cuándo paralelizar**: las ablaciones 13–15 solo dependen de 02, así que pueden correr
  en una segunda sesión mientras avanza la base; la evaluación 16, una vez que existen los
  checkpoints a comparar. No lances 08/09/10 antes de tener 04 y el pretrain.
- **Reanudación**: `pretrain` y `sft` retoman desde `checkpoints/pretrain_resume.pt` /
  `checkpoints/sft_resume.pt` si se corta la sesión; `--fresh` borra el resume antes de
  entrenar. `grpo`, `reason` y las ablaciones no tienen resume: se relanzan de cero.
  Si el disco de Colab se reinició, volvé a subir el paquete y los datos/checkpoint base.
- **Watchdog**: `colab exec` con `--timeout 0` no corta por inactividad. Si el cliente
  local pierde la conexión, la celda en Colab puede seguir; reconectá con
  `& $colab status -s $session` y mirá la salida antes de relanzar (evitá dos corridas
  escribiendo el mismo `work_dir`).

---

## 12. Problemas frecuentes

| Síntoma | Causa / acción |
|---|---|
| `Backend returned HTTP 503` al crear sesión | Falta cupo para esa GPU: probá `--gpu T4 --high-mem` o `--gpu T4` con `COLAB_CLI_ASSIGN_RETRIES=1` |
| `HTTP 412` al abrir sesiones | Límite de sesiones simultáneas de Colab Pro: entrená en tandas de 2 y apagá las terminadas |
| `No such option: -c` en `colab exec` | `google-colab-cli` no tiene `-c`: mandá Python por `stdin` o con `-f archivo.py` |
| Se cortó Colab a mitad de entrenamiento | Reabrí sesión, re-subí lo necesario y repetí el mismo comando; `pretrain`/`sft` retoman del resume |
| `CUDA out of memory` en T4 | Bajá `--batch_size` a la mitad y duplicá `--grad_accum` (mismo batch efectivo) |
| `loss: nan` o `inf` | Cortá y bajá `--lr` a la mitad; no sigas gastando GPU |
| `.md` bajado de Colab se ve como JSON/notebook | La API de Jupyter convierte `.md`: guardalo como `.txt` en Colab o renombralo al bajarlo |
| `--perfil` no reconocido en `millm_studio eval` | `--perfil` es flag de la receta `16_eval_comparativo.py`, no de `eval`; en `eval` usá `--prompts` |
| Faltan checkpoints al fusionar | La receta 18/19/20 exige todos sus tokens en `--work_dir`; descargá la rama faltante o ajustá `--ckpts`/`--weights`/`--scales` |
| `download_chunked` falla por SHA-256 | El helper borra el archivo y lanza `ValueError`: repetí la descarga; verificá `num_parts` |
| Un `--dry_run` "pasa" pero el comando real falla | El dry-run solo avisa de faltantes; corré la receta real y verificá `RECETA_OK NN` y las salidas |

---

## 13. Definición de terminado (mostrá evidencia de cada ítem)

- [ ] **Local:** `python -B -m millm_studio info` y `check` OK; `python -B -m unittest discover -s tests` OK.
- [ ] **Recetas:** `python -B -m py_compile` de `training_scripts/*.py` OK y
      `python -B .agents\skills\millm-training-recipes\scripts\validate_training_scripts.py --repo .`
      termina con 0 errores (si la skill está instalada).
- [ ] **Colab:** 01, 02, 03, 17 (smoke) → 05, 06, 04, 07, 08, 09, 10, 11/12, 13, 14, 15 y 16
      ejecutados con `RECETA_OK NN` y sus artefactos presentes.
- [ ] **Evaluaciones:** `/content/reportes/eval_general.md`, `eval_codigo.md`,
      `eval_razonamiento.md`, `eval_ablaciones.md` generados y descargados.
- [ ] **Descarga:** las 6 ramas en `%USERPROFILE%\mi-llm-pro-53m\modelos_entrenados\`
      con los nombres planos (`millm_pretrain_fp16.pt`, `millm_sft_fp16.pt`,
      `millm_code_sft_fp16.pt`, `millm_code_grpo_fp16.pt`,
      `millm_reason_corto_fp16.pt`, `millm_reason_largo_fp16.pt`) y `tokenizer.json`,
      todas con `[bajado OK]`/`[ya estaba OK]` y SHA-256 verificado.
- [ ] **Fusión:** `millm_final_linear_fp16.pt`, `millm_slerp_chat_code_fp16.pt` y
      `millm_final_ta_fp16.pt` creados en `$modelos` (con sus `.partN` de 45 MB o
      `--chunk_mb 0`), exit 0 en las tres recetas.
- [ ] **Offline:** `chat` y/o `ui` responden con el modelo fusionado.
- [ ] **Colab apagado:** `colab sessions` sin sesiones activas, `Usage rate: 0.00/hr`,
      `Active assignments: 0`.

Al terminar, entregá un resumen con: comandos exactos ejecutados, rutas de los artefactos,
tiempos/costos reales observados, resultados de evaluación (tabla comparativa) y cualquier
desviación o paso omitido con su motivo. No afirmes que algo está listo sin su salida real.
