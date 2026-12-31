---
name: millm-colab-trainer
description: >-
  Orquesta entrenamientos, escalado (53.5M, 120M, 250M), fusiones BTM/TIES y
  despliegues limpios de MiLLM-Studio en Google Colab Pro y PCs locales de 4 GB
  de RAM. Usar cuando el usuario pida entrenar en Colab Pro, escalar MiLLM a
  120M/250M, lanzar especialistas en paralelo, depurar SFT multi-turno o TIES, o
  preparar un repositorio MiLLM sin binarios para GitHub.
---

# Orquestador Colab Pro y Escalado MiLLM

Flujo operativo probado en producción para dimensionar modelos `MiLLM` desde cero, entrenar en Google Colab Pro (T4 / L4 / A100), transferir pesos pesados sobre conexiones lentas, fusionar ramas con NumPy y verificar el cierre limpio de GPU y repositorio.

## Cuándo SÍ y Cuándo NO

- **Cuándo SÍ usar esta skill:**
  - Calcular presupuesto de parámetros, tokens Chinchilla, KV-cache en 4 GB RAM y costos de GPU antes de entrenar (`53.5M`, `88M`, `120M`, `250M`).
  - Orquestar corridas largas o multi-agente en Colab Pro con `google-colab-cli` en Windows PowerShell 5.1.
  - Prevenir fallos ya observados en SFT multi-turno, `<think>` estilo R1 y fusiones `TIES` / `DARE-TIES`.
  - Preparar el repositorio de código sin archivos binarios pesados antes de subir a GitHub.
- **Cuándo NO usarla:**
  - Para crear o editar recetas `training_scripts/NN_*.py` o validar flags CLI contra `--help` → usá la skill `millm-training-recipes`.

## Paso 1: Dimensionamiento y presupuesto (`calc_millm_budget.py`)

Antes de encender una GPU en Colab, calculá el tamaño exacto, el objetivo Chinchilla (`20×` tokens/parámetro) y la huella en una PC de **4 GB RAM**:

```powershell
python -B ".\.agents\skills\millm-colab-trainer\scripts\calc_millm_budget.py" --preset 120m
```

Presupuestos de referencia (`MiLLM` GQA + SwiGLU + QK-Norm + embeddings compartidos):

| Preset | Arquitectura (`hidden` / `layers` / `heads:kv` / `ffn` / `seq`) | Parámetros únicos | GGUF `q8_0` est. | Tokens meta (`20×`) | GPU recomendada |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `53m` | `640` / `10` / `10:2` / `1728` / `512` | `53,508,480` | `~55 MB` | `~1.07B` | T4 (`fp16`) |
| `88m` | `768` / `12` / `12:2` / `2048` / `1024` | `85,741,824` | `~86 MB` | `~1.71B` | L4 / T4 (`--grad_checkpoint`) |
| `120m` | `768` / `16` / `12:4` / `2304` / `1024` | `122,710,784` | `~124 MB` | `~2.45B` | A100 / L4 (`bf16` + `--grad_checkpoint`) |
| `150m` | `896` / `16` / `14:2` / `2432` / `1024` | `148,667,264` | `~150 MB` | `~2.97B` | A100 / L4 (`bf16` + `--grad_checkpoint`) |
| `250m` | `1024` / `19` / `16:4` / `2816` / `2048` | `247,534,592` | `~243 MB` | `~4.95B` | A100 (`bf16` + `--grad_checkpoint` + Drive) |
| `500m` | `1280` / `26` / `20:4` / `3584` / `2048` | `501,093,888` | `~507 MB` (`q4_0 ~277 MB`) | `~10B` (multi-shard) | A100 (`bf16` + `--profile v3` + `--shard_mb 256`) |
| `chess_50m` | `640` / `10` / `10:2` / `1728` / `512` (vocab `2048` UCI) | `~44.3M` | `~48 MB` (`.mia ultra ~15-22 MB`) | Lichess CC0 `Elo>=1800` | T4 / L4 / A100 (`python-chess` validado) |

## Paso 2: Flujo operativo en Colab Pro (PowerShell 5.1)

Consultá [./references/colab-pro-ops.md](./references/colab-pro-ops.md) para los comandos exactos. Reglas críticas:

1. **PowerShell 5.1 estricto:** usá `;` y revisá `$LASTEXITCODE`; nunca uses `&&` ni `||`.
2. **Hasta 2 slots GPU reutilizados:** Colab Pro suele limitar a ~2 GPUs activas simultáneas. Reutilizá un mismo slot dejando `base_master.pt`, `model.py` y `tokenizer.json` en `/content/`.
3. **Subida por chunks de `2 MB` y bajada por chunks de `45 MB`:** en conexiones residenciales lentas, envolvé `colab.exe` en `subprocess.run(..., timeout=...)` con reintentos (120s subida, 240s bajada), reensamblá y verificá siempre cabecera `b'PK'` y `SHA-256`.
4. **Respaldo en Drive para `120M`/`250M`:** en corridas multi-tramo (`--save_every 500`), sincronizá los checkpoints reanudables a Google Drive o a un repo privado para no depender de tu ancho de banda de subida si la VM se desconecta.
5. **Cierre por slot (`-s`), nunca `stop --all` con compañeros activos:** cada agente paralelo apaga solo su sesión (`colab stop -s <slot>`); reservá `colab stop --all` para el cierre final del coordinador.

## Paso 3: Anti-patrones verificados en producción

1. **SFT multi-turno real con máscara `-100`:** si entrenás solo ejemplos de 1 turno, en charlas reales de 2+ mensajes el modelo se copia su saludo anterior. Usá formato `{"messages": [...]}` en `sft_chat.jsonl` (enmascarado `-100` en `system`, `user` y `<|assistant|>\n`).
2. **No duplicar anclas de saludo antes de TIES:** repetir exactamente `"¡Hola! ¿Cómo estás? ¿En qué te puedo ayudar hoy?"` en 5 ramas hace que **TIES** refuerce esa frase como respuesta por defecto ante mensajes cortos o ambiguos.
3. **Identidad + abstención explícita:** incluí preguntas variadas de identidad (*"¿quién te creó?"*, *"¿qué sos?"*) solo en Chat/Tutor y anclas breves de abstención honesta.
4. **Temperatura `0.45–0.60` en `53M`–`120M`:** `temperature >= 0.85` en modelos compactos dispara invención de palabras y mezcla de código; mantené `0.45–0.60` con `top_p=0.9` y `repetition_penalty=1.15`.
5. **Evaluación integral post-fusión:** evaluá SIEMPRE tanto 1-turno como **multi-turno** (`hola` → pregunta real), más `verify_python_solution` (AST), `repetition_penalty_health` (`distinct_2`), fuga de identidad y bloques `<think>...</think>`.

## Paso 4: Fusión local en 4 GB RAM y verificación obligatoria

- Corré cada `python -B -m millm_studio merge --chunk_mb 0 ...` y cada evaluación `NumPyMiLLM` en **subprocesos separados** para liberar RAM entre checkpoints y no superar ~600 MB.
- Para correr modelos `120M`/`250M` fluido en 4 GB RAM o en CPU gratis, exportá con `python -B -m millm_studio export-gguf --quant q8_0`.
- **Verificación obligatoria antes de dar por cerrada la sesión:**
  1. `& $colab sessions` devuelve `No active sessions found on server.` y `& $colab usage` muestra `Usage rate: 0.00/hr` y `Active assignments: 0`.
  2. El repo de código tiene `0` binarios pesados (`*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.safetensors`, `tokenizer.json`), comprobado antes de `git commit`.
  3. Toda suite modificada (`unittest`, `validate_training_scripts.py`, `dump_cli_contract.py --check`) termina con código `0`.
