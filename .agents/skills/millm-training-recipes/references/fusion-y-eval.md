# Fusión, evaluación y descarga (checkpoints)

Los flags exactos de cada subcomando están en `cli-contract.md` (generado desde
`--help`); acá va la semántica que no se ve en `--help`.

## 1. Mapa de ramas, work_dirs y nombres locales

| Token (`_common`) | Ruta en Colab | Receta | Nombre plano local (`LOCAL_NAMES`) |
|---|---|---|---|
| `base` | `/content/mi_llm/out/millm_pretrain_fp16.pt` | 05/06 | `millm_pretrain_fp16.pt` |
| `chat` | `/content/mi_llm/out/millm_sft_fp16.pt` | 07 | `millm_sft_fp16.pt` |
| `code1` | `/content/millm_code/out/millm_sft_fp16.pt` | 08 | `millm_code_sft_fp16.pt` |
| `code2` | `/content/millm_code_grpo/out/millm_grpo_fp16.pt` | 09 + 10 | `millm_code_grpo_fp16.pt` |
| `reason_corto` | `/content/millm_reason/out/millm_reason_corto_fp16.pt` | 11 | `millm_reason_corto_fp16.pt` |
| `reason` / `reason_largo` | `/content/millm_reason/out/millm_reason_largo_fp16.pt` | 12 | `millm_reason_largo_fp16.pt` |

`_common.resolve_local_ckpt(token, models_dir)`: si `token` existe como ruta se usa
tal cual; si no, se busca `LOCAL_NAMES[token]` (o el propio texto si no es un token
conocido) dentro de `models_dir` (`--work_dir`/`--models_dir` de las recetas 18–20).
Un checkpoint 53M en `fp16` pesa ~122 MB. Las ablaciones (13–15) no entran a la
fusión final; se comparan con `16`.

## 2. `millm_studio merge`

Motor en `millm_studio/merge_models.py`: si hay `torch` usa `merge_checkpoints`;
si no, `merge_checkpoints_numpy` (lee los `.pt` con `load_pt_without_torch`). Corre
en PC sin GPU. Calcula en `float32` y guarda `fp16`. Después de escribir el `.pt`
borra los `.part*` viejos (`glob(path + ".part*")`) y, si `--chunk_mb > 0`, parte el
archivo en streaming en `.part0`, `.part1`, ... de hasta `chunk_mb` MB cada uno
(`write_chunks`). `--chunk_mb 0` deja solo el `.pt`. Default de la CLI: `50`; las
recetas 18–20 usan `45` (o el `--chunk_mb` que les pases).

| `--method` | Fórmula | Reglas que valida la CLI |
|---|---|---|
| `linear` (default) | `sum(w_i * ckpt_i)` con `w_i` normalizados a suma 1 | `--weights` opcional (si falta: iguales); si viene, misma cantidad que `--ckpts`, finitos, suma > 0 |
| `slerp` | interpolación esférica entre 2 vectores con `--t` (default CLI `0.5`) | exactamente 2 `--ckpts`; `t` finito; `t=0` → primer ckpt, `t=1` → segundo; si los vectores son casi colineales o nulos cae a LERP |
| `task_arithmetic` | `base + sum(scales_i * (ckpt_i - base))` | `--base` obligatorio; `--scales` opcional (default 1.0 por rama); si viene, misma cantidad que `--ckpts`; base y ramas deben tener el mismo state dict (claves y formas) |

Cualquier método exige al menos 1 checkpoint y archivos `.pt` con `state_dict` de
tensores válido. Si los checkpoints no comparten arquitectura/claves, falla.

Recetas locales (defaults):

| Receta | Comando que emite (resumen) | Salida default |
|---|---|---|
| `18_merge_linear.py` | `merge --method linear --ckpts ...chat code1 code2 reason --weights 0.40 0.25 0.20 0.15 --chunk_mb 45` | `<work_dir>/millm_final_linear_fp16.pt` |
| `19_merge_slerp.py` | `merge --method slerp --ckpts ...chat code1 --t 0.45 --chunk_mb 45` | `<work_dir>/millm_slerp_chat_code_fp16.pt` |
| `20_merge_task_arithmetic.py` | `merge --method task_arithmetic --base ...base --ckpts ...chat code1 code2 reason --scales 0.50 0.40 0.40 0.25 --chunk_mb 45` | `<work_dir>/millm_final_ta_fp16.pt` |

Nota de `20`: `reason` (largo) se entrenó desde `chat` SFT, así que su delta ya
contiene parte del cambio de chat (doble conteo intencional); por eso la escala de
`chat` es mayor que la de `reason`. Ajustar escalas si hay sobre-ajuste.

## 3. `millm_studio eval`

- `--mode {colab,local}` (default `colab`): en `local` usa `LocalChatBackend` con
  `--model_dir` (carpeta que debe tener `tokenizer.json`); los nombres de `--ckpts`
  se resuelven relativos a `model_dir` o como rutas absolutas. `--ckpts` acepta
  varios valores separados por espacio y también listas separadas por coma.
- Defaults: `--ckpts auto`, `--temperature 0.7`, `--top_p 0.9`,
  `--max_new_tokens 160`, `--repetition_penalty 1.15`; `--int8` opcional en CPU;
  `--prompts` reemplaza los 8 prompts en español por defecto; `--out_md` (alias
  `--out-md`) guarda el informe Markdown además de imprimirlo.
- `--mode colab` usa `ColabChatBackend` con `--session` (default `millm-pro`) y
  `--remote_dir` (default `/content/mi_llm_pro`).

**Trampa de flags:** `--perfil {general,codigo,razonamiento}` NO es un flag de
`millm_studio eval`; es un flag de la receta `16_eval_comparativo.py`. La receta
traduce `codigo`/`razonamiento` a `--prompts ...` y `general` deja los prompts por
defecto de la CLI. `16` junta en `--eval_dir` (default `/content/millm_eval`) el
`tokenizer.json` de `--work_dir` y enlaces/copias de cada checkpoint con etiqueta
segura (`base`→`base_pretrain.pt`, `chat`→`chat_sft.pt`, `code1`→
`code1_sft_codigo.pt`, `code2`→`code2_grpo_codigo.pt`, `reason_corto`→
`reason_corto.pt`, `reason_largo`→`reason_largo.pt`; rutas propias → basename
saneado), y corre `eval --mode local --model_dir <eval_dir> --ckpts <etiquetas>.pt`.
En ejecución real omite checkpoints inexistentes con aviso; si no queda ninguno,
falla. Default de `--ckpts`: `base chat code1 code2 reason_corto reason_largo`.
Para las ablaciones, pasar rutas absolutas en `--ckpts` y un `--out_md` propio.

## 4. Descarga por partes y verificación (`colab_runner`)

`millm_studio/colab_runner.py` es un módulo de funciones, no un subcomando con
parser. API real:

| Función | Qué hace |
|---|---|
| `find_colab_exe()` | Busca `colab.exe` en `COLAB_EXE`, ruta por defecto, `PATH` |
| `exec_streaming(session, script_path, timeout=0)` | `colab exec -s <session> --timeout <n> -f <script_path>` con salida en vivo |
| `exec_code(session, python_code, timeout=120)` | Escribe `python_code` a un `.py` temporal y lo ejecuta con `colab exec ... -f`; devuelve stdout |
| `download_chunked(session, remote_base_path, local_out_path, num_parts, expected_sha256=None)` | Baja `<remote>.part0..partN-1` con `colab download -s`, los reensambla en streaming, verifica SHA-256 si se pasa y borra las partes locales |
| `reassemble_chunks(part_paths, out_path)` | Concatena partes en orden sin cargarlas en RAM; devuelve bytes |
| `sha256_file(path)` | SHA-256 en streaming |
| `status(session)` / `stop_session(session)` | Envoltorios de `colab status -s` / `colab stop -s` (también `millm_studio colab-status|colab-stop --session`) |

Flujo típico al terminar un entrenamiento en Colab:

1. Contar partes y obtener el hash remoto con `exec_code` (el `.pt` completo sigue
   existiendo en Colab, así que su SHA-256 es el del archivo reensamblado):
   ```python
   from millm_studio.colab_runner import exec_code, download_chunked
   code = (
       "import glob, hashlib\n"
       "p = '/content/millm_code/out/millm_sft_fp16.pt'\n"
       "h = hashlib.sha256()\n"
       "with open(p, 'rb') as f:\n"
       "    for b in iter(lambda: f.read(1 << 20), b''):\n"
       "        h.update(b)\n"
       "print('PARTS=%d SHA=%s' % (len(glob.glob(p + '.part*')), h.hexdigest()))\n"
   )
   out = exec_code("millm-pro", code)
   n_parts = int(out.split("PARTS=")[1].split()[0])
   sha = out.split("SHA=")[1].split()[0]
   download_chunked("millm-pro", "content/millm_code/out/millm_sft_fp16.pt",
                    r"C:\models\millm_code_sft_fp16.pt", n_parts, expected_sha256=sha)
   ```
   (El código remoto hashea en streaming con `hashlib`, sin depender de imports
   del repo; `exec_code` corre con `-f` sobre un `.py` temporal. El `.pt` completo
   sigue existiendo en Colab, así que su hash es el del archivo reensamblado.)
2. `colab-stop --session millm-pro` (o `colab stop --all`) al terminar de bajar.

## 5. Smoke test (receta 17)

`17_smoke_test_pipeline.py` prepara `/content/millm_smoke` enlazando/copiando
`tokenizer.json` y `data/` de `/content/mi_llm` (sin enlazar el pretrain), borra
los resumes `pretrain_resume.pt` y `sft_resume.pt` de ese work_dir y corre el
pipeline con modelo chico (`hidden 256`, 4 capas, `seq_len 128`, `vocab 16384`,
`chunk_mb 0`): pretrain 30 pasos → sft 10 pasos (200 ejemplos) → reason 10 pasos
(`millm_smoke_reason_fp16.pt`) → grpo 2 pasos (grupo 2) → eval local con 2 prompts
y 40 tokens nuevos. Salidas: `/content/millm_smoke/out/millm_pretrain_fp16.pt`,
`millm_sft_fp16.pt`, `millm_smoke_reason_fp16.pt`, `millm_grpo_fp16.pt` y
`/content/millm_smoke/reporte_smoke.md`; si falta alguno termina con código 1.
No sirve como modelo de producción: valida que la CLI, los datos y el eval
funcionan antes de gastar horas de T4.

## 6. Errores comunes

| Síntoma | Causa / corrección |
|---|---|
| `merge --method slerp` con 3 checkpoints | SLERP exige exactamente 2; usar `linear` o `task_arithmetic` |
| `task_arithmetic` sin `--base` | La CLI lanza `ValueError`; `--base` es obligatorio |
| `--weights` o `--scales` con distinta cantidad que `--ckpts` | Deben coincidir 1 a 1 en orden |
| `--perfil` pasado directo a `millm_studio eval` | No existe en la CLI: es flag de `16_eval_comparativo.py` |
| `16` omite checkpoints | En real omite los `.pt` inexistentes con aviso; revisar `--ckpts`/`--work_root` o las rutas |
| `download_chunked` con `num_parts` incorrecto | Contar los `.partN` reales antes; el índice empieza en 0 |
| SHA-256 no coincide | `download_chunked` borra el archivo de salida y lanza `ValueError`; repetir la descarga |
| `merge` pisa el `.pt` de base por accidente | El `--out` es un archivo nuevo; no usar como `--out` un checkpoint de entrada |
