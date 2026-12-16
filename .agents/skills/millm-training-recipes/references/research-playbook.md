# Playbook de investigación (buscar antes de inventar)

Investigar es responder preguntas verificables con fuentes primarias y fecha, no
juntar links. Se investiga **solo lo que el repo no responde**; primero se lee el
código, el `--help` real y la documentación local.

## 1. Qué se responde adentro del repo (siempre primero)

| Pregunta | Dónde mirar |
|---|---|
| ¿Existe el subcomando / flag / valor? | `python -B -m millm_studio <sub> --help` y `millm_studio/*.py` |
| ¿Qué produce y dónde? | `references/cli-contract.md`, sección "Recetas de entrenamiento" de `README.md`, código del trainer |
| ¿Cómo se llama un work_dir o artefacto? | `training_scripts/_common.py` (`ARTIFACTS`, `LOCAL_NAMES`) |
| ¿Qué cubre la suite? | `tests/` (`grep` por el módulo o comando tocado) |
| ¿Qué datos hay y con qué licencia? | sección "Datasets y licencias" de `README.md` |
| ¿Cómo se usa en Colab / PC? | secciones "Entrenar en Google Colab" y "Uso rápido" de `README.md` |

Si el `--help` y la documentación se contradicen, manda el `--help`/código: hay que
corregir la documentación en el mismo cambio.

## 2. Qué se investiga afuera (y qué se registra)

| Tipo de pregunta | Fuente primaria | Qué registrar |
|---|---|---|
| Librería / API (PyTorch, tokenizers, datasets, NumPy, Google Colab CLI) | Documentación oficial + versión instalada (`python -m pip show <pkg>`) + release notes | Versión exacta que usa Colab/PC y ejemplo mínimo probado |
| Técnica / algoritmo (Muon, GRPO, R1, QK-Norm, z-loss, SLERP, task arithmetic, Branch-Train-Merge) | Paper original + implementación de referencia reconocida | Diferencia concreta con `millm_studio` (no asumir que es igual) |
| Dataset candidato | Página oficial del dataset / hub / licencia explícita | Nombre, URL, licencia, tamaño, idioma, fecha de consulta |
| Repo de inspiración | Repositorio real con estrellas y último commit verificables | "Idea → cómo la aplicamos acá"; nunca inventar repo, URL ni métricas |
| Comandos de Colab / sesión | `colab --help`, `colab exec --help`, `colab upload --help` reales o docs oficiales | Sintaxis exacta (p. ej. `colab exec` no tiene `-c`) |

Reglas de evidencia:

- Fecha siempre (año-mes-día) y URL completa; si no hay URL, decir de dónde salió.
- No citar de memoria: si no se pudo abrir la fuente, marcarlo como "sin verificar".
- Si la búsqueda no está disponible o no devuelve nada: decirlo y seguir con lo local.
- No prometer resultados ("mejora 5 puntos") sin medición propia; a lo sumo reportar
  lo que dice la fuente, atribuido.

### Cómo aplicar cada técnica al repo (chuleta)

- **Muon**: el repo usa Muon (Newton-Schulz de 5 pasos) solo en pesos 2D y AdamW
  para el resto; `--optimizer muon|adamw`, `--muon_lr` escala aparte de `--lr`.
- **GRPO**: el repo muestrea `group_size` respuestas por paso, las puntúa con un
  verificador Python **aislado** (allowlist AST + subproceso `-I` + timeout por test,
  `--verifier_timeout`) y reward = `passed / total`; `--kl_beta` penaliza alejarse del
  modelo de referencia. No aflojar el verificador para subir el reward.
- **R1 (`reason`)**: el dataset (`build_reasoning_dataset`) se regenera en cada
  corrida en `<work_dir>/data/sft_reasoning.jsonl`; `--think_weight` pondera los
  tokens del bloque ` thinking...</think>`. Parte del **chat SFT**, no del pretrain.
- **QK-Norm + z-Loss**: flags `--use_qk_norm {0,1}` y `--z_loss` del pretrain; las
  ablaciones 13–15 miden su aporte y el de LR/optimizador.
- **Fusión**: ver `references/fusion-y-eval.md` (semántica exacta de cada método).

## 3. Herramientas por harness

**OpenCode**

- Búsqueda web: `websearch` / `webfetch`; para investigación amplia, skills como
  `agent-reach`, `deep-research`, `search-first` o `github-inspiration`.
- Repo: `glob`/`grep`/`read` y subagente `explore`; investigación paralela con
  subagente `general` (alcances disjuntos, sin escribir los mismos archivos).
- Verificación: `shell` (PowerShell 5.1: sin `&&`, refrescar `PATH` antes de
  `git`/`node`/`npx`).

**Antigravity**

- Búsqueda web integrada / fetch de URLs y servidores MCP habilitados.
- Skills de workspace en `.agents/skills/` (se invocan solas por descripción o con
  `/<nombre>`); reglas globales en `~/.gemini/config/rules/`.
- Para trabajos largos: dividir preguntas, escribir hallazgos en la respuesta o en un
  archivo de trabajo, no confiar en memoria de sesión.

**Ambos**: no inventar repos, URLs, estrellas, versiones, flags ni resultados. Si una
fuente contradice al repo, gana el repo y se anota la diferencia.

## 4. Formato del informe de investigación

Antes de codear, dejar en el hilo (o en el plan) una tabla corta:

| Pregunta | Hallazgo | Fuente (URL + fecha) | Cómo aplica en MiLLM-Studio | Confianza |
|---|---|---|---|---|
| ¿X flag existe y qué valores acepta? | ... | `--help` local (2026-12-16) | `cmd += [...]` | Alta |

Máximo 3–7 filas por tanda. Si una fila queda "sin evidencia encontrada", decirlo y
no usarla como base de una decisión. Cerrar con la decisión tomada en 1–3 bullets.

## 5. Licencias y atribución (datasets y código de terceros)

1. Buscar la licencia **explícita** en la página oficial del dataset/repo (no en un
   espejo ni en un blog).
2. Si no declara licencia → **no se usa**; anotarlo en `DATASETS_LICENSES.md` como
   "sin licencia declarada (no usar)".
3. Registrar en `DATASETS_LICENSES.md`: nombre, fuente, licencia, uso previsto y
   fecha de verificación.
4. Ojo con licencias restrictivas: `cc-by-nc-*` prohíbe uso comercial (por ejemplo
   `nickrosh/Evol-Instruct-Code-80k-v1` es `cc-by-nc-sa-4.0`); `cc-by-sa-*` exige
   atribución y compartir igual. Verificar antes de sumar cualquier dataset nuevo.
5. No copiar código de repos sin licencia compatible; si se adapta una idea, se
   implementa de nuevo y se cita la fuente en la doc/README.

## 6. Seguridad y secretos

- Nunca imprimir tokens, contraseñas ni credenciales en el chat, scripts o logs.
- Configuración por entorno: `MILLM_REPO`, `MILLM_MODEL_DIR`, `MILLM_MODEL_DIRS`,
  `COLAB_EXE`. No hardcodear rutas personales en scripts versionados.
- No debilitar el hardening: `weights_only=True` / `load_pt_without_torch`, allowlist
  AST y subproceso aislado del verificador GRPO, validación de `Origin`/`Host`/
  `Content-Type` de la Web UI, límites de tamaño de `.pt`.
- No commitear, pushear ni abrir PRs sin pedido explícito del usuario.

## 7. Costos de referencia en T4 (para planificar, no para prometer)

- Tokens por paso de pretrain = `batch_size × grad_accum × seq_len` (receta base:
  16 × 4 × 512 = 32.768).
- Velocidad observada de referencia en T4: ~15k tok/s -> ~2 s por paso de 32k tokens.
- Un checkpoint 53M en fp16 pesa ~122 MB; los `.partN` (`--chunk_mb 45`) duplican el
  espacio ocupado.
- Tiempos por receta (orientativos, del proyecto): 05/06 50–75 min; 07 40–60 min; 08
  30–50 min; 09 20–35 min; 10 15–30 min; 11 10–25 min; 12 30–55 min; 13–15 15–25 min
  por corrida; 16 5–15 min; 17 10–20 min; 02 25–50 min.
- Inferencia local CPU (NumPy): evaluar 6 checkpoints × 8 prompts × 160 tokens puede
  llevar varios minutos; usar `--int8` solo si importa la RAM (~92 MB vs ~244 MB
  fp32) y saber que fp32 suele ser más rápido.

## 8. Errores comunes al investigar

| Error | Corrección |
|---|---|
| Citar un flag de memoria o de un blog | Correr `<subcomando> --help` o leer el parser en `millm_studio/` |
| Copiar un dataset sin licencia clara | Verificar licencia explícita y registrarla; si falta, no usar |
| Asumir que `colab exec` acepta `-c` | No: usar `-f script.py` o stdin con pipe |
| Confundir `python -m millm_studio.colab_runner` con un subcomando CLI | Es un módulo de funciones (`exec_streaming`, `download_chunked`, `status`, `stop_session`), sin parser |
| Creer que `merge` en Windows/PC necesita torch | No: `merge_models` tiene fallback NumPy (`merge_checkpoints_numpy`) |
| Prometer mejora de calidad sin evaluar | Medir con `eval --mode local`/`colab` y mostrar el informe |
