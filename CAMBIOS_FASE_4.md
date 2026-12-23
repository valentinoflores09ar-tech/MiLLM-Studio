# Cierre Fase 4 — SparseMoE compacto + contexto largo YaRN + KV-cache int8 (GGUF y CPU)

Fecha: 2026-12-19 · Repo: `C:\Users\valen\Desktop\MiLLM-Studio` · **Sin commit ni push** (no pedidos).

Este documento registra el cierre de la Fase 4 (v3.0) para ejecución en PC/CPU y Google Colab
(T4/L4/CPU), con export GGUF e inferencia NumPy/chat. Se tocaron solo archivos permitidos para
esta tarea; no se modificaron `crates/**`, `data_factory.py`, `feedback_datasets.py`, recetas
43–45, `_common.py`, `cli.py`, `web_ui.py`, `tui_dashboard.py`, `README.md`, `notebooks/**`,
`colab_runner.py`, `.agents/**`, `pyproject.toml`, `metrics.py` ni tests ajenos.

---

## 1. Diagnóstico inicial

1. **`original_max_position_embeddings` no existía en `MiLLMConfig`:**
   `numpy_engine.py` ya leía, validaba y aplicaba `cfg["original_max_position_embeddings"]`
   al cálculo YaRN (`_precompute_rope`), pero `model.py` (PyTorch) no tenía el campo: un
   checkpoint v3 con ese valor lo perdía al hacer `filtered = {k: v for k, v in raw_cfg ... if k
   in valid_fields}` en `MiLLM.from_checkpoint` y `precompute_rope` usaba siempre el fallback
   `max(1.0, max_seq_len / scale)`. `train_pretrain.py` tampoco tenía flag para fijarlo.
2. **Export GGUF sin MoE ni YaRN (`export_gguf.py`):**
   - `arch` era siempre `"qwen3"`/`"llama"`; un checkpoint SparseMoE (`num_experts > 0`) se
     exportaba como denso y fallaba o producía tensores/claves incorrectos (faltaban
     `ffn_gate_inp`/`ffn_*_exps` y las claves `expert_*`).
   - `rope.scaling.type` se escribía hardcodeado como `"linear"` aunque `rope_scaling_type`
     fuera `"yarn"`, y `original_context_length` se escribía igual a `max_position_embeddings`
     (sin dividir por el factor ni usar `original_max_position_embeddings`), y faltaban las
     claves YaRN (`yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow`).
3. **Bug de PyTorch CPU-only en `train_pretrain.py`:**
   `with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):` — en PyTorch
   2.5.1 (rueda CPU-only) `autocast.__init__` valida `is_autocast_available("cuda")` antes de
   mirar `enabled`, y lanza `RuntimeError: User specified an unsupported autocast device_type
   'cuda'`. Cualquier `pretrain` en CPU (PC sin GPU o Colab CPU) fallaba en el primer paso.
   El mismo patrón existe en `millm_studio/metrics.py:evaluate_val_torch` (línea 179), que no
   es editable en esta fase: se mitigó desde `train_pretrain.py` sin tocar `metrics.py`.
4. **Recetas 41 y 42 sin `--original_max_position_embeddings`:** no permitían fijar el contexto
   original de YaRN (por ejemplo 1024/2048 para escalar a 16k) y las recetas no propagaban el flag.
5. **Cobertura de tests:** no había tests de GGUF MoE/YaRN, de `original_max_position_embeddings`
   en motor NumPy/checkpoints/KV int8 desde la CLI de recetas, ni del flag nuevo.

Verificado contra `llama.cpp` (master, solo lectura):
`LLM_ARCH_QWEN3MOE` usa router `blk.N.ffn_gate_inp.weight`, expertos apilados
`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`, normalización del top-k por softmax sobre los
seleccionados y SwiGLU (`LLM_FFN_SILU`); `load_arch_hparams` lee `expert_count`,
`expert_used_count`, `expert_feed_forward_length` y `qwen3moe` ya usa RoPE NeoX (coincide con
`rotate_half` de MiLLM). No hay arquitectura MoE en llama.cpp equivalente a MiLLM sin QK-Norm
(`qwen2moe` exige expertos compartidos; `olmoe` exige q/k norms de tamaño `n_embd`), por eso se
rechaza explícitamente exportar MoE con `use_qk_norm=False`.

---

## 2. Qué se implementó

### `millm_studio/export_gguf.py`

- **MoE → `qwen3moe`** (cuando `num_experts > 0`, requiere `use_qk_norm=True`; si no,
  `ValueError` claro antes de escribir el archivo y sin dejar `.gguf`/`.tmp`):
  - `blk.{i}.ffn_gate_inp.weight` = `layers.{i}.mlp.gate.weight` (`[n_expert, hidden]`).
  - Expertos apilados con `np.stack`:
    - `blk.{i}.ffn_gate_exps.weight` y `ffn_up_exps.weight` `[n_expert, n_ff, hidden]` →
      dims GGUF `(hidden, n_ff, n_expert)`.
    - `blk.{i}.ffn_down_exps.weight` `[n_expert, hidden, n_ff]` → dims GGUF `(n_ff, hidden, n_expert)`.
  - Validación de shapes de router y expertos con mensaje de error explícito.
  - Claves KV: `{arch}.expert_count`, `{arch}.expert_used_count`,
    `{arch}.expert_feed_forward_length` (= `intermediate_size`).
  - `num_experts`/`num_experts_per_tok` se validan (bool/enteros, `1 <= top_k <= num_experts`).
  - Fallback de `intermediate_size` también mira `layers.0.mlp.experts.0.gate_proj.weight`.
- **RoPE escalado / YaRN** (si `rope_scaling_factor > 1.0`):
  - `{arch}.rope.scaling.type` = `rope_scaling_type` real (`"linear"` o `"yarn"`, validado).
  - `{arch}.rope.scaling.factor` = `rope_scaling_factor`.
  - `{arch}.rope.scaling.original_context_length` = `original_max_position_embeddings` si es
    entero positivo válido; si no, `max(1, round(max_position_embeddings / factor))` (equivalente
    al fallback de `precompute_rope`).
  - Para `yarn` agrega `yarn_ext_factor=1.0`, `yarn_beta_fast=32.0`, `yarn_beta_slow=1.0` y
    `yarn_attn_factor=0.1*ln(factor)+1.0` (el `mscale` de MiLLM). Verificado en
    `llama-context.cpp`/`llama-model.cpp`: con `ext_factor=1.0` llama.cpp calcula
    `get_mscale(factor, 1.0)` y cancela el re-escalado interno de ggml, con `attn_factor`
    (`hparams.rope_attn_factor`) por defecto `1.0`; el resultado efectivo coincide con MiLLM.
    No se escribe `yarn_log_multiplier` (0 por defecto → usa `get_mscale(factor, 1.0)`).
  - Con `rope_scaling_factor == 1.0` no se emite ninguna clave `rope.scaling.*` (comportamiento
    denso previo intacto; test `test_roadmap_v13` sigue verde).
- Se preservaron los cambios Q4_0 que ya estaban sin commitear en el archivo
  (`_encode_tensor_bytes` Q4_0, `file_type=2`, tests Q4_0 de `test_roadmap_v13`).

### `millm_studio/model.py`

- `MiLLMConfig.original_max_position_embeddings: Optional[int] = None` con validación
  (`int > 0`, sin `bool`, o `None`).
- `MiLLM.__init__` lo pasa a `precompute_rope(..., original_max_position_embeddings=...)`.
- `MiLLM.from_checkpoint(..., original_max_position_embeddings=None)` permite override opcional
  y persiste el valor en `cfg`; los checkpoints viejos sin el campo siguen cargando con `None`
  (mismo fallback de antes).

### `millm_studio/train_pretrain.py`

- `MiLLMConfig` recibe `original_max_position_embeddings` (flag nuevo
  `--original_max_position_embeddings`, int, default `None`, documentado en `--help`); se
  persiste en el checkpoint exportado porque `export_fp16_with_chunks` guarda `asdict(cfg)`.
- **Fix CPU-only:** en CPU se usa `contextlib.nullcontext()` en lugar de
  `torch.amp.autocast("cuda", ..., enabled=False)`; en CUDA sigue igual.
- **Mitigación de `metrics.evaluate_val_torch` sin editar `metrics.py`:** helper
  `_evaluate_val_torch_cpu_safe(evaluate_val_torch, device, *args, **kwargs)` que, solo en CPU,
  intercepta durante la llamada a `torch.amp.autocast("cuda", ...)` (devolviendo `nullcontext`)
  y restaura `torch.amp.autocast` en `finally`. En CUDA llama directo a `evaluate_val_torch`.
  `torch.amp.GradScaler("cuda", enabled=False)` no requiere cambio (seguro en CPU-only).

### Recetas `training_scripts/41_pretrain_moe_compacto_es.py` y `42_contexto_largo_yarn_16k.py`

- Flag `--original_max_position_embeddings` (int, default `None`, validación `> 0` con
  `common.fail`), se agrega a `cmd` del `pretrain` solo si se especificó. No cambian los flags
  existentes ni el comportamiento por defecto en `--dry_run`.

### Tests nuevos (sin PyTorch)

- `tests/test_phase4_gguf_moe_yarn.py`: metadatos YaRN/linear/plano (incluye
  `original_context_length` explícito y fallback), `qwen3moe` con claves `expert_*`, dims
  invertidas y contenido exacto de `ffn_gate_inp`/`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`,
  cuantización `q8_0`/`q4_0` con fallback F16 según última dim, error claro de MoE sin QK-Norm,
  validaciones de `rope_scaling_type`, `original_max_position_embeddings`,
  `num_experts_per_tok` y `rope_scaling_factor`.
- `tests/test_phase4_numpy_yarn_kv_extra.py`: YaRN con `original_max_position_embeddings` en
  `NumPyMiLLM` (comparación contra `_precompute_rope`, checkpoint, `kv_int8=True` con logits
  cercanos a fp32 y cache < 50% bytes, generación determinista), MoE+YaRN+original ctx+KV int8,
  `NumPyChatBackend` (`NUMPY fp32+kv8`), `--dry_run` y validación de recetas 41/42 con el flag
  nuevo, `--help` de `pretrain` con el flag. Incluye tests PyTorch (`model.py` config/override,
  wrapper CPU-safe y smoke real de `pretrain` en CPU con MoE+YaRN+kv) que se ejecutan cuando
  `torch` está instalado y se saltean localmente si no.

### `millm_studio/chat_cli.py`, `numpy_engine.py`

- Sin cambios: `numpy_engine.py` ya soportaba MoE, YaRN, `original_max_position_embeddings` y
  KV-cache int8; `chat_cli.py` ya exponía `NumPyChatBackend`/fallback y el camino remoto de
  Colab ejecuta `autocast('cuda')` solo donde hay CUDA (`m.cuda()`); `from_checkpoint` ahora
  conserva el campo nuevo desde el checkpoint.

---

## 3. Archivos tocados

| Archivo | Estado |
|---|---|
| `millm_studio/export_gguf.py` | modificado (MoE `qwen3moe`, YaRN, validaciones; Q4_0 preexistente preservado) |
| `millm_studio/model.py` | modificado (`original_max_position_embeddings` config/init/from_checkpoint) |
| `millm_studio/train_pretrain.py` | modificado (flag, propagación config, fix autocast CPU, wrapper eval) |
| `training_scripts/41_pretrain_moe_compacto_es.py` | modificado (flag `--original_max_position_embeddings`) |
| `training_scripts/42_contexto_largo_yarn_16k.py` | modificado (flag `--original_max_position_embeddings`) |
| `tests/test_phase4_gguf_moe_yarn.py` | creado |
| `tests/test_phase4_numpy_yarn_kv_extra.py` | creado |
| `CAMBIOS_FASE_4.md` | creado |

No se modificaron tests ajenos ni archivos de otras fases; los cambios sin commitear de otros
agentes en el repo quedaron intactos.

---

## 4. Checks reales ejecutados

Todos desde `C:\Users\valen\Desktop\MiLLM-Studio` con `python -B` (Python 3.12.10, numpy
2.5.3, tokenizers 0.23.2, pytest 9.1.1; **torch no instalado** localmente):

| Comando | Resultado real |
|---|---|
| `python -B -m compileall -q millm_studio tests training_scripts` | RC 0 (sin salida) |
| `python -B -m unittest tests.test_phase4_gguf_moe_yarn tests.test_phase4_numpy_yarn_kv_extra -v` | `Ran 11 tests` → `OK (skipped=2)` (tests nuevos sin torch) |
| `python -B -m unittest tests.test_phase4_moe_yarn tests.test_phase4_gguf_moe_yarn tests.test_phase4_numpy_yarn_kv_extra` | `Ran 18 tests in 7.749s` → `OK (skipped=3)` (3 skip = tests PyTorch por falta de torch) |
| `python -B -m unittest tests.test_phase4_moe_yarn tests.test_phase4_gguf_moe_yarn tests.test_phase4_numpy_yarn_kv_extra tests.test_roadmap_v13 tests.test_phase1_v14 tests.test_numpy_and_ui tests.test_studio` | `Ran 58 tests in 51.960s` → `OK (skipped=4)` |

Detalle de los 18 tests de Fase 4:

- 5 de `test_phase4_gguf_moe_yarn` OK (GGUF denso/YaRN, MoE `qwen3moe`, q8_0/q4_0, rechazo sin
  QK-Norm, validaciones).
- 4 de `test_phase4_numpy_yarn_kv_extra.TestPhase4YarnOriginalCtxAndMoE` OK (YaRN+original ctx+
  KV int8, MoE+YaRN+chat NumPy, recetas 41/42 dry-run, help de `pretrain`).
- 6 de `test_phase4_moe_yarn` OK (matemática YaRN, KV int8, motor NumPy MoE, CLI y recetas).
- 3 skipped (`TestPhase4PyTorchOriginalCtxAndCpuPaths` ×2 y
  `TestPhase4PyTorchParityAndBackward` ×1) por `torch` ausente.

---

## 5. Pendientes honestos

1. **No se pudo validar PyTorch en ejecución local:** `torch` no está instalado en esta PC y no
   se agregó (dependencia prohibida para esta tarea). `model.py` y `train_pretrain.py` solo se
   validaron por compilación (`compileall`) y lectura; el smoke real de `pretrain` CPU con
   MoE+YaRN (`TestPhase4PyTorchOriginalCtxAndCpuPaths`) queda para un entorno con torch
   (Colab o PC con PyTorch ≥ 2.1). No se mockeó torch.
2. **`millm_studio/metrics.py` (no editable):** `evaluate_val_torch` sigue usando
   `torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp)`. En wheels CPU-only
   falla igual que el bug corregido en `train_pretrain.py`. Queda mitigado solo dentro de
   `train_pretrain.py`; otros llamadores (p. ej. `benchmark.py`) en CPU-only seguirían
   expuestos. Fix recomendado cuando se pueda editar `metrics.py`:
   `cm = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else contextlib.nullcontext()`.
3. **`tools/verify_gguf_parity.py` (no editable/no tocado):** asume checkpoint denso
   (`expected_arch = "qwen3" if use_qk_norm else "llama"`); para comparar paridad con GGUF
   `qwen3moe`/YaRN habría que extenderlo (o validar la metadata con `inspect_gguf_header` y
   `llama.cpp`).
4. **`.agents/skills/millm-training-recipes/references/cli-contract.md`:** no se editó en esta
   tarea; si el contrato se regenera/valida, debería incluir `--original_max_position_embeddings`
   en `pretrain`. (En el repo ya había cambios sin commitear en `.agents/**` de otros agentes.)
5. **Documentación (`README.md`, `notebooks/**`):** no editados por prohibición; no mencionan
   `--original_max_position_embeddings` ni el mapeo `qwen3moe`/claves YaRN. Sugerencia:
   documentarlos en README y en la sección de export GGUF.
6. **Validación en `llama.cpp` real:** el mapeo `qwen3moe`/YaRN se verificó contra el código
   fuente de `llama.cpp` (master) y con tests de shapes/dims/claves, pero no se ejecutó
   `llama-cli`/`llama-perplexity` con un `.gguf` exportado en esta PC (no hay binarios ni modelo
   real entrenado); queda pendiente medir paridad numérica real en Colab/PC con llama.cpp.
7. **Fallback F16 con `q8_0`/`q4_0` en MoE:** `_resolve_ggml_type` decide por la última dim
   GGUF; en `ffn_gate_exps`/`ffn_up_exps` es `hidden_size` y en `ffn_down_exps` es `n_expert`.
   Si `hidden_size` o `n_expert` no son múltiplos de 32, esos tensores caen a F16 (documentado
   y cubierto por test); con los tamaños típicos (640/1792/8) son múltiplos de 32.
8. **`original_max_position_embeddings` sin efecto si `rope_scaling_factor == 1.0`:** se valida
   pero no se emite `rope.scaling.*` (igual que el comportamiento denso previo y que
   `precompute_rope`, que solo aplica YaRN cuando `scale > 1`).
