# Roadmap de MiLLM-Studio

## v1.4.0 (Fase 1 implementada)

1. **Formato seguro `safetensors` en Python/NumPy puro (`millm_studio/safetensors_io.py`):**
   - Lectura, escritura atómica e inspección de cabecera (`inspect_safetensors_header`, `save_safetensors`, `load_safetensors`, `convert_pt_to_safetensors`) sin PyTorch ni `pickle`, con validación estricta de `dtype`, dimensiones, `data_offsets` y metadata `millm_config` / `tied_lm_head`.
   - Subcomando `python -m millm_studio export-safetensors --ckpt ... --out ... --dtype f16|f32|bf16|keep` y soporte nativo de `.safetensors` en `numpy_engine.py`, `web_ui.py`, `merge_models.py` y `export_gguf.py`.
2. **Métricas reales invariantes al vocabulario (`millm_studio/metrics.py`, `data_pipeline.py`, `train_pretrain.py`):**
   - Cálculo de `val_bpb` (bits por byte UTF-8), `val_ppl` y `val_loss` sin `z-Loss` tanto en NumPy (`evaluate_val_numpy`) como en PyTorch (`evaluate_val_torch`).
   - Split held-out determinístico en `data --val_mb` (default `2.0` MB) generando `val_tokens.bin`, `val_heldout.txt` y `val_meta.json`, más registro estructurado por corrida en `out/metrics.jsonl` (`append_metric_jsonl`).
3. **Evaluación de calidad con rúbrica (`millm_studio/benchmark.py` + `eval/golden_prompts.json`):**
   - Conjunto versionado de **20 prompts fijos** en 4 categorías (`identidad_y_chat`, `codigo_python`, `razonamiento_y_logica`, `conocimiento_es`) evaluado con `python -m millm_studio eval --mode numpy --golden --val_bin ... --val_meta ...`.
   - Verificación objetiva (`keywords`, `python_tests` vía sandbox AST de `train_grpo`, `regex_answer`) y reporte Markdown/JSON (`--out_md`, `--out_json`) integrando `tok/s`, `distinct_2`, `val_bpb`, `val_ppl`, rúbrica y código.
4. **Exportación GGUF ampliada, `Modelfile` y verificación de paridad (`export_gguf.py`, `tools/verify_gguf_parity.py`):**
   - Soporte de entrada `.safetensors` y `.pt`, generación opcional de **`Modelfile`** para Ollama (`--modelfile`) y fragmentación segura (`--chunk_mb`).
   - Script `tools/verify_gguf_parity.py` para contrastar consistencia entre motor NumPy y GGUF/`llama.cpp`, compilado también en CI (`.github/workflows/ci.yml` incluye `tools`).
5. **Notebook autónomo oficial, receta 24 de ablaciones y lanzadores POSIX:**
   - Notebook `notebooks/MiLLM_Studio_Colab.ipynb` como ruta oficial estable para Google Colab (sin depender de `google-colab-cli`).
   - Receta `24` en `training_scripts/` para ablaciones (`AdamW` baseline y comparación de vocabularios).
   - Lanzadores Linux/macOS/WSL con finales LF (`start_chat.sh`, `start_web_ui.sh`) y documentación honesta de capacidades, presets y límites reales en PCs de 4 GB (`README.md`, `OPCIONES_HERRAMIENTAS.md`, `ROADMAP.md`).

---

## v1.3.0 (Implementado)

1. **Fusión avanzada TIES y DARE-TIES (`millm_studio/merge_models.py`):**
   - Métodos `ties` y `dare_ties` en la ruta offline NumPy (`merge_checkpoints_numpy`), la ruta PyTorch (`merge_checkpoints`) y helpers puros (`ties_merge_arrays`, `dare_ties_merge_arrays`).
   - Flags CLI `--density`, `--drop_rate`, `--seed` y `--scales` con validación estricta.
2. **Exportador GGUF v3 puro Python/NumPy (`millm_studio/export_gguf.py` + `millm_studio export-gguf`):**
   - Exportación directa sin PyTorch desde `.pt` + `tokenizer.json` a binario GGUF v3 alineado a 32 bytes con cuantización `f32`, `f16` y `q8_0`.
   - Mapeo `"llama"` (`use_qk_norm=False`) y `"qwen3"` (`use_qk_norm=True` con `attn_q_norm` y `attn_k_norm`), soporte de metadatos `rope.scaling` e inspector `inspect_gguf_header()`.
3. **LoRA liviano y contexto largo RoPE scaling (`millm_studio/lora.py`, `model.py`, `numpy_engine.py`, `train_sft.py`):**
   - `rope_scaling_factor` retrocompatible en `MiLLMConfig`, `precompute_rope` y `_precompute_rope`.
   - `LoRALinear`, `inject_lora`, `merge_lora_weights`, `extract_lora_state_dict`, `save_lora_adapter` y `load_lora_adapter` con imports de PyTorch perezosos.
   - SFT con `--lora_rank` y `--lora_alpha` (congela base, guarda `out/millm_lora_adapter.pt` y fusiona antes de exportar `millm_sft_fp16.pt`).
4. **Pipeline de datos `v2`, `--init_from`, `bf16` y `torch.compile` (`data_pipeline.py`, `train_pretrain.py`, `train_sft.py`, `DATASETS_LICENSES.md`):**
   - `data --profile v2` con `HuggingFaceFW/fineweb-2` (`spa_Latn`), `latam-gpt/es-ultrachat`, `latam-gpt/es-smoltalk`, `OpenAssistant/oasst1` y `oasst2` en español, `mariagrandury/SpanishCasualChat` y anclas casuales.
   - `--init_from`, `--dtype auto|fp16|bf16` (desactivando `GradScaler` en `bf16`) y `--compile`.
5. **Etapa DPO y `upload_chunked` seguro (`millm_studio/train_dpo.py`, `cli.py`, `colab_runner.py`):**
   - Subcomando `python -m millm_studio dpo` con starter set en español y soporte `--data` JSONL.
   - `upload_chunked` en streaming con reintentos, timeout explícito y verificación SHA-256 remota, además de `timeout` seguro en `download_chunked` y `exec_code`.
6. **Empaquetado GitHub limpio (sin modelos):**
   - `.gitignore` estricto (excluye `.pt`, `.gguf`, `.part*`, `checkpoints/`, `out/`, etc.), `pyproject.toml`, workflow CI en GitHub Actions y versión inicial empaquetada.

---

## v2.0 — MiLLM-Studio en Rust (planificado)

Reescritura del runtime local y estudio de escritorio manteniendo Python/PyTorch/Colab para entrenamiento y unificando la experiencia local en un **binario único (`millm.exe` / Linux / macOS)** compilado automáticamente en **GitHub Actions**:

- **Servidor y UI embebida (`axum` + `rust-embed`):** un solo ejecutable sin instalar Python ni dependencias para chatear, inspeccionar y administrar modelos localmente.
- **Motor nativo C/C++ (`llama-cpp-2`):** inferencia GGUF de alto rendimiento en CPU/GPU reemplazando el cuello de `~3.5 tok/s` en NumPy puro.
- **API compatible con OpenAI (`/v1/*`):** endpoints locales `/v1/models`, `/v1/chat/completions` y `/v1/completions` protegidos con **API Keys SHA-256**.
- **Merge BTM en *streaming* (`safetensors` + `memmap2`) en `< 200 MB` de RAM:** fusión tensor-a-tensor mapeada en memoria sin cargar modelos enteros en `fp32`, habilitando fusión multi-rama local de `120M–250M` en PCs de 4 GB.
- **Herramientas visuales de análisis:**
  - **X-Ray Inspector:** exploración interactiva de probabilidades Top-K por token y bloques `<think>`.
  - **Split Compare:** comparación lado a lado entre dos checkpoints o ramas (`base` vs `chat` vs `merged` vs `grpo`) sobre los mismos prompts.
  - **Colab Sync vía `metrics.jsonl`:** seguimiento en vivo y comparativa de curvas (`val_bpb`, `val_ppl`, `loss`) a partir de los logs estructurados exportados desde Colab.
