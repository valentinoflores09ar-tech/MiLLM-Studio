# Roadmap de MiLLM-Studio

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
   - `.gitignore` estricto (excluye `.pt`, `.gguf`, `.part*`, `checkpoints/`, `out/`, etc.), `pyproject.toml`, workflow CI en GitHub Actions y versión `1.3.0`.

---

## Próximos pasos (v1.4+)

- Cuantización GGUF `Q4_K_M` / `Q5_K_M` pura Python/NumPy y benchmarks automatizados con `llama-cli` en CPU.
- Soporte multi-turno nativo en `train_sft.py` y `train_dpo.py` con enmascaramiento por turno.
- Escalamiento de recetas para `88M` y `125M` con contexto `2048+` usando `--init_from`, `--rope_scaling_factor` y `bf16` en L4/A100.
- Recetas dedicadas en `training_scripts/` para perfil `v2`, SFT LoRA, DPO y fusión `dare_ties`.
