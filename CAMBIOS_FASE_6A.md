# Cierre Fase 6a — Motor de inferencia nativo Rust para GGUF

Fecha: 2026-12-20 · Repo: `C:\Users\valen\Desktop\MiLLM-Studio` · **Sin commit ni push** (no pedidos).

Este documento registra la Fase 6a: `millm` puede cargar un `.gguf` exportado por MiLLM-ES y generar
texto con un motor propio en Rust, sin llama.cpp, Ollama ni Python. Se tocó únicamente `crates/**`
(excepto `crates/millm-studio/web/**`) y este reporte; no se modificaron `millm_studio/**`,
`README.md`, `notebooks/**`, `.agents/**`, `pyproject.toml`, `training_scripts/**`, tests Python,
`web_ui.py`, `tui_dashboard.py`, `crates/millm-studio/web/index.html`, `web/assets/` ni
`C:\Users\valen\Desktop\MiLLM-Web`. No se agregaron dependencias externas: se usaron `memmap2`,
`rand`, `half`, `thiserror` y la dependencia path `millm-tokenizer`.

---

## 1. Arquitectura

```
crates/millm-studio/src/
  gguf.rs          Parser GGUF v3 con mmap (cabecera, metadatos KV tipados, tabla de tensores)
  quant.rs         Dequantizacion F32/F16/Q4_0/Q8_0 + matvec/matmul directo sobre bloques
  sampler.rs       Muestreo (greedy/temperatura/top-p/repeat penalty) + traza X-Ray
  native_engine.rs Config, validacion, tokenizer desde GGUF, forward, KV-cache, generate,
                   NativeGgufBackend y AutoBackend con fallback
  engine.rs        EngineError::UnsupportedGguf + re-export de AutoBackend/NativeGgufBackend
  main.rs          Subcomando `millm generate`; `serve` usa AutoBackend(no preview) por defecto
  lib.rs           Declara gguf, quant, sampler, native_engine
crates/millm-tokenizer/src/lib.rs
                   pretokenize con regex GPT-2 y BpeTokenizer::from_gguf_parts
crates/millm-studio/tests/native_engine.rs
                   Tests de integracion con GGUF v3 sintetico y paridad contra referencia Python
```

Flujo de una generacion:

1. `GgufFile::open` mapea el archivo con `memmap2` y valida magic/version/limites; no copia pesos.
2. `NativeConfig::from_gguf` lee hiperparametros (`llama` dense o `qwen3` dense; GQA; qk_norm;
   RoPE linear/none) y rechaza con `UnsupportedGguf` lo que el motor no soporta (MoE, YaRN,
   tensores desconocidos, etc.) antes de asignar memoria.
3. `NativeModel::from_gguf` valida formas/tipos de cada tensor (`token_embd`, `blk.N.*`, `output_norm`,
   `output.weight` o `token_embd.weight` atado) y arma el tokenizer BPE Byte-Level desde
   `tokenizer.ggml.tokens`/`token_type`/`merges` + `eos_token_id`/`eot_token_id`.
4. `forward_with_cache` procesa el prefill y luego un token por paso con KV-cache incremental:
   RMSNorm, GQA (`n_rep = heads / kv_heads`), QK-Norm opcional, RoPE (con `rope.scaling.type=linear`
   si `rope_freq_base`/factor lo indican), atencion causal, SwiGLU (gate/up/down), lm_head atado o
   separado.
5. `Sampler` aplica repeat penalty sobre ids unicos del contexto, temperatura y top-p, o argmax si
   `temperature <= 0`; opcionalmente devuelve `SampleOutcome` (probabilidad, entropia, top-K) que
   `NativeModel::generate` convierte en `TokenTrace` para X-Ray.
6. `NativeGgufBackend` (`backend_name = "rust-native-gguf"`) mantiene cache de un solo modelo
   (ruta + tamano + mtime; reemplazo secuencial para no retener dos modelos en PCs de 4 GB).

### Politica de fallback (`AutoBackend`)

| Caso | Resultado |
|---|---|
| `preview_only = true` (`serve --preview-only`) | `EchoTestBackend` (`rust-echo-preview`) |
| Extension distinta de `.gguf` (p. ej. `.safetensors`) | `LocalLlamaCliBackend` (comportamiento previo) |
| `.gguf` soportado | `NativeGgufBackend` (`rust-native-gguf`) |
| `.gguf` con `UnsupportedGguf` | `llama-cli` si `llama_cli_bin` esta configurado; si no, Echo (`rust-echo-preview`) |
| `.gguf` con `InvalidGguf` | propaga el error (no oculta archivos corruptos) |
| `.gguf` con `Io(NotFound)` | `self.llama.generate(...)` (que a su vez cae a Echo `rust-preview`) |

`millm serve` sin `--preview-only` usa `AutoBackend::new(false)` (antes usaba `LocalLlamaCliBackend`).

---

## 2. Que se implemento

### `crates/millm-studio/src/gguf.rs` (nuevo)

- Parser GGUF v3 (`GGUF`, version 3, little-endian) sobre mmap.
- Metadatos KV tipados (`GgufValue`: enteros 8/16/32/64 con y sin signo, float32/64, bool, string,
  array de tipos primitivos) con limites defensivos (`MAX_STRING_BYTES`, `MAX_ARRAY_ELEMENTS`,
  `MAX_KV_COUNT`, `MAX_TENSOR_COUNT`, `MAX_DIMS`, `MAX_ARRAY_DEPTH`) para no caer en OOM con
  archivos manipulados.
- `TensorInfo` con dimensiones, tipo GGML, offset relativo a `data_offset`; `tensor_bytes`,
  `tensor_index`, `require`, `get`, `as_u64/as_i64/as_f32/as_str/as_bool`.
- Valida alignment y rangos; si un tensor usa un tipo GGML fuera de F32/F16/Q4_0/Q8_0 devuelve
  `EngineError::UnsupportedGguf` (el llamador puede hacer fallback), mientras que un archivo
  corrupto/truncado devuelve `InvalidGguf`.
- Tests unitarios de cabecera minima en `engine::tests::gguf_minimal_parser_reads_header` (existente)
  y en la suite de integracion.

### `crates/millm-studio/src/quant.rs` (nuevo)

- Tipos soportados: `GGML_TYPE_F32 = 0`, `F16 = 1`, `Q4_0 = 2`, `Q8_0 = 8`.
- `tensor_nbytes`, `row_stride`, `validate_matrix`: replican las formulas del exportador
  (`Q8_0`: bloque 34 bytes / 32 pesos; `Q4_0`: bloque 18 bytes / 32 pesos; F16 2 bytes; F32 4 bytes).
- `dequantize(tipo, bytes, out)` para F32/F16/Q4_0/Q8_0 con dequantizacion on-the-fly y validacion
  de bloques/filas.
- `dot_row(tipo, row, x)`, `matvec` y `matmul` que multiplican directo contra los bloques
  cuantizados (sin materializar la matriz completa en f32); Q4_0/Q8_0 se descomponen por bloque y
  se combinan con `x` por fila.
- Tests unitarios: tamano de bloques vs formulas del exporter, Q8_0 conocido, Q4_0 con orden de
  nibbles, roundtrip F16/F32 + matvec.

### `crates/millm-studio/src/native_engine.rs` (nuevo)

- `NativeConfig` (arquitectura, nombre, file_type, vocab, contexto, embedding, capas, FFN, heads,
  kv heads, head_dim, rms_eps, rope base/factor/contexto original) con validacion de rangos
  (`MAX_VOCAB`, `MAX_CONTEXT`, `MAX_LAYERS`, etc.).
- Restricciones explicitas con `UnsupportedGguf`: arquitectura distinta de `llama`/`qwen3`,
  `expert_count > 0`, tensores MoE (`*_exps`, `ffn_gate_inp`), `rope.dimension_count != head_dim`,
  `attention.value_length != head_dim`, `rope.scaling.type` distinto de `linear`/ausente (p. ej.
  `yarn`).
- `parse_tokenizer`: reconstruye el vocabulario y el tokenizador Byte-Level BPE desde GGUF
  (`tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`, `unk_id`);
  resuelve EOS/EOT si existen `<|eos|>`/`<|end|>`.
- `KvCache` publico (campos privados) con `k_at/v_at`, dimensionado por capa y `max_len`.
- `NativeModel`: `load`, `from_gguf`, `config`, `tokenizer`, `eos_ids`, `encode`, `decode`,
  `new_cache`, `forward_with_cache(ids, start_pos, &mut cache)`, `forward_logits`, `generate`.
- Forward: embeddings, RMSNorm, atencion causal GQA, QK-Norm opcional (qwen3), RoPE con scaling
  linear, MLP SwiGLU, residuales, logits con lm_head atado o separado. Soporta prefill de N tokens
  y decodificacion incremental de 1 token usando el mismo KV-cache.
- `generate`: trunca el prompt conservando los ultimos `context_length - 1` tokens, corta en
  EOS/EOT (sin incluirlos), respeta `context_length` y devuelve `NativeGenOutput { text,
  prompt_tokens, prompt_ids, generated_ids, xray, elapsed_ms, tok_per_sec }`.
- `format_chat_prompt`: replica la plantilla del chat MiLLM-ES (`<|user|>\n...\n<|assistant|>\n`);
  si el prompt ya empieza con `<|` agrega `<|assistant|>\n` si falta.
- `NativeGgufBackend` con cache de un solo modelo y `AutoBackend` con la politica de fallback
  descrita arriba; ambos implementan `InferenceBackend` (`backend_name`, `generate`).

### `crates/millm-studio/src/sampler.rs` (nuevo)

- `SamplingParams { max_tokens, temperature, top_p, repeat_penalty, seed, trace_top_k }`.
- `Sampler::sample(raw_logits, context_ids, include_trace) -> (token_id, Option<SampleOutcome>)`:
  - repeat penalty estilo llama.cpp sobre ids unicos del contexto (`v < 0 ? v * p : v / p`);
  - `temperature <= 0` => argmax determinista (empate: menor indice);
  - `0 < top_p < 1` => ordena descendente (empate por id ascendente), conserva el nucleo acumulado
    hasta `top_p` (siempre al menos el primero) y muestrea sobre la masa renormalizada;
  - RNG `StdRng` (reproducible con `seed`);
  - traza X-Ray: logits penalizados escalados por temperatura (o sin escalar si `temp <= 0`),
    softmax, `prob` del token elegido bajo esa distribucion, entropia de Shannon y top-K con
    `ProbCandidate { token_id, prob }`.
- Tests unitarios: greedy determinista, signo del repeat penalty, top-p nunca muestrea fuera del
  nucleo, seed reproducible con cobertura de candidatos, traza normalizada y ordenada.

### `crates/millm-tokenizer/src/lib.rs`

- `pretokenize` reemplazado por la regex GPT-2 clasica implementada a mano (sin crate `regex`):
  `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, preservando
  todos los bytes del texto original. Esto corrige diferencias con el `tokenizer.json` real
  (contracciones, digitos, espacios multiples/indentacion).
- Nuevo `BpeTokenizer::from_gguf_parts(tokens, token_types, merges_raw)`: arma el tokenizador desde
  los metadatos GGUF; valida los 256 simbolos Byte-Level, los merges (`"a b"` -> par ordenado),
  trata como especiales `token_type == 3` o nombres de `SPECIAL_TOKENS`.
- Tests unitarios nuevos: `pretokenize_follows_gpt2_regex_shapes` y
  `from_gguf_parts_builds_byte_level_tokenizer_with_merges`; se mantienen los tests existentes
  (entrenamiento, encode/decode, roundtrip UTF-8, JSON, etc.).

### `engine.rs`, `main.rs`, `lib.rs`, `Cargo.toml`

- `engine.rs`: variante `EngineError::UnsupportedGguf(String)` y re-export
  `pub use crate::native_engine::{AutoBackend, NativeGgufBackend};`.
- `main.rs`:
  - `serve` sin `--preview-only` usa `AutoBackend::new(false)`.
  - Nuevo subcomando `millm generate --model <gguf> --prompt <texto> [--max-tokens 64]
    [--temperature 0.0] [--top-p 0.9] [--repeat-penalty 1.15] [--seed N] [--xray] [--raw-prompt]`:
    imprime el texto generado por stdout y las estadisticas (y X-Ray si `--xray`) por stderr.
- `lib.rs`: declarados `gguf`, `quant`, `sampler`, `native_engine`.
- `crates/millm-studio/Cargo.toml`: dependencia path `millm-tokenizer = { path = "../millm-tokenizer" }`
  (sin nuevas dependencias externas).

---

## 3. Pruebas

### Tests de integracion (`crates/millm-studio/tests/native_engine.rs`, 7 tests)

Construyen un GGUF v3 sintetico completo con vocabulario Byte-Level BPE real (7 especiales + 256
bytes, vocab 263), modelo F32 tiny (hidden 16, 4 heads, 2 kv heads, head_dim 4, FFN 32, 2 capas,
contexto 64, qk_norm, rope scaling 2.0, lm_head atado) y verifican:

- `f32_forward_matches_python_numpy_reference`: logits (primeros 16), argmax y valor contra una
  referencia independiente en Python/NumPy (`native_ref.py`), para dos prompts.
- `kv_cache_incremental_matches_full_forward_and_greedy_generate`: forward completo vs incremental
  con KV-cache, y generacion greedy `[91, 96, 72, 72, 72, 72, 72, 66]`.
- `quantized_models_match_dequantized_f32_reference`: el mismo modelo con tensores Q8_0, Q4_0 y
  F16 produce los mismos logits/argmax que la version F32 dequantizada.
- `llama_arch_without_qk_norm_and_untied_lm_head_works`.
- `gguf_invalid_errors_are_clear`: magic invalido, version incorrecta, truncado, tensor faltante,
  dimensiones invalidas, tipo Q4_K (12) y arquitecturas/features no soportadas (mixtral/MoE, YaRN)
  devuelven `InvalidGguf` o `UnsupportedGguf` segun corresponda.
- `native_backend_generates_and_auto_backend_fallback_policy`.
- `format_chat_prompt_matches_exporter_template`.

### Conteo final (`cargo test --workspace --offline`)

| Binario/suite | Resultado |
|---|---|
| `millm_studio_core` lib (incluye 4 tests de `quant` y 5 de `sampler`) | 17 passed, 0 failed |
| `millm` bin | 0 passed |
| `tests/native_engine.rs` | 7 passed, 0 failed |
| `tests/security_and_api.rs` | 3 passed, 0 failed |
| `millm_tokenizer` lib | 7 passed, 0 failed |
| `millm_tokenizer` bin | 0 passed |

---

## 4. Checks ejecutados

Desde `C:\Users\valen\Desktop\MiLLM-Studio\crates` (PATH con `$env:USERPROFILE\.cargo\bin`):

- `cargo fmt --all -- --check` → **OK** (sin diffs).
- `cargo clippy --workspace --all-targets --offline -- -D warnings` → **OK** (`Finished dev profile`,
  sin warnings ni errores).
- `cargo test --workspace --offline` → **OK**, todos los tests verdes (ver tabla anterior).
- `cargo build --bin millm --offline` → **OK**.

### Prueba con GGUF real

Archivo: `C:\Users\valen\.gemini\antigravity\scratch\mi-llm-es-v2-chat\millm-es-v2-88m-q8_0.gguf`
(qwen3, 88M, Q8_0, 12 capas, hidden 768, FFN 2048, 12 heads / 2 kv heads, vocab 16384, ctx 1024,
~105 MB, 135 tensores).

Comando:

```
millm.exe generate --model <gguf> --prompt "Hola" --max-tokens 6 --temperature 0 --repeat-penalty 1.0 --xray
```

Resultado (greedy, plantilla de chat):

```
texto: "Hola, ¿en qué puedo"
[rust-native-gguf] arch=qwen3 name=millm-es-v2-88m vocab=16384 ctx=1024 layers=12
  prompt_tokens=6 completion_tokens=6 elapsed_ms=48739 tok_per_sec=0.12
xray token="Hola" prob=0.4710 entropy=1.876 top=["Hola":0.471, "¡":0.443, "¿":0.021, ...]
xray token="," prob=0.7371 ...
...
```

Con una corrida previa de 8 tokens greedy genero `"Hola, ¿en qué puedo ayudarte?"`, texto coherente
en español producido integramente por el motor nativo. El X-Ray muestra tokens decodificados y
probabilidades/entropia por token.

**Rendimiento:** en perfil `dev` por defecto (sin optimizaciones) mide ~0.12–0.14 tok/s, dominado
por el matvec escalar sin optimizar (qwen3 88M Q8_0). `cargo build --release` estaba prohibido para
esta tarea. Se intento medir con optimizaciones sin tocar perfiles (`CARGO_PROFILE_DEV_OPT_LEVEL=2
CARGO_PROFILE_DEV_DEBUG=0 cargo build --bin millm`), pero la compilacion completa del workspace
supero el limite de 10 minutos del comando y se cancelo, asi que **no hay una medicion optimizada
formal todavia**; queda como pendiente para una sesion con mas tiempo o un build release.
Nota: los tests y checks finales se corrieron de nuevo con el perfil `dev` por defecto y pasaron.

---

## 5. Limitaciones y pendientes (honestos)

- **Arquitecturas:** solo modelos densos `llama` y `qwen3`. MoE (`expert_count > 0`, tensores
  `*_exps`, `ffn_gate_inp`) se rechaza con `UnsupportedGguf` y cae al fallback configurado.
- **RoPE:** solo `linear`/ausente. `rope.scaling.type = yarn` (recetas de contexto largo 16k) se
  rechaza con `UnsupportedGguf`; habria que implementar YaRN para soportarlo nativamente.
- **Cuantizaciones:** solo F32, F16, Q4_0 y Q8_0. Q4_K/Q6_K/Q5_K/etc. se rechazan con
  `UnsupportedGguf` (el parser GGUF los detecta por tipo de tensor).
- **Sin GPU/SIMD explicito:** el forward es escalar sobre `Vec<f32>`/bloques cuantizados; el
  rendimiento en debug es bajo (ver arriba). No hay backend Metal/CUDA/Vulkan ni uso de rayon.
- **Sin streaming en el motor nativo:** `generate` es sincronico; `server.rs` arma el SSE sobre la
  respuesta completa como antes. El CLI `generate` imprime al final.
- **KV-cache:** sin context shifting ni ventana deslizante; al llegar a `context_length` se corta la
  generacion. El prompt demasiado largo se trunca por la izquierda a `context_length - 1` tokens.
- **Sampler:** sin top_k/min_p/presence/frequency penalty/penalizacion por repeticion diferenciada
  por tipo; solo repeat penalty sobre ids unicos del contexto, temperatura, top-p y greedy. El
  top-p conserva siempre al menos el token mas probable.
- **Cache de modelos nativos:** un solo modelo a la vez (reemplazo secuencial); no hay cache tipo
  LRU ni carga concurrente de dos GGUF distintos.
- **`AutoBackend`:** un `.gguf` con `InvalidGguf` (corrupto/truncado) devuelve error en lugar de
  caer a `llama-cli`/Echo; un `.gguf` `UnsupportedGguf` usa `llama-cli` solo si
  `llama_cli_bin` esta configurado (por defecto `LocalLlamaCliBackend::default()` autodetecta
  `llama-completion`/`llama-cli`/`llama-cli.exe` en el PATH; si no hay ninguno, cae a Echo).
- **Tokenizador:** `from_gguf_parts` exige los 256 simbolos Byte-Level en el vocabulario; si un
  GGUF no los trae (formatos no Byte-Level) devuelve `InvalidFormat`. Los `merges` con formato
  inesperado tambien. `unk_id` se resuelve con `<|unk|>` o cae a `<|pad|>`. El decode usa
  reemplazo UTF-8 lossy para secuencias parciales (igual que antes).
- **Bug/limitacion fuera de alcance (solo lectura, no editado):** `millm_studio/export_gguf.py`
  no exporta MoE ni YaRN y escribe `original_context_length = max_pos`; mientras no se actualice,
  los GGUF con esas features no seran consumibles por el motor nativo (o por llama.cpp con la
  misma metadata). No se modifico ningun archivo Python.
- `crates/Cargo.lock` figura como archivo no trackeado generado por las compilaciones del
  workspace; no se edito manualmente ni se commiteo.
- No se ejecutaron `git add`, `commit`, `push`, `stash`, `reset` ni `checkout`. Los demas cambios
  presentes en el repo (Fases 4/7, README, etc.) son de otros subagentes y no fueron tocados.
