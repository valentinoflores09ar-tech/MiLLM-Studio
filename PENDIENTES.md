# Pendientes — MiLLM-Studio

- **Fecha:** 2026-12-31 (actualizado tras Phase 1B `v2.2.0`: optimizaciones Rust + limpieza temporal)
- **Lo escribió:** DeepSeek V4.1 Flash 1214 (actualizado por Antigravity en Phase 1B)
- **Índice general:** `C:\Users\valen\Desktop\MiLLM-PENDIENTES.md`
- **Pendientes de la web:** `C:\Users\valen\Desktop\MiLLM-Web\PENDIENTES.md`
- **Pendientes del navegador:** `C:\Users\valen\Desktop\MiLLM-browser\HANDOFF.md`

## Git / releases

- [ ] **Working tree sucio sin commit ni push:** decenas de archivos modificados (crates Rust, `README.md`, CI, skills, tests, recetas) sin commitear. Commit + push **solo cuando el usuario lo pida**, con identidad `valen <valentinoflores09ar@gmail.com>`.
- [ ] **Remote de GitHub sin configurar** en el repo local (`valentinoflores09ar-tech/MiLLM-Studio`); el repo público no se actualiza desde hace días.
- [ ] **Release `v2.0.0-alpha.1` sin publicar:** el repo tiene **0 releases**, por eso el botón «Descargar Setup (.exe)» de la web redirige a `/releases` vacío. El workflow `rust-release.yml` está preparado (Windows x64 portable sin AVX2, AVX2, Linux x64 + `SHA256SUMS`); falta tag/release.

## Entrenamiento / datos

- [x] **Preset y receta `300M` (`MiLLM-ES v3 300M`, `303,353,856` params):** creada `training_scripts/47_pipeline_300m_a100_es.py` (WSD cooldown + SFT 1 época + DPO + R1 + Release Gate 30 golden + `.safetensors` + GGUF `q8_0`/`q4_0` + `Modelfile`), `MODO = "300m"` + **Colab Live QR** (`millmbox://import`) agregados a `notebooks/MiLLM_Studio_Colab.ipynb`, y creado `notebooks/MiLLM_Build_All_Colab.ipynb`.
- [ ] **Corrida real en Colab con GPU pendiente:** no hay torch/CUDA local. Falta correr `MODO = "300m"` en A100 40/80 GB (receta `47_pipeline_300m_a100_es.py`) para entrenar `MiLLM-ES v3 300M` y actualizar evidencia/catálogo.
- [ ] Tras tocar flags: `dump_cli_contract.py --check` y `sync_skill.py --check` (verificados OK).

## Web del ejecutable y features

- [x] **Copiloto BYOK (Etapas 1–2) + Pairing 6 dígitos + CORS seguro:** implementado en `crates/millm-studio/src/{secrets,pairing,runs,compute/,copilot/}`, cableado en `/api/copilot/*`, `/api/pairing/*`, `/api/hardware`, origen `https://millm-studio-web.web.app` habilitado, UI embebida actualizada, icono Windows `.ico` vía `build.rs` y tests offline en `tests/copilot_and_pairing.rs`.
- [x] **Phase 1B `v2.2.0` (motor nativo Rust + Trainer Hub):** bump a `2.2.0` en `crates/millm-studio/Cargo.toml`, `rayon = "1.10"` para `matvec` paralelo (`rows >= 256`, tope `MILLM_THREADS` / `min(cores, 2)` en PCs `<= 2` núcleos o `<= 4 GB` / tope `4` por defecto), despacho runtime AVX2+FMA con fallback 4x-unrolled SSE2/scalar para CPUs sin AVX2 (Celeron J3060), `KvCache` dinámico por chunks de `128` posiciones con cuantización simétrica `i8` + escala `f16` por cabeza (~4x menos RAM) y caché TTL de `30 s` en `trainer_hub` (`build_trainer_overview_async`). Pendiente correr `cargo fmt/clippy/test` en CI (`rust-release.yml`) o `notebooks/MiLLM_Build_All_Colab.ipynb` (`cargo` no está instalado localmente).
- [ ] **Dos webs separadas:** `crates/millm-studio/web/` (UI embebida del `.exe`) y `MiLLM-Web` (`https://millm-studio-web.web.app`). Decidir si se unifica visualmente más adelante.
- [ ] **Etapa 3 — Drive OAuth PKCE & `.exe` en vivo con Firebase:** el binario Rust todavía no usa Firebase Auth ni Firestore ni Drive OAuth PKCE. Nunca subir API keys (`millm_sk_*`), claves de proveedores ni modelos/GGUF/checkpoints.

## Limpieza

- [x] **Temporales de smoke borrados:** `tmp_smoke_factory/` y `tmp_smoke_feedback/` eliminados (ya estaban ignorados por `tmp_smoke_*/` en `.gitignore`).
- [ ] **Otros temporales en la raíz:** `Gemini_Generated_Image_*.jpeg`, `motivacion.txt`. Decidir si se borran o se mueven a `docs/`/`.gitignore`.
- [ ] **Ícono/logo:** en `MiLLM-Studio\assets\` están los originales del logo (`logo-icon.png`, `logo.jpg`) que usa MiLLM-Web; no tocarlos sin avisar (son la copia de respaldo del logo viejo).

## Prioridad sugerida

1. Publicar el release `v2.0.0-alpha.1` (desbloquea el botón `.exe` de la web).
2. Commit/push cuando el usuario lo pida.
3. Corrida real en Colab (GPU) para actualizar evidencia/modelos.
4. Etapa 2: `.exe` ↔ Firestore.
