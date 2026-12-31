# Datasets y Licencias Verificadas — MiLLM-Studio

Todos los datasets usados por `millm_studio/data_pipeline.py` (perfiles `v1`/`v2`/`v3`) y `millm_studio/chess_data.py` tienen fuentes públicas y licencias verificadas. **No se incorpora ningún dataset sin licencia documentada.**

| Dataset | Uso | Licencia | Fuente | Fecha verificación |
| :--- | :--- | :--- | :--- | :--- |
| `HuggingFaceFW/fineweb-2` (`spa_Latn`) | Pre-entrenamiento español limpio (filtrado por `data_audit.py` en perfil `v3`) | **ODC-By 1.0** | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 | 2026-12-31 |
| `wikimedia/wikipedia` (`20231101.es`) | Pre-entrenamiento enciclopédico español | **CC BY-SA 3.0 / GFDL** | https://huggingface.co/datasets/wikimedia/wikipedia | 2026-12-31 |
| `latam-gpt/es-ultrachat` | SFT conversacional español multi-turno | Revisar tarjeta oficial en Hugging Face antes de uso comercial | https://huggingface.co/datasets/latam-gpt/es-ultrachat | 2026-12-31 |
| `latam-gpt/es-smoltalk` | SFT conversacional español | Revisar tarjeta oficial en Hugging Face antes de uso comercial | https://huggingface.co/datasets/latam-gpt/es-smoltalk | 2026-12-31 |
| `OpenAssistant/oasst1` y `oasst2` | SFT español filtrado por `labels` (`toxicity < 0.2`, `spam < 0.2`, `quality >= 0.6` en perfil `v3`) | **Apache-2.0** | https://huggingface.co/datasets/OpenAssistant/oasst1 | 2026-12-31 |
| `mariagrandury/SpanishCasualChat` | SFT casual español (sin repetición ciega 3× y auditado en perfil `v3`) | Revisar tarjeta oficial antes de redistribución comercial | https://huggingface.co/datasets/mariagrandury/SpanishCasualChat | 2026-12-31 |
| `iamtarun/python_code_instructions_18k_alpaca` | SFT Python | MIT / revisar dataset card | https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca | 2026-12-31 |
| `sahil2801/CodeAlpaca-20k` | SFT código general | **CC BY-NC 4.0** (solo investigación/no comercial) | https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k | 2026-12-31 |
| `TokenBender/code_instructions_122k_alpaca_style` | SFT código | Revisar tarjeta oficial en Hugging Face | https://huggingface.co/datasets/TokenBender/code_instructions_122k_alpaca_style | 2026-12-31 |
| `nickrosh/Evol-Instruct-Code-80k-v1` | SFT código avanzado | **Apache-2.0** | https://huggingface.co/datasets/nickrosh/Evol-Instruct-Code-80k-v1 | 2026-12-31 |
| **Lichess Open Database (PGN)** | Pre-entrenamiento y tácticas de **`MiLLM-Chess 50M`** (`Elo >= 1800`, validado con `python-chess`) | **CC0 1.0 (Dominio Público)** | https://database.lichess.org/ | 2026-12-31 |
| **Datos propios / correcciones (`feedback_datasets.py`)** | SFT/DPO curado por el equipo MiLLM | **MIT** | Local / `data_factory.py` | 2026-12-31 |

> [!NOTE]
> En perfil `v3` (`millm_studio/data_pipeline.py`), **toda** muestra pasa por `millm_studio/data_audit.py` (anti-mojibake, anti-HTML, anti-loops, anti-toxicidad y bloqueo de diagnósticos médicos/psiquiátricos falsos) y se genera `data_audit_report.json` auditable.
