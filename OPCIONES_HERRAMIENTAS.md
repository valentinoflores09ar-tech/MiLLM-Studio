# Comparativa Objetiva de Herramientas LLM (PC de 4 GB + Colab + Modelo Propio)

Esta guía compara herramientas reales del ecosistema LLM abierto y de escritorio frente al escenario concreto del proyecto: **PC con 4 GB de RAM (sin GPU dedicada ni PyTorch local), entrenamiento remoto en Google Colab y creación educativa de LLMs propios 100 % desde cero en español y código**.

---

## 1. Tabla comparativa por categoría

| Herramienta | Liga | ¿Entrena desde 0? | Requisitos mínimos | Licencia | Enfoque y cuándo elegirlo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MiniMind** (`jingyaogong/minimind`) | Entrenamiento minimalista desde cero | Sí (`64M–145M`) | Python + PyTorch + GPU (`>= 4–8 GB` VRAM) | Apache-2.0 | Código PyTorch compacto y fácil de leer para estudiar arquitectura Transformer; su tokenizador original está orientado a chino/inglés. |
| **nanochat** (`karpathy/nanochat`) | Stack educativo completo desde cero | Sí (`~561M` típico) | Nodo multi-GPU (`8× H100` como diseño base) | MIT | Referencia integral (tokenizador en Rust, pretrain, SFT, RL y Web UI limpia) pensada para cómputo cloud de alta capacidad. |
| **modded-nanogpt** (`KellerJordan/modded-nanogpt`) | Investigación de velocidad de pretrain | Sí (`124M+` GPT-2) | Multi-GPU CUDA de gama alta (`H100`) | MIT | Banco de pruebas para acelerar convergencia (`Muon`, `QK-Norm`, `FP8/bf16`); no es un estudio de post-entrenamiento ni chat en español. |
| **LitGPT** (`Lightning-AI/litgpt`) | Framework modular de entrenamiento | Sí (pretrain y fine-tuning) | Python + PyTorch + GPU CUDA (`>= 16–24 GB` según receta) | Apache-2.0 | Framework sólido y extensible con soporte multi-arquitectura; recomendable si escalás a servidores dedicados y equipos con GPU propia. |
| **Unsloth + TRL** | Fine-tuning y RL eficiente | **No** (solo adapta modelos existentes) | GPU CUDA (`>= 6–8 GB` VRAM) + Triton (Linux/WSL) | Apache-2.0 (core) / AGPL-3.0 (Studio/UI) | Acelera SFT, DPO y GRPO sobre pesos abiertos ya preentrenados (Qwen, Llama, Gemma); elegilo cuando quieras calidad práctica afinando un modelo base fuerte. |
| **llama.cpp** | Motor de inferencia C/C++ y GGUF | **No** (inferencia y cuantización) | CPU (`AVX2`/`NEON`) o GPU; desde `~100 MB` RAM en modelos chicos | MIT | Estándar para ejecutar modelos GGUF cuantizados (`Q4_K_M`, `Q8_0`) a máxima velocidad en CPU; complemento natural de `MiLLM-Studio export-gguf`. |
| **Ollama** | Runtime y empaquetado local | **No** (ejecución y `Modelfile`) | CPU o GPU local (`>= 4–8 GB` RAM según tamaño del modelo) | MIT (motor; pesos según cada modelo) | Experiencia simple de CLI/API local compatible con OpenAI usando `Modelfile`; ideal para servir modelos `.gguf` propios o de terceros. |
| **LM Studio** | App de escritorio para usuario final | **No** (solo inferencia local) | Windows/macOS/Linux moderno (`>= 8–16 GB` RAM para modelos útiles) | Propietario (gratis uso personal/laboral, código cerrado) | Interfaz gráfica pulida para descargar y chatear con modelos existentes; elegilo si buscás un asistente listo para usar, no entrenar ni estudiar código. |
| **Jan** | App de escritorio local-first abierta | **No** (solo inferencia local) | PC/Mac/Linux (`>= 8 GB` RAM recomendado para modelos 3B–7B) | Apache-2.0 | Alternativa open-source a ChatGPT con servidor local compatible OpenAI para modelos ya entrenados; elegilo para uso cotidiano offline. |
| **Your-First-LLM-Studio** | Workbench local Apple Silicon | No / Parcial (fine-tuning e inferencia MLX) | Mac con Apple Silicon (`M1/M2/M3/M4`) + MLX | Open source (ver repo GitHub) | Entorno local centrado en macOS/MLX para evaluar, comparar y afinar modelos; no apunta a Windows con 4 GB + Colab. |
| **MiLLM-Studio** | Laboratorio 100 % desde cero (4 GB + Colab) | **Sí** (BPE, pretrain, SFT/LoRA, DPO, GRPO, R1, BTM) | PC `4 GB` RAM (NumPy/GGUF offline) + Google Colab para entrenar | MIT (código) · ver [DATASETS_LICENSES.md](./DATASETS_LICENSES.md) | Pensado para aprender y experimentar todo el ciclo de un LLM propio en español/código sin PyTorch local, exportando a `.safetensors` y `.gguf` (`Ollama`/`llama.cpp`). |

---

## 2. Referencias complementarias: modelos chicos y proyectos en español

Además de las herramientas de entrenamiento e inferencia, conviene ubicar dónde queda un modelo experimental chico entrenado en Colab frente a modelos preentrenados con presupuesto industrial y proyectos abiertos en español:

### A. Modelos chicos ya preentrenados (sub-500M)

- **`SmolLM2-135M`** *(Hugging Face, `Apache-2.0`)*: modelo de ~135M parámetros entrenado sobre billones de tokens curados (principalmente inglés). Sirve como referencia realista del techo de calidad que alcanza ~135M parámetros con cómputo industrial, frente a una corrida educativa de pocas horas en Colab.
- **`MobileLLM`** *(Meta, `FAIR Noncommercial Research License`)*: familia de ~125M–350M+ optimizada para inferencia en dispositivos móviles (arquitectura profunda/delgada, *weight sharing* y GQA). Es una referencia arquitectónica valiosa, aunque su licencia restringe usos comerciales.

### B. Proyectos abiertos de referencia en español

- **`Salamandra`** *(Barcelona Supercomputing Center — BSC, `Apache-2.0`, `2B` / `7B` / `40B`)*: familia abierta entrenada en el supercomputador MareNostrum 5 con foco fuerte en español, lenguas cooficiales y lenguas europeas. Ideal para despliegue o fine-tuning real si contás con GPU o suficiente RAM.
- **`ALIA`** *(iniciativa pública española coordinada por BSC, `Apache-2.0`)*: modelos fundacionales y variantes especializadas abiertas (incluyendo versiones GGUF) orientadas a ecosistemas en español y lenguas cooficiales.
- **`LATAM-GPT`** *(CENIA y socios de América Latina y el Caribe, enfoque abierto / open-access)*: iniciativa regional colaborativa enfocada en representación lingüística y cultural latinoamericana; parte de sus traducciones curadas publicadas en Hugging Face (`latam-gpt/es-ultrachat`, `latam-gpt/es-smoltalk`) se pueden usar en el perfil `--profile v2` de `MiLLM-Studio` (ver [DATASETS_LICENSES.md](./DATASETS_LICENSES.md)).

---

## 3. Medición real offline en PC de 4 GB (rendimiento del motor NumPy)

> **Aclaración explícita:** esta tabla mide exclusivamente el **consumo de RAM y la velocidad de decodificación CPU del motor NumPy puro** (`millm_studio/numpy_engine.py`, sin PyTorch ni `llama.cpp`), **no la calidad ni la inteligencia del modelo**. Para medir calidad real de checkpoints usá `python -m millm_studio eval --golden --val_bin ...`.

Ejecutado localmente sobre un checkpoint nocturno `millm_pro_53m_final_fp16.pt` (`53,508,480` parámetros, `temperature=0.0`, `max_new_tokens=64`, `repetition_penalty=1.15`):

| Modo NumPy Offline | Tiempo de carga | RAM real en uso (`RSS`) | Pico (`Peak`) | Velocidad CPU | Ejemplo de salida observada (`sumar`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fp32`** *(recomendado en 53.5M)* | `3.94 s` | **`238.7 – 244.0 MB`** | `354.9 MB` | **`3.44 – 3.62 tok/s`** | `def sumar(a, b): return a + b` (`#01 '```' 88.2%`, `#02 'python' 99.7%`, `#05 ' sum' 74.0%`) |
| **`int8`** *(mínima RAM)* | `10.57 s` | **`84.7 – 92.1 MB`** | `271.7 MB` | `1.08 – 1.13 tok/s` | `def sumar(a, b): return a + b` (`#01 '```' 87.9%`, `#02 'python' 99.7%`, `#05 ' sum' 74.1%`) |

*(Nota: en modo `temp=0.0` greedy con `repetition_penalty=1.15`, el prompt del bucle del 1 al 5 produjo `for i in range(1, 11): print(i)`; con `temp=0.5` en Colab había acertado `range(1, 6)`. `fp32` es más de 3 veces más rápido que `int8` en CPU NumPy y usa ~244 MB en `53.5M`; para presets `120M–150M` en PCs de 4 GB usá `--int8` o exportá a **GGUF** para correr en **`llama.cpp` / Ollama**).*

---

## 4. Cómo arrancarlo ahora mismo (sin internet ni PyTorch local)

- **Web UI local ([web_ui.py](./millm_studio/web_ui.py)):** doble clic en `start_web_ui.bat` (Windows), `./start_web_ui.sh` (Linux/macOS) o `python -m millm_studio ui`.
- **Chat directo en terminal ([numpy_engine.py](./millm_studio/numpy_engine.py)):** doble clic en `start_chat.bat`, `./start_chat.sh` o `python -m millm_studio chat --mode auto --debug`.
- **Runtime nativo C/C++ (Ollama / `llama.cpp`):** exportá tu checkpoint con `python -m millm_studio export-gguf --ckpt <modelo.safetensors> --tokenizer <tokenizer.json> --out <modelo.gguf> --quant q8_0 --modelfile <ruta_Modelfile>`.
