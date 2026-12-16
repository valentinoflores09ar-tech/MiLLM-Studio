# Comparativa Real de Herramientas LLM (PC de 4 GB + Colab Pro + Modelo Propio)

Cuando preguntaste *"si existe algo mejor pues habrá que ver las opciones y ver cuál sirve para funcionar"*, evalué las 6 herramientas principales de código abierto del ecosistema LLM actual frente a tu situación real: **PC Windows con 4 GB de RAM (sin GPU ni PyTorch local), Google Colab Pro y modelo propio 100 % desde cero en español y código (sin Qwen)**.

---

## 1. Tabla comparativa directa

| Herramienta | ¿Entrena desde 0? | Ventaja principal | Limitación para tu setup actual | Veredicto para vos |
| :--- | :--- | :--- | :--- | :--- |
| **MiniMind** | Sí (64M–145M) | Código PyTorch minimalista muy fácil de leer; exporta pesos | Tokenizador chino/inglés, sin `Muon`, sin `QK-Norm`, sin Branch-Train-Merge ni motor offline sin PyTorch | Superado por tu propio `MiLLM-Studio` |
| **nanochat** *(Andrej Karpathy)* | Sí (~561M) | Stack completo hermoso desde cero: tokenizador Rust, pretrain, SFT, RL e interfaz Web UI | Pensado para un nodo de **8x H100** (~$100 por corrida); en una T4/PC de 4 GB no corre como viene | Adoptamos su **Web UI local + enfoque limpio** dentro de `MiLLM-Studio v1.2` |
| **modded-nanogpt** | Sí (124M GPT-2) | Velocidad récord de pre-entrenamiento (`Muon`, `QK-Norm`, FP8/bf16, schedules modernos) | Script de competencia multi-GPU; no es un estudio conversacional en español | Adoptamos sus ideas ganadoras (**`Muon` + `QK-Norm` + `z-Loss`**) |
| **LitGPT** *(Lightning AI)* | Sí | Framework PyTorch modular muy sólido y ordenado | Más pesado para personalizar en T4 + PC de 4 GB sin instalar dependencias pesadas | Buena opción solo si más adelante escalás a servidores propios |
| **Torchtune** *(PyTorch / Meta)* | Principalmente fine-tuning | Recetas puras en PyTorch (`FSDP2`, `torch.compile`) sin capas mágicas | Orientado a adaptar Llama/modelos grandes existentes en GPU local/cloud | Útil solo cuando quieras afinar modelos ajenos grandes |
| **Unsloth + TRL** | **No** *(solo fine-tuning)* | Kernels Triton rapidísimos: ahorra hasta ~70–80 % de VRAM en SFT/DPO/GRPO | **No entrena modelos desde pesos aleatorios desde cero** | Solo sirve si algún día elegís afinar Qwen/Llama pre-entrenados |
| **`MiLLM-Studio v1.2`** *(tu estudio)* | **Sí (100 % desde cero)** | Tokenizador 16k ES+Código, `Muon+AdamW`, `QK-Norm`, `z-Loss`, `uint16` sin padding, `BTM` (`merge`), `GRPO` 40 tareas, `/pensar`, `/debug`, **motor offline NumPy sin PyTorch + Web UI local estilo nanochat** | Todavía entrena en GPU remota de Colab cuando hay que re-entrenar | **Ganador real** porque resuelve entrenamiento en Colab + ejecución offline en 4 GB de RAM |

---

## 2. Por qué `MiLLM-Studio v1.2` es la mejor opción funcional hoy

Ninguna herramienta externa traía juntas estas tres cosas que necesitabas:
1. **Entrenamiento pesado 100 % en Colab** (descarga segura en partes `<=50 MB` reensambladas sin llenar tus 4 GB de RAM).
2. **Ejecución offline en tu PC de 4 GB SIN instalar PyTorch (~2 GB de descarga):** el nuevo módulo [numpy_engine.py](file:///C:/Users/valen/Desktop/MiLLM-Studio/millm_studio/numpy_engine.py) lee directamente tus archivos `.pt` (con un `RestrictedTorchUnpickler` seguro que bloquea clases peligrosas y solo permite tensores estándar) usando únicamente `numpy` y `tokenizers`, que ya están instalados.
3. **Interfaz web local estilo `nanochat` ([web_ui.py](file:///C:/Users/valen/Desktop/MiLLM-Studio/millm_studio/web_ui.py)):** abre un chat limpio en tu navegador en `http://127.0.0.1:7860` con selector de checkpoint, modo `fp32` / `int8`, panel `<think>` y barras visuales **Top-3 de confianza por token**.

---

## 3. Medición real offline en ESTA PC de 4 GB (sin PyTorch ni Colab)

Ejecutado localmente sobre tu modelo entrenado nocturno `$env:USERPROFILE\mi-llm-pro-53m\millm_pro_53m_final_fp16.pt` (`53,508,480` parámetros, `temperature=0.0`, `max_new_tokens=64`, `repetition_penalty=1.15`):

| Modo NumPy Offline | Tiempo de carga | RAM real en uso (`RSS`) | Pico (`Peak`) | Velocidad CPU | Respuesta real observada (`sumar`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fp32`** *(recomendado)* | `3.94 s` | **`238.7 – 244.0 MB`** | `354.9 MB` | **`3.44 – 3.62 tok/s`** | `def sumar(a, b): return a + b` (`#01 '```' 88.2%`, `#02 'python' 99.7%`, `#05 ' sum' 74.0%`) |
| **`int8`** *(mínima RAM)* | `10.57 s` | **`84.7 – 92.1 MB`** | `271.7 MB` | `1.08 – 1.13 tok/s` | `def sumar(a, b): return a + b` (`#01 '```' 87.9%`, `#02 'python' 99.7%`, `#05 ' sum' 74.1%`) |

*(Nota honesta: en modo `temp=0.0` greedy con `repetition_penalty=1.15`, el prompt del bucle del 1 al 5 produjo `for i in range(1, 11): print(i)`; con `temp=0.5` en Colab había acertado `range(1, 6)`. `fp32` es más de 3 veces más rápido que `int8` y usa apenas ~244 MB, por lo que es el modo por defecto ideal en 4 GB de RAM; usá `--int8` si tenés muchos programas abiertos y querés bajar a ~92 MB).*

---

## 4. Cómo arrancarlo ahora mismo (sin internet ni créditos de Colab)

- **Chat visual en tu navegador (estilo nanochat):** doble clic en `MiLLM-Studio\start_web_ui.bat` (o `python -m millm_studio ui`).
- **Chat directo en terminal (modo automático offline):** doble clic en `MiLLM-Studio\start_chat.bat` (o `python -m millm_studio chat --debug`).
