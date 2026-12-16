# `legacy/` — historial no importado por el paquete

Esta carpeta guarda archivos históricos de MiLLM-Studio que **no** forman parte de `millm_studio` ni se importan desde el paquete, el CLI, la Web UI o los tests. Se conservan solo como referencia.

## Contenido

- `millm_core.py` — núcleo antiguo de "MiLLM-ES-Pro" (scripts 40–43 y la fusión). Fue movido aquí desde la raíz del proyecto porque es un archivo muerto con **API antigua** y sin garantías:
  - Los **nombres de capas no coinciden** con `millm_studio/model.py`: este archivo usa `input_layernorm` / `post_attention_layernorm`; la arquitectura actual v1/v2 usa `input_norm` / `post_attn_norm`.
  - Los checkpoints generados con uno no cargan directamente con el otro (`strict=False` reportaría claves faltantes/sobrantes).
  - Puede requerir versiones antiguas de PyTorch u otras dependencias; no se ejecuta en la suite de pruebas.

## Reglas

- **No importar** desde `millm_studio/`, `tests/` ni `training_scripts/`.
- **No es un punto de partida** para modelos nuevos: para el código vigente usá `millm_studio/` (ver `README.md` y `ARCHITECTURE_NOTES.md`).
- Si algún día se decide recuperar algo de aquí, portarlo explícitamente a la API actual y sumar tests antes de usarlo.
