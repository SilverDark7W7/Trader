---
description: Regla permanente del workspace Trader para artifacts visuales, diagramas, prototipos y vistas previas en HTML reutilizable.
---

# Regla Permanente de Artifacts y Vistas Previas Visuales

Cuando el usuario pida un **"artifact"**, vista previa visual, diagrama, prototipo o herramienta interactiva en este proyecto:

1. **NO crear archivos Markdown (`.md`), `.txt` ni archivos HTML nuevos** por cada petición.
2. **Reutilizar SIEMPRE el mismo par de archivos:**
   - `.artifacts/artifact.html` (plantilla visual interactiva reutilizable).
   - `.artifacts/data.json` (datos dinámicos que renderiza `artifact.html`).
   Si ambos ya existen, modificar únicamente lo necesario (normalmente solo `.artifacts/data.json`).
3. **Respetar el esquema tipado mínimo en `.artifacts/schema.json`:**
   - Actualizar únicamente los campos que cambien en `.artifacts/data.json` en lugar de reescribir HTML/CSS/JS completo, minimizando el consumo de tokens.
4. **Requisitos de `.artifacts/artifact.html`:**
   - Lee `./data.json` dinámicamente, es autocontenido (CSS y JS integrados), en modo oscuro acorde al proyecto Trader, limpio, responsivo, interactivo y sin errores de consola.
5. **Formato de respuesta en el chat:**
   - NO pegar el código largo en el chat.
   - Responder únicamente con un resumen corto de lo actualizado y el enlace o comando para abrir/recargar la vista previa en el navegador (ej. `http://127.0.0.1:8765/artifact.html`).
