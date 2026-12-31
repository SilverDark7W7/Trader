# Trader — Copiloto Cuantitativo Local (Cripto & Forex)

Asistente local de análisis técnico, simulación realista (**Paper Trading** con reglas de broker), **Auto-Estudio *Walk-Forward***, **Membrana Adaptativa Explicable en CPU** (Python puro), **Auxiliar Chartista** (10 patrones causales en cuarentena Sombra) y **Diario de Trading**.

> **Seguridad:** Trader es 100% de estudio, alertas y simulación virtual (`Paper`). **Nunca** envía órdenes con dinero real a ningún exchange ni broker.

---

## Requisitos rápidos

- **PC (Linux o Windows):** [Git](https://git-scm.com/) + [`uv`](https://docs.astral.sh/uv/) (descarga Python 3.12 y todas las dependencias automáticamente).
- **Móvil Android (24/7 sin pantalla):** [Termux](https://github.com/termux/termux-app/releases) (gratis, consume ~60 MB de RAM).

---

## 1. Instalación en Linux (Ubuntu / Debian / Arch / etc.)

1. Instala `git` y `uv` (si no los tienes):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   *(Cierra y vuelve a abrir tu terminal para que reconozca `uv`).*

2. Clona el repositorio y arranca la interfaz gráfica:
   ```bash
   git clone https://github.com/SilverDark7W7/Trader.git
   cd Trader
   uv run trader ui
   ```

3. *(Opcional)* Crear acceso directo en tu menú de aplicaciones de Linux:
   ```bash
   bash scripts/install_desktop_linux.sh
   ```

4. **Actualizar a la última versión:**
   ```bash
   cd Trader
   git pull
   ```

---

## 2. Instalación en Windows

### Opción A — Con Git + `uv` *(Recomendada: fácil de actualizar en 2 segundos)*

1. Instala **Git para Windows**: https://git-scm.com/download/win *(Siguiente → Siguiente → Instalar)*.
2. Abre **PowerShell** e instala `uv`:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. **Cierra y vuelve a abrir PowerShell**.
4. Clona el repositorio y abre Trader (la primera vez tarda 1–2 min descargando Python 3.12 y PySide6):
   ```powershell
   git clone https://github.com/SilverDark7W7/Trader.git
   cd Trader
   uv run trader ui
   ```
5. **Acceso directo en el Escritorio (sin ventana negra de CMD):**
   - Abre la carpeta `Trader\scripts\`.
   - Clic derecho sobre **`Trader_Windows.vbs`** → **Enviar a → Escritorio (crear acceso directo)**.
   - Haz doble clic en ese acceso directo cada vez que quieras abrir Trader.
   - Al cerrar con **`X`**, Trader pasa a la **bandeja del sistema** (abajo a la derecha, junto al reloj) y sigue trabajando al 100% en segundo plano. Para cerrar del todo usa **Herramientas → Salir completamente (`Ctrl+Q`)** o clic derecho en el icono de bandeja.
6. **Actualizar en el futuro:**
   ```powershell
   cd Trader
   git pull
   ```

### Opción B — Descargar ejecutable listo desde GitHub Releases *(sin instalar Python ni `uv`)*

1. Entra a la pestaña **Releases** del repositorio en GitHub:
   https://github.com/SilverDark7W7/Trader/releases
2. Abre la última versión (ej. `v1.0.0`) y descarga:
   - **Windows:** `Trader-Windows.zip` → descomprime y haz doble clic en `Trader.exe`.
   - **Linux:** `Trader-Linux.tar.gz` → descomprime y ejecuta `./Trader/Trader`.

*(Nota: los archivos `Source code (zip)` y `Source code (tar.gz)` son solo el código fuente sin compilar; espera ~5 min tras crear un tag a que el workflow de **Actions** termine en verde ✓ para que aparezcan `Trader-Windows.zip` y `Trader-Linux.tar.gz`).*

---

## 3. Instalación en Móvil Android (24/7 sin pantalla vía Termux)

Ideal para aprovechar un teléfono Android viejo como nodo trabajador 24/7 en **Modo Auto (Solo Paper)** + **Auxiliar Chartista**, sin interfaz pesada (~60 MB de RAM).

### Paso 1 — Descargar e instalar Termux *(solo el APK, NO Play Store ni la tienda F-Droid)*
- Abre en el navegador del teléfono: https://github.com/termux/termux-app/releases
  - Baja a **Assets** y descarga el archivo que termina en **`universal.apk`** (`termux-app_v..._universal.apk`).
- *(Alternativa F-Droid directo: https://f-droid.org/en/packages/com.termux/ → baja a **Versions / Paquetes** y toca el enlace pequeño **`Download APK`**, no el botón "Download F-Droid").*
- Instala el `.apk` (permite *"Instalar apps desconocidas"* si Android pregunta).

### Paso 2 — Evitar que Android cierre el proceso al bloquear la pantalla
- Ve a **Ajustes de Android → Aplicaciones → Termux → Batería → Sin restricciones** *(o No optimizar)*.

### Paso 3 — Instalar Trader dentro de Termux
Abre **Termux** y ejecuta:
```bash
pkg update -y && pkg upgrade -y
pkg install -y git
git clone https://github.com/SilverDark7W7/Trader.git
cd Trader
bash scripts/install_android_termux.sh
```
*(Si Termux pregunta alguna confirmación de configuración `default=N`, pulsa **Enter**. Cuando pida permiso de almacenamiento para conectar la carpeta **Descargas**, toca **Permitir**).*

### Paso 4 — Encender el trabajador 24/7
Primero activa el candado para poder bloquear la pantalla del teléfono:
```bash
termux-wake-lock
```
Luego arranca Trader 24/7 (ejemplo en `15m`, `Grupo B`, capital virtual `$100`):
```bash
PYTHONPATH=src python -m trader.main worker --timeframe 15m --pool group_b --balance 100
```
- Cuando veas `[FEED] CONNECTED ... (15m)`, ya puedes bloquear la pantalla del teléfono y dejarlo trabajando.
- Cada **6 horas** (y al detenerlo con `CTRL + C`) guarda automáticamente **`trader_brain_worker_latest.json`** en tu carpeta **Descargas** de Android.
- **Exportar el cerebro en cualquier momento a Descargas:**
  ```bash
  PYTHONPATH=src python -m trader.main brain-export
  ```
- **Importar un cerebro actualizado enviado desde tu PC:**
  ```bash
  PYTHONPATH=src python -m trader.main brain-import ~/storage/downloads/NOMBRE_DEL_ARCHIVO.json
  ```
- **Actualizar el código en Termux:**
  ```bash
  cd ~/Trader
  git pull
  ```

---

## 4. Cómo repartir y sincronizar varios dispositivos sin duplicar trabajo

Para que tus dispositivos no repitan las mismas operaciones y el aprendizaje se multiplique:

| Dispositivo | Temporalidad | Grupo `AUTO PAR` |
|---|---|---|
| **PC Principal (Linux)** | `15m` | **Grupo A · Líderes** (`BTC, ETH, SOL, BNB`) |
| **Teléfono Android (24/7)** | `15m` | **Grupo B · Altcoins** (`AVAX, ADA, DOGE, XRP`) |
| **PC Secundaria (Windows)** | `1h` (o `30m`) | **Todas las criptos** (8 pares) |

**Para unir el aprendizaje en tu PC principal:**
1. En el dispositivo secundario exporta el archivo **`.json`** (`Configuración → Exportar cerebro (.json)` en PC, o `trader_brain_worker_latest.json` desde **Descargas** en el móvil).
2. En tu PC principal abre **`Configuración → Importar cerebro (.json)`**.
3. Trader deduplica automáticamente por ID y ventana temporal (`±60s`), recalcula la **Membrana Bayesiana** de forma exacta sin inflar estadísticas y nunca modifica tu balance Paper ni tus notas manuales.
4. Luego puedes pulsar **`Exportar cerebro (.json)`** en tu PC principal y pasárselo de vuelta a los otros equipos para que todos mejoren juntos.

---

## 5. Comandos útiles y publicación de Releases en GitHub

```bash
# Abrir interfaz de escritorio
uv run trader ui

# Auto-Estudio Walk-Forward (Playbooks + 10 patrones del Auxiliar Chartista)
uv run trader study --symbol BTCUSDT --timeframe 15m --broker-profile crypto_futures

# Recalibrar pesos Walk-Forward offline
uv run trader train --symbol BTCUSDT --timeframe 15m

# Pruebas y rendimiento
QT_QPA_PLATFORM=offscreen uv run pytest -q
uv run trader bench --candles 20000
uv run trader profile --iterations 5000
```

**Publicar una nueva Release descargable en GitHub (Windows + Linux automáticos):**
```bash
git push origin main
git tag v1.0.1
git push origin v1.0.1
```
El workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) compilará y adjuntará `Trader-Windows.zip` y `Trader-Linux.tar.gz` automáticamente en GitHub Releases.
