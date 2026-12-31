#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "=== Instalador Trader Headless 24/7 para Android (Termux) ==="
echo "[1/4] Actualizando paquetes de Termux (Python, pip, numpy precompilado, git, rust)..."
pkg update -y
pkg install -y python python-pip python-numpy git rust clang

echo "[2/4] Activando acceso a carpeta Descargas (acepta el permiso en pantalla si aparece)..."
termux-setup-storage || true

echo "[3/4] Instalando dependencias ligeras del motor (sin PySide6 ni gráficos)..."
pip install websockets pyyaml orjson

echo "[4/4] Activando wake-lock para evitar que Android duerma el proceso..."
termux-wake-lock || true

echo ""
echo "=== ¡Listo! ==="
echo "Para iniciar Trader 24/7 en 15m (Grupo B, sin repetir a tu PC principal):"
echo "  termux-wake-lock"
echo "  PYTHONPATH=src python -m trader.main worker --timeframe 15m --pool group_b --balance 100"
echo ""
echo "Para exportar el cerebro a tu carpeta Descargas (para mandarlo por WhatsApp/correo):"
echo "  PYTHONPATH=src python -m trader.main brain-export"
echo ""
echo "Para importar el cerebro actualizado desde tu PC principal:"
echo "  PYTHONPATH=src python -m trader.main brain-import ~/storage/downloads/trader_brain.json"
