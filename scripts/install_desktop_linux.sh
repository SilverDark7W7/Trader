#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LAUNCHER="$PROJECT_DIR/scripts/run_trader_linux.sh"
DESKTOP_DIR="${HOME}/.local/share/applications"
DESKTOP_FILE="${DESKTOP_DIR}/trader.desktop"

chmod +x "$LAUNCHER"
mkdir -p "$DESKTOP_DIR"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Trader
Comment=Asistente personal de escritorio (Cripto y Forex)
Exec=${LAUNCHER}
Path=${PROJECT_DIR}
Terminal=false
Categories=Finance;Utility;
EOF

echo "Acceso directo instalado en: ${DESKTOP_FILE}"
