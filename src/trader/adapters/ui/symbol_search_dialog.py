"""Vista emergente de búsqueda de activos (Cripto, Forex y Favoritos) estilo TradingView."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from trader.adapters.feeds.catalog import (
    AssetInfo,
    resolve_custom_symbol,
    search_assets,
)
from trader.adapters.ui.chart_widget import format_price_label
from trader.adapters.ui.icons import app_icon, app_pixmap
from trader.adapters.ui.theme import ACCENT_CYAN, APP_QSS, COLOR_AMBER, TEXT_MUTED, TEXT_PRIMARY
from trader.domain.models import MarketType


class SymbolSearchDialog(QDialog):
    """Ventana emergente limpia para buscar y cambiar de activo sin ocupar el panel en vivo."""

    asset_selected = Signal(object)

    def __init__(
        self,
        catalog: Sequence[AssetInfo],
        favorites: Sequence[tuple[str, str]],
        prices: Mapping[str, float] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Buscar activo")
        self.setModal(True)
        self.resize(520, 560)
        self.setStyleSheet(APP_QSS)

        self._catalog: list[AssetInfo] = list(catalog)
        self._favorites: list[tuple[str, str]] = [(s.upper(), m.lower()) for s, m in favorites]
        self._prices: dict[str, float] = dict(prices or {})
        self._market_filter: MarketType | None = None
        self._only_favorites: bool = False
        self._displayed_assets: list[AssetInfo] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        # Cabecera
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(app_pixmap("search", ACCENT_CYAN, 20))
        title = QLabel("Buscar activo (Cripto y Forex)")
        title.setObjectName("Title")
        self._lbl_count = QLabel("")
        self._lbl_count.setObjectName("Muted")
        hdr_row.addWidget(icon_lbl)
        hdr_row.addWidget(title)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self._lbl_count)
        layout.addLayout(hdr_row)

        # Campo de búsqueda
        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("Escribe símbolo o nombre: BTC, SOL, EURUSD, Oro, Plata...")
        self._search_input.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #38bdf8; "
            "border-radius: 8px; padding: 9px 12px; font-size: 14px;"
        )
        self._search_input.textChanged.connect(self._rebuild_list)
        self._search_input.returnPressed.connect(self._select_first_or_custom)
        layout.addWidget(self._search_input)

        # Filtros rápidos con iconos vectoriales
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._btn_all = QPushButton("Todos")
        self._btn_all.setIcon(app_icon("all", TEXT_PRIMARY))
        self._btn_crypto = QPushButton("Cripto")
        self._btn_crypto.setIcon(app_icon("crypto", COLOR_AMBER))
        self._btn_forex = QPushButton("Forex")
        self._btn_forex.setIcon(app_icon("forex", ACCENT_CYAN))
        self._btn_favs = QPushButton("Favoritos")
        self._btn_favs.setIcon(app_icon("star_filled", COLOR_AMBER))
        for btn in (self._btn_all, self._btn_crypto, self._btn_forex, self._btn_favs):
            btn.setCheckable(True)
        self._btn_all.setChecked(True)
        self._btn_all.clicked.connect(lambda: self._set_filter(None, only_favs=False))
        self._btn_crypto.clicked.connect(lambda: self._set_filter(MarketType.CRYPTO, only_favs=False))
        self._btn_forex.clicked.connect(lambda: self._set_filter(MarketType.FOREX, only_favs=False))
        self._btn_favs.clicked.connect(lambda: self._set_filter(None, only_favs=True))
        filter_row.addWidget(self._btn_all)
        filter_row.addWidget(self._btn_crypto)
        filter_row.addWidget(self._btn_forex)
        filter_row.addWidget(self._btn_favs)
        filter_row.addStretch(1)
        layout.addLayout(filter_row)

        # Lista de resultados
        self._list_widget = QListWidget()
        self._list_widget.itemClicked.connect(self._on_item_clicked)
        self._list_widget.itemActivated.connect(self._on_item_clicked)
        layout.addWidget(self._list_widget, 1)

        # Pie informativo
        foot_row = QHBoxLayout()
        hint = QLabel("Clic o Enter para abrir el gráfico · Esc para cerrar")
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        btn_close = QPushButton("Cerrar")
        btn_close.setIcon(app_icon("close", TEXT_MUTED))
        btn_close.clicked.connect(self.reject)
        foot_row.addWidget(hint)
        foot_row.addStretch(1)
        foot_row.addWidget(btn_close)
        layout.addLayout(foot_row)

        self._update_count_label()
        self._rebuild_list()

    def set_data(
        self,
        catalog: Sequence[AssetInfo],
        favorites: Sequence[tuple[str, str]],
        prices: Mapping[str, float],
    ) -> None:
        self._catalog = list(catalog)
        self._favorites = [(s.upper(), m.lower()) for s, m in favorites]
        self._prices = dict(prices)
        self._update_count_label()
        self._rebuild_list()

    def prepare_open(self, initial_query: str = "") -> None:
        self._search_input.setText(initial_query)
        self._rebuild_list()
        self._search_input.setFocus()
        self._search_input.selectAll()

    def _update_count_label(self) -> None:
        self._lbl_count.setText(f"{len(self._catalog)} pares disponibles")

    def _is_favorite(self, symbol: str) -> bool:
        sym = symbol.upper()
        return any(s == sym for s, _ in self._favorites)

    def _set_filter(self, market_filter: MarketType | None, *, only_favs: bool) -> None:
        self._market_filter = market_filter
        self._only_favorites = only_favs
        self._btn_all.setChecked(market_filter is None and not only_favs)
        self._btn_crypto.setChecked(market_filter is MarketType.CRYPTO and not only_favs)
        self._btn_forex.setChecked(market_filter is MarketType.FOREX and not only_favs)
        self._btn_favs.setChecked(only_favs)
        self._rebuild_list()

    def _rebuild_list(self) -> None:
        query = self._search_input.text().strip()
        by_sym = {a.symbol: a for a in self._catalog}

        if self._only_favorites:
            fav_assets: list[AssetInfo] = []
            for sym, mkt in self._favorites:
                info = by_sym.get(sym) or AssetInfo(sym, MarketType(mkt), sym)
                fav_assets.append(info)
            matches = search_assets(fav_assets, query, market_filter=None, limit=80)
            self._displayed_assets = matches
        elif not query:
            matches = search_assets(self._catalog, "", market_filter=self._market_filter, limit=80)
            ordered: list[AssetInfo] = []
            seen: set[str] = set()
            for sym, mkt in self._favorites:
                info = by_sym.get(sym) or AssetInfo(sym, MarketType(mkt), sym)
                if self._market_filter is not None and info.market is not self._market_filter:
                    continue
                ordered.append(info)
                seen.add(sym)
            for asset in matches:
                if asset.symbol not in seen:
                    ordered.append(asset)
                    seen.add(asset.symbol)
            self._displayed_assets = ordered[:80]
        else:
            self._displayed_assets = search_assets(
                self._catalog, query, market_filter=self._market_filter, limit=80
            )

        self._list_widget.clear()
        for asset in self._displayed_assets:
            is_fav = self._is_favorite(asset.symbol)
            mkt_tag = "CRIPTO" if asset.market is MarketType.CRYPTO else "FOREX"
            price = self._prices.get(asset.symbol)
            p_txt = f"  ·  {format_price_label(price)}" if price is not None else ""
            item = QListWidgetItem(f"{asset.symbol}{p_txt}   [{mkt_tag}]\n{asset.display_name}")
            if is_fav:
                item.setIcon(app_icon("star_filled", COLOR_AMBER))
            elif asset.market is MarketType.CRYPTO:
                item.setIcon(app_icon("crypto", TEXT_MUTED))
            else:
                item.setIcon(app_icon("forex", ACCENT_CYAN))
            item.setData(Qt.ItemDataRole.UserRole, asset)
            self._list_widget.addItem(item)

        if self._list_widget.count() == 0 and query:
            empty_item = QListWidgetItem(
                f"Sin coincidencia exacta. Pulsa Enter para intentar cargar '{query.upper()}'."
            )
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._list_widget.addItem(empty_item)
        elif self._list_widget.count() > 0:
            self._list_widget.setCurrentRow(0)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, AssetInfo):
            self.asset_selected.emit(data)
            self.accept()

    def _select_first_or_custom(self) -> None:
        if self._displayed_assets:
            chosen = self._displayed_assets[0]
        else:
            raw = self._search_input.text().strip()
            if not raw:
                return
            chosen = resolve_custom_symbol(raw, self._catalog, preferred_market=self._market_filter)
        if chosen is not None:
            self.asset_selected.emit(chosen)
            self.accept()
