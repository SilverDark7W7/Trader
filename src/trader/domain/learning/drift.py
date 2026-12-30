"""Detección de Drift comparando expectativa rodante adaptativa vs. motor base (con Modo Sombra)."""

from __future__ import annotations

from collections.abc import Sequence

from trader.domain.learning.models import DriftStatus


def evaluate_drift(
    adaptive_rs: Sequence[float],
    shadow_rs: Sequence[float] = (),
    *,
    window_size: int = 30,
    min_samples: int = 20,
    drift_gap_r: float = 0.15,
) -> DriftStatus:
    """Compara la expectativa en R del filtro adaptativo contra todas las señales del motor base.

    - `adaptive_rs`: resultados en R de las operaciones tomadas (aceptadas) ordenadas cronológicamente.
    - `shadow_rs`: resultados en R de las señales rechazadas (Modo Sombra) resueltas hasta SL/TP.
    - La línea base es la combinación de aceptadas + rechazadas (lo que habría obtenido el motor base).
    """
    win = max(10, int(window_size))
    recent_adapt = [float(r) for r in adaptive_rs[-win:]]
    recent_shadow = [float(r) for r in shadow_rs[-win:]]
    n_adapt = len(recent_adapt)
    n_shadow = len(recent_shadow)

    if n_adapt < min_samples:
        avg_a = sum(recent_adapt) / n_adapt if n_adapt else 0.0
        combined = recent_adapt + recent_shadow
        avg_b = sum(combined) / len(combined) if combined else 0.0
        return DriftStatus(
            state="WARMUP",
            baseline_expectancy_r=round(avg_b, 4),
            adaptive_expectancy_r=round(avg_a, 4),
            window_size=n_adapt,
            reason=(
                f"Recopilando muestra mínima para detectar drift ({n_adapt}/{min_samples} operaciones)."
            ),
            adaptive_trades=n_adapt,
            shadow_trades=n_shadow,
        )

    adaptive_exp = sum(recent_adapt) / n_adapt
    combined = recent_adapt + recent_shadow
    baseline_exp = sum(combined) / len(combined) if combined else adaptive_exp
    shadow_exp = (sum(recent_shadow) / n_shadow) if n_shadow else 0.0

    # Drift crítico: el filtro rinde claramente peor que la base o cayó en expectativa negativa sostenida
    worse_than_base = (n_shadow >= 5 and adaptive_exp < baseline_exp - drift_gap_r) or (
        n_shadow >= 5 and shadow_exp > adaptive_exp + 0.25 and shadow_exp > 0.15
    )
    negative_collapse = adaptive_exp < -0.20

    if worse_than_base or negative_collapse:
        detail = (
            f"El filtro adaptativo ({adaptive_exp:+.2f}R) rinde por debajo de la base "
            f"({baseline_exp:+.2f}R; Sombra {shadow_exp:+.2f}R). Se requiere recalibración."
            if worse_than_base
            else f"Expectativa móvil cayó a {adaptive_exp:+.2f}R en las últimas {n_adapt} ops."
        )
        return DriftStatus(
            state="DRIFT_DETECTED",
            baseline_expectancy_r=round(baseline_exp, 4),
            adaptive_expectancy_r=round(adaptive_exp, 4),
            window_size=n_adapt,
            reason=detail,
            adaptive_trades=n_adapt,
            shadow_trades=n_shadow,
        )

    if adaptive_exp < 0.0 or (n_shadow >= 5 and adaptive_exp < baseline_exp - 0.05):
        return DriftStatus(
            state="WARNING",
            baseline_expectancy_r=round(baseline_exp, 4),
            adaptive_expectancy_r=round(adaptive_exp, 4),
            window_size=n_adapt,
            reason=(
                f"Desempeño ajustado: adaptativo {adaptive_exp:+.2f}R vs. base {baseline_exp:+.2f}R. "
                "Vigilar próximas operaciones."
            ),
            adaptive_trades=n_adapt,
            shadow_trades=n_shadow,
        )

    return DriftStatus(
        state="HEALTHY",
        baseline_expectancy_r=round(baseline_exp, 4),
        adaptive_expectancy_r=round(adaptive_exp, 4),
        window_size=n_adapt,
        reason=(
            f"Membrana saludable: adaptativo {adaptive_exp:+.2f}R vs. base {baseline_exp:+.2f}R "
            f"({n_adapt} aceptadas, {n_shadow} sombra)."
        ),
        adaptive_trades=n_adapt,
        shadow_trades=n_shadow,
    )
