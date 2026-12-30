"""Feature store temporal con persistencia de snapshots inmutables (T-24h y T-45m)."""

from pathlib import Path

from features.schemas import HorizonteSnapshot, MatchSnapshot


class TemporalFeatureStore:
    """Almacén de snapshots pre-partido con garantía anti-leakage por cutoff temporal."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def save_snapshot(self, snapshot: MatchSnapshot) -> Path:
        """Persiste un snapshot inmutable para un partido y horizonte."""
        raise NotImplementedError("Pendiente de implementación en Vía B/C.")

    def load_snapshot(self, match_id: str, horizonte: HorizonteSnapshot) -> MatchSnapshot:
        """Carga un snapshot previamente congelado."""
        raise NotImplementedError("Pendiente de implementación en Vía B/C.")
