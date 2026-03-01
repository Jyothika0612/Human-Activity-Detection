from dataclasses import dataclass
from pathlib import Path


@dataclass
class HARConfig:
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    report_dir: Path = Path("reports")

    random_state: int = 42
    test_size: float = 0.2

    use_predefined_split: bool = True
    merge_stairs: bool = False
    include_total_acc: bool = False

    lstm_epochs: int = 30
    lstm_batch_size: int = 64
    lstm_learning_rate: float = 1e-3
    lstm_units: int = 64
    lstm_dropout: float = 0.3

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)
