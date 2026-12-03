from dataclasses import dataclass
@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 17
    batch_size: int = 8
    learning_rate: float = 1e-4
