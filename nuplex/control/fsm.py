from dataclasses import dataclass
@dataclass(frozen=True)
class Transition:
    source: str
    event: str
    target: str
    tau_code: int | None = None

class FSMContractError(ValueError):
    pass
