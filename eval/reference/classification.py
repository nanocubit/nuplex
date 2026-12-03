from enum import Enum

class ChannelClass(str, Enum):
    EXERCISED = "EXERCISED"
    RARE = "RARE"
    ABSENT = "ABSENT"
    NOT_MEASURED = "NOT_MEASURED"
    INSUFFICIENT_REFERENCE = "INSUFFICIENT_REFERENCE"

def classify_channel(prevalence: float, mean_active_fraction: float,
                     session_threshold: float = 0.1,
                     window_threshold: float = 0.05,
                     measured: bool = True) -> ChannelClass:
    if not measured:
        return ChannelClass.NOT_MEASURED
    if not (0 <= session_threshold <= 1 and 0 <= window_threshold <= 1):
        raise ValueError("thresholds must be in [0,1]")
    if prevalence != prevalence or mean_active_fraction != mean_active_fraction:
        return ChannelClass.INSUFFICIENT_REFERENCE
    if prevalence < session_threshold:
        return ChannelClass.ABSENT
    return (ChannelClass.EXERCISED if mean_active_fraction >= window_threshold
            else ChannelClass.RARE)
