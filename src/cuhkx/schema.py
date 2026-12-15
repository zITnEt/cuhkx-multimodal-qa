"""Feature layout used by the multimodal decoder."""

from .clip_graph import MULTI_COMBINATIONS as MULTI_COMBINATIONS
from .clip_graph import SEQUENCE_PERMUTATIONS as SEQUENCE_PERMUTATIONS

SINGLE_CHOICE_CATEGORIES = frozenset({"single", "emotion", "combination", "object_interaction"})
IMU_DEVICE_ORDER = ("WTC", "WTLA", "WTRA", "WTLL", "WTRL")
IMU_ENCODER = "original_limu_bert_uci_orientation_temperature_height_v2"
EMBED_DIM = 72
DEVICES = len(IMU_DEVICE_ORDER)
AUX_CHANNELS = (
    "mag_x",
    "mag_y",
    "mag_z",
    "angle_x",
    "angle_y",
    "angle_z",
    "q0",
    "q1",
    "q2",
    "q3",
    "temperature",
    "height",
)
AUX_DIM = len(AUX_CHANNELS)
DEVICE_DIM = EMBED_DIM + AUX_DIM * 2  # 12 values and 12 availability fields
QUALITY_START = DEVICES * DEVICE_DIM
PACKED_DIM = QUALITY_START + DEVICES * 2
