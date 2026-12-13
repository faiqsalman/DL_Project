"""Constants shared by every module (classes, condition groups, IoU thresholds)."""
import numpy as np

CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
NC = len(CLASSES)
# The 2018 BDD label release used shorter names; the Detection 2020 release uses the names above.
CAT_ALIAS = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}

# One condition group per image (see assign_group).
GROUPS = ["clear", "rainy", "foggy", "night", "other"]

# COCO-style evaluation thresholds: mAP@[0.50:0.95].
IOU_THRS = np.linspace(0.5, 0.95, 10)
NT = len(IOU_THRS)


def assign_group(weather, timeofday, clear_daytime_only=False):
    """Proposal rule: Night wins; otherwise Clear / Rainy / Foggy by weather;
    everything else (overcast, snowy, partly cloudy, undefined) is Other.

    clear_daytime_only=True moves clear dawn/dusk images from Clear to Other,
    so that "Clear" means clear *daytime* (Hypothesis 1 wording).
    """
    weather = str(weather or "undefined").lower()
    tod = str(timeofday or "undefined").lower()
    if tod == "night":
        return "night"
    if weather == "foggy":
        return "foggy"
    if weather == "rainy":
        return "rainy"
    if weather == "clear":
        if clear_daytime_only and tod != "daytime":
            return "other"
        return "clear"
    return "other"
