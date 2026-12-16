"""Common SUMO pedestrian geometry assumptions for every NCHU execution path."""
# Default four-segment walking-area paths can fold sharply at the custom west
# crossing endpoint. Smooth their interpolation without changing sidewalk or
# crossing topology, pedestrian interactions, jam thresholds or vehicle safety.
WALKINGAREA_DETAIL = 20


def pedestrian_options():
    return ["--pedestrian.striping.walkingarea-detail", str(WALKINGAREA_DETAIL)]
