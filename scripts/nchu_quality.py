"""Shared simulation acceptance; completion alone must not hide teleports."""
QUALITY_FIELDS = ('collisions', 'vehicle_teleports', 'pedestrian_teleports',
                  'unfinished_vehicles', 'unfinished_pedestrians', 'jammed_pedestrians')


def quality_errors(info):
    return [f'{key}={info.get(key, "missing")}' for key in QUALITY_FIELDS if info.get(key) != 0]
