"""FR3 v12A mount dimensions. SI units, with q measured per finger."""
MODEL = 'v12a'
DYNAMIC_SCENE = f'fr3_{MODEL}_dynamic.xml'
# The outer film sits 15.1 mm from a mounting plane 9.4 mm behind q.
JAW_ZERO_M = .0151 - .0094
CABLE_START_M = JAW_ZERO_M + .0025 + .00032
CABLE_LIMITS_M = (JAW_ZERO_M + .0006, JAW_ZERO_M + .0042)


def check_snapshot(snapshot):
    if str(snapshot.get('fr3_mount', '')) != MODEL:
        raise ValueError(f'FR3 {MODEL} requires a matching mount snapshot. Start a fresh run.')
