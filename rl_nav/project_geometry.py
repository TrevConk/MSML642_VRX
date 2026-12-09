"""Project course geometry in the Sydney Regatta world frame."""

import math
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


PROJECT_WORLD = Path(__file__).resolve().parent / "worlds/sydney_regatta_rl.sdf"


@lru_cache(maxsize=1)
def project_origin():
    coordinates = ET.parse(PROJECT_WORLD).find(".//spherical_coordinates")
    return float(coordinates.findtext("latitude_deg")), float(coordinates.findtext("longitude_deg"))


def project_gps(east, north):
    lat, lon = project_origin()
    radius = 6378137.0
    return (lat + math.degrees(north / radius),
            lon + math.degrees(east / (radius * math.cos(math.radians(lat)))))


def wayfinding_route(rng, start_pose, leg_range, count=3):
    """Sample northbound legs inside a conservative project corridor."""
    # Multi-leg turns need clearance east of the terrain contact near x=-577.
    west_bound = -560 if count > 1 else -580
    for _ in range(128):
        route = []
        east = north = 0.0
        for _ in range(count):
            length = rng.uniform(*leg_range)
            bearing = rng.uniform(math.radians(25), math.radians(155))
            east += length * math.cos(bearing)
            north += length * math.sin(bearing)
            route.append((east, north))
        if all(west_bound <= start_pose[0] + x <= -440 and 169 <= start_pose[1] + y <= 259 for x, y in route):
            return route
    raise RuntimeError("Could not sample a project Wayfinding route inside the corridor")


def seeded_wayfinding_route(seed, start_pose, leg_range, count=3):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    return wayfinding_route(rng, start_pose, leg_range, count)
