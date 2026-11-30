from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pzr.learning.geometry import (load_geometry)
from pzr.rtlola.features import RTL_RANKING_FEATURE_NAMES
from pzr.learning.zonotope_features import COORDINATE_FEATURE_NAMES, GENERATOR_FEATURE_NAMES, get_coordinate_features, get_generator_features

GENERATOR_GROUPS = {
    "size":     ("l1_norm", "l2_norm", "inf_norm", "relative_l2_norm"),
    "shape":    ("girard_score", "off_axis_fraction", "is_axis_aligned", "row_support_fraction"),
    "coupling": ("max_abs_cosine",),
}
COORDINATE_GROUPS = {
    "width": ("dynamic_radius", "total_radius", "width_share", "max_coefficient_share"),
    "slack": ("slack_fraction",),
}

@dataclass(frozen=True)
class FeatureTables:
    samples: pd.DataFrame
    generators: pd.DataFrame
    coordinates: pd.DataFrame


def get_features_from_geometry(path: Path, atol: float = 1e-12) -> FeatureTables:
    geo_data, sample, manifest = load_geometry(path)
    generator_tables = {}
    coordinate_tables = {}
    for g in geo_data.samples:
        gen_features = get_generator_features(g.dynamic, atol=atol)
        coordinate_features = get_coordinate_features(g.dynamic, g.total, atol=atol)
        generator_tables[g.sample_id] = pd.DataFrame(gen_features, columns=GENERATOR_FEATURE_NAMES)
        coordinate_tables[g.sample_id] = pd.DataFrame(coordinate_features, columns=COORDINATE_FEATURE_NAMES)
    pzr_features = pd.DataFrame(geo_data.features, columns=list(RTL_RANKING_FEATURE_NAMES))
    pzr_features.insert(0, "sample_id", [g.sample_id for g in geo_data.samples])
    return FeatureTables(pzr_features,
                         pd.concat(generator_tables, names=["sample_id", "generator"]),
                         pd.concat(coordinate_tables, names=["sample_id", "coordinate"]))