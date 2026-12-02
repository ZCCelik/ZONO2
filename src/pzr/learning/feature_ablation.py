import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations
from dataclasses import replace

from pzr.learning.feature_groups import get_features_from_geometry, pool_all_groups, build_input
from pzr.learning.ranker import FeatureSchema, ReducerMetrics, train_reducer_policy
from pzr.rtlola.features import RTL_RANKING_FEATURE_SCHEMA


def build_ablation_inputs(path: Path, atol: float = 1e-12) -> dict[str, pd.DataFrame]:
    feature_tables = get_features_from_geometry(path, atol)
    features = pool_all_groups(feature_tables, feature_tables.pzr_features["sample_id"])
    base = feature_tables.pzr_features.set_index("sample_id")
    model_inputs = {"baseline": build_input(base, features, [])}
    for group in features:
        model_inputs[f"with_{group}"] = build_input(base, features, [group])
    for g1, g2 in combinations(features, 2):
        model_inputs[f"with_{g1}+{g2}"] = build_input(base, features, [g1, g2])
    for left_out in features:
        keep = [g for g in features if g != left_out]
        model_inputs[f"all_excluding_{left_out}"] = build_input(base, features, keep)
    model_inputs["all"] = build_input(base, features, list(features))
    return model_inputs


def train_configuration(dataset, X: pd.DataFrame, seed: int) -> ReducerMetrics:
    """Train once on one input table and return the validation metrics."""
    X = X.loc[list(dataset.sample_ids)]           # same row order as the dataset
    names = tuple(X.columns)
    schema = FeatureSchema("feature-ablation", 1, names, RTL_RANKING_FEATURE_SCHEMA.log1p_features)
    new_dataset = replace(dataset, features=X.to_numpy(dtype=np.float32), feature_names=names)
    _, result = train_reducer_policy(new_dataset, schema, objective="pairwise", seed=seed)
    return result.val_metrics


def run_ablation(dataset, all_inputs: dict[str, pd.DataFrame], seeds: tuple[int, ...]) -> pd.DataFrame:
    """Train every configuration with every seed; one result row per run."""
    rows = []
    for name, X in all_inputs.items():
        for seed in seeds:
            metrics = train_configuration(dataset, X, seed)
            rows.append({
                "configuration": name,
                "num_features": X.shape[1],
                "seed": seed,
                "mean_regret": metrics.mean_chosen_normalized_regret,
                "top1_accuracy": metrics.top1_accuracy,
                "infeasible_count": metrics.infeasible_selection_count,
            })
        print(f"done: {name}")
    return pd.DataFrame(rows)

REPO = Path(__file__).resolve().parents[3]

def main() -> None:
    results = pd.read_csv(str(REPO / "workspace" / "feature_ablation_results.csv"))
    table = results.pivot(index="seed", columns="configuration", values="mean_regret")
    diff = table.sub(table["baseline"], axis=0)

    summary = pd.DataFrame({
        "mean_diff": diff.mean(),
        "std_diff": diff.std(),
        "wins": (diff < 0).sum(),
    }).sort_values("mean_diff")
    print(summary)
    print("difference with baseline median")
    print(diff.median().sort_values())
    print("difference with baseline mean")
    print(diff[["with_size", "with_size+slack"]])


if __name__ == "__main__":
    main()