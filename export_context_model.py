"""Export the fitted facies_project CatBoost and its training statistics for Pages."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("facies_project", type=Path)
    project = parser.parse_args().facies_project.resolve()
    sys.path.insert(0, str(project))

    from facies.inference import load_bundle
    from facies.preparation import BASE_FEATURES, FACIES

    bundle = load_bundle(project / "artifacts" / "facies.joblib")
    pipeline = bundle.pipeline
    classes = bundle.model.classes_.tolist()
    if (
        bundle.config.model != "catboost_context"
        or bundle.config.scheme != "facies"
        or classes != list(FACIES)
        or pipeline.normalization != "raw"
        or pipeline.context != "flat"
        or pipeline.scaler is not None
        or pipeline.imputer is None
        or tuple(pipeline.feature_names) != BASE_FEATURES
    ):
        raise ValueError("The bundle does not match the site's nine-facies CatBoost pipeline.")

    with TemporaryDirectory() as directory:
        exported = Path(directory) / "model.json"
        bundle.model.save_model(str(exported), format="json")
        raw = json.loads(exported.read_text())

    scale, bias = raw["scale_and_bias"]
    model = {
        "features": pipeline.feature_names,
        "classes": classes,
        "scale": scale,
        "bias": bias,
        "fillValues": pipeline.imputer.statistics_.tolist(),
        "emptyFeatures": pipeline.empty_features.tolist(),
        "trees": [
            {
                "f": [split["float_feature_index"] for split in tree["splits"] or []],
                "b": [split["border"] for split in tree["splits"] or []],
                "v": tree["leaf_values"],
            }
            for tree in raw["oblivious_trees"]
        ],
    }
    importance = bundle.model.get_feature_importance().reshape(-1, len(BASE_FEATURES)).sum(axis=0)
    report = project / "results" / "final_model_report"
    info = {
        **bundle.metadata(),
        "metrics": pd.read_csv(report / "metrics.csv").iloc[0].to_dict(),
        "confusion_matrix": pd.read_csv(report / "confusion_matrix.csv", index_col=0).values.tolist(),
        "recall": pd.read_csv(report / "metrics_by_facies.csv").set_index("facies")["recall"].to_dict(),
        "feature_importance": dict(zip(BASE_FEATURES, importance.tolist())),
    }

    destination = Path(__file__).resolve().parent / "docs" / "model" / "context"
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in (("model", model), ("info", info)):
        (destination / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
