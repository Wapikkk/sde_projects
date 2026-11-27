import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from testbed.config import DEFAULT_DATA_PATH, DEFAULT_TARGET, PROTOCOLS, ROOT_DIR
from testbed.data import load_csv, prepare_dataset
from testbed.experiment import ExperimentConfig, run_experiment
from testbed.models import REGISTRY


def main() -> None:
    frame = load_csv(DEFAULT_DATA_PATH)
    tables = []
    for deduplicate in (False, True):
        dataset = prepare_dataset(frame, DEFAULT_TARGET, deduplicate=deduplicate)
        for protocol in PROTOCOLS:
            config = ExperimentConfig(model_names=list(REGISTRY), protocol=protocol)
            result = run_experiment(dataset, config)
            table = result.leaderboard().drop(columns="Waktu latih (detik)")
            table.insert(0, "Data uji", len(result.y_test))
            table.insert(0, "Data latih", result.n_train)
            table.insert(0, "Dedup", deduplicate)
            table.insert(0, "Protokol", protocol)
            tables.append(table)

    report = pd.concat(tables, ignore_index=True)
    output = ROOT_DIR / "reports" / "benchmark.csv"
    output.parent.mkdir(exist_ok=True)
    report.to_csv(output, index=False)
    columns = ["Protokol", "Dedup", "Model", "CV Accuracy", "CV F1 (macro)", "Test F1 (macro)"]
    print(report[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
