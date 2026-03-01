from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str((Path(__file__).resolve().parent.parent / "src")))

from har.data import prepare_data


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = prepare_data(
        data_dir=root / "data",
        use_predefined_split=True,
        include_total_acc=False,
        merge_stairs=False,
    )

    idx = 0
    window = bundle.x_test_seq[idx]
    label_idx = int(bundle.y_test[idx])
    label_name = bundle.label_map.get(label_idx, str(label_idx))

    df = pd.DataFrame(window, columns=bundle.selected_signals)
    csv_path = out_dir / "sample_window_from_uci.csv"
    df.to_csv(csv_path, index=False)

    meta_path = out_dir / "sample_window_from_uci_label.txt"
    meta_path.write_text(
        f"index={idx}\nlabel_index={label_idx}\nlabel_name={label_name}\n", encoding="utf-8"
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()
