from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.preprocess import asof_join_macro


def test_macro_asof_join_obeys_publication_lag(tmp_path: Path) -> None:
    macro = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "value": [10.0, 20.0],
        }
    )
    macro.to_csv(tmp_path / "TEST.csv", index=False)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "symbol": ["A", "A", "A"],
        }
    )

    joined = asof_join_macro(panel, tmp_path, {"TEST": 1})
    assert pd.isna(joined.loc[0, "macro_test"])
    assert joined.loc[1, "macro_test"] == 10.0
    assert joined.loc[2, "macro_test"] == 20.0
    assert joined.loc[2, "macro_test_age_days"] == 1.0
