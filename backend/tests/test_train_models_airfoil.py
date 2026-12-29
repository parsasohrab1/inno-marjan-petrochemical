"""Regression coverage for NumPy 2.x and offline airfoil proxy data."""
import pandas as pd
import pytest

from mrto.train_models import _mix_into_burner


@pytest.mark.parametrize(
    "pressure, expected",
    [
        ([100., 110., 130., 140.], [0, 0, 1, 1]),
        ([120., 120., 120., 120.], [0, 0, 0, 1]),
    ],
)
def test_airfoil_present_normalizes_pressure(pressure, expected):
    synthetic = pd.DataFrame({
        "burner_id": ["B0"], "intensity": [0.9], "fuel_flow_nm3h": [200.],
        "angle_deg": [0.], "age_h": [100.], "avg_tube_t_c": [850.],
        "label_inefficient": [0],
    })
    proxy = pd.DataFrame({
        "sound_pressure": pressure,
        "intensity": [0.7, 0.9, 0.7, 0.45],
        "avg_tube_t_c": [800., 850., 900., 950.],
    })
    result = _mix_into_burner(synthetic, proxy)
    pd.testing.assert_frame_equal(result.iloc[:1].reset_index(drop=True), synthetic)
    assert result.iloc[1:]["label_inefficient"].tolist() == expected
    assert result.iloc[1:]["burner_id"].tolist() == [
        "REAL-B000", "REAL-B001", "REAL-B002", "REAL-B003"
    ]
    assert result.iloc[1:]["avg_tube_t_c"].tolist() == proxy["avg_tube_t_c"].tolist()
