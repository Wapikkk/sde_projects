from testbed.config import DEFAULT_DATA_PATH, DEFAULT_TARGET
from testbed.data import load_csv
from testbed.statistics import chi_square_table


def test_chi_square_table():
    table = chi_square_table(load_csv(DEFAULT_DATA_PATH), DEFAULT_TARGET)
    assert len(table) == 7
    assert table.iloc[0]["Fitur"] == "CGPA"
    assert table["Cramer's V"].between(0, 1).all()
