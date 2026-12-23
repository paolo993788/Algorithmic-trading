"""Set-up shared by the tests: charts are drawn without a screen and closed after each test."""

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    with plt.rc_context():
        yield
    plt.close("all")
