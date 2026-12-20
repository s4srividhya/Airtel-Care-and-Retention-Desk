"""Tests for the chart contract. Run from the repository root:  pytest -q tests/test_charts.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

TICKETS = "data/clean/tickets.csv"
FEATURES = "outputs/subscriber_features.csv"


@pytest.mark.parametrize("draw, path", [
    (chart_city_bar, TICKETS),
    (chart_resolution_hist, TICKETS),
    (chart_corr_heatmap, FEATURES),
])
def test_title_contains_a_number(draw, path):
    fig = draw(pd.read_csv(path))
    title = fig.axes[0].get_title()
    assert any(ch.isdigit() for ch in title), title
    plt.close(fig)


def test_city_bar_starts_at_zero():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    assert fig.axes[0].get_ylim()[0] == 0
    plt.close(fig)


def test_city_bar_has_no_legend():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    assert fig.axes[0].get_legend() is None
    plt.close(fig)


def test_city_bar_shows_the_four_metros():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    labels = {label.get_text() for label in fig.axes[0].get_xticklabels()}
    assert labels == {"Bengaluru", "Delhi", "Hyderabad", "Mumbai"}
    plt.close(fig)


def test_histogram_has_more_than_five_bars():
    fig = chart_resolution_hist(pd.read_csv(TICKETS))
    assert len(fig.axes[0].patches) > 5
    plt.close(fig)
