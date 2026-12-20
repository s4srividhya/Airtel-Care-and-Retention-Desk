"""Look at the three charts. Images go to your temporary folder, never into the project.
Run:  python view_charts.py"""
import os
import tempfile
import webbrowser
from pathlib import Path

import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

tickets = pd.read_csv("data/clean/tickets.csv")
features = pd.read_csv("outputs/subscriber_features.csv")
folder = Path(tempfile.mkdtemp(prefix="airtel_charts_"))
for name, fig in (("city_bar", chart_city_bar(tickets)), ("histogram", chart_resolution_hist(tickets)),
                  ("heatmap", chart_corr_heatmap(features))):
    path = folder / (name + ".png")
    fig.savefig(path, dpi=110)
    if os.name == "nt":
        os.startfile(path)
    else:
        webbrowser.open(path.as_uri())
print("Opened from", folder)
