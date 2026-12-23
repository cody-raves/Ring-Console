"""Embed only the numeric, public replay summary in both editions of the app."""
from html import escape
import json
from pathlib import Path


def render_index(static_folder):
    folder = Path(static_folder)
    html = (folder / "index.html").read_text(encoding="utf-8")
    data = json.loads((folder / "we-backtest.json").read_text(encoding="utf-8"))
    marker = "<!-- we-backtest -->"
    if html.count(marker) != 1 or set(data) != {"matches", "overall", "rounds"}:
        raise ValueError("Invalid World's Edge summary or template")
    rows = data["rounds"]
    if ([r.get("round") for r in rows] != [3, 4, 5]
            or type(data["matches"]) is not int or data["matches"] < 1
            or data["overall"].keys() != {"n", "before", "after"}
            or any(r.keys() != {"round", "n", "before", "after"} for r in rows)
            or any(type(r["n"]) is not int or not 1 <= r["n"] <= data["matches"] for r in rows)
            or data["overall"]["n"] != sum(r["n"] for r in rows)
            or any(type(row[k]) not in (int, float) or not 0 <= row[k] <= 100
                   for row in [*rows, data["overall"]] for k in ("before", "after"))):
        raise ValueError("Invalid World's Edge counts or percentages")
    return html.replace(marker, escape(json.dumps(data), quote=False))
