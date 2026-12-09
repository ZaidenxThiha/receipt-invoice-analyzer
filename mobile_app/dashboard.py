"""Local-only ReceiptLens dashboard."""

import json
import os
from contextlib import closing
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from mobile_app.telemetry import connect, operational_metrics

ASSETS = Path(__file__).with_name("dashboard_static")


async def index(_request: Request) -> FileResponse:
    return FileResponse(ASSETS / "index.html")


async def events(_request: Request) -> JSONResponse:
    path = os.environ["RECEIPTLENS_TELEMETRY_DB"]
    with closing(connect(path)) as db:
        rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 2400").fetchall()
    data = []
    for row in reversed(rows):
        event = dict(row)
        try:
            event["metrics"] = operational_metrics(json.loads(event["metrics"]))
        except (TypeError, ValueError):
            event["metrics"] = {}
        data.append(event)
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


app = Starlette(routes=[
    Route("/", index),
    Route("/events", events),
    Mount("/assets", StaticFiles(directory=ASSETS)),
])
