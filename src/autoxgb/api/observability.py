"""HTTP telemetry for one Studio instance. No request payloads or raw URLs."""

import logging
import re
import uuid
from time import perf_counter

from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from autoxgb.utils.logger import request_id


class Metrics:
    """Keep collectors local to the app, including when tests build multiple apps."""

    def __init__(self, app: FastAPI):
        from prometheus_client import (
            CONTENT_TYPE_LATEST,
            CollectorRegistry,
            Counter,
            Histogram,
            generate_latest,
        )

        registry = CollectorRegistry()
        self.requests = Counter(
            "autoxgb_requests", "HTTP requests", ("route", "status"), registry=registry
        )
        self.latency = Histogram(
            "autoxgb_request_duration_seconds",
            "Time to response headers",
            ("route",),
            registry=registry,
        )
        self.jobs = Counter(
            "autoxgb_training_jobs", "Training state transitions", ("status",), registry=registry
        )
        self.trials = Histogram(
            "autoxgb_trial_duration_seconds", "Optuna trial duration", registry=registry
        )
        self.predictions = Counter("autoxgb_predictions", "Prediction requests", registry=registry)
        self.prediction_latency = Histogram(
            "autoxgb_prediction_duration_seconds", "Prediction request duration", registry=registry
        )

        @app.get("/metrics", include_in_schema=False)
        def metrics():
            return Response(
                generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
            )


class RequestLog:
    """Record the response before background training starts."""

    def __init__(self, app: ASGIApp, logger: logging.Logger, metrics: Metrics | None):
        self.app = app
        self.logger = logger
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = Headers(scope=scope).get("x-request-id", "")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", rid):
            rid = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid
        token = request_id.set(rid)
        start = perf_counter()
        responded = False

        def record(status: int) -> None:
            seconds = perf_counter() - start
            route = getattr(scope.get("route"), "path", "unmatched")
            self.logger.info("%s %s %d %.3fs", scope["method"], route, status, seconds)
            if self.metrics is not None:
                self.metrics.requests.labels(route, str(status)).inc()
                self.metrics.latency.labels(route).observe(seconds)
                if route == "/api/models/{model_id}/predict" and scope["method"] == "POST":
                    self.metrics.predictions.inc()
                    self.metrics.prediction_latency.observe(seconds)

        async def send_response(message: Message) -> None:
            nonlocal responded
            if message["type"] == "http.response.start":
                responded = True
                MutableHeaders(scope=message)["X-Request-ID"] = rid
                record(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        except Exception:
            if not responded:
                record(500)
            raise
        finally:
            request_id.reset(token)


async def server_error(request: Request, exc: Exception) -> Response:
    # Starlette builds unhandled error responses outside application middleware.
    return PlainTextResponse(
        "Internal Server Error", status_code=500, headers={"X-Request-ID": request.state.request_id}
    )
