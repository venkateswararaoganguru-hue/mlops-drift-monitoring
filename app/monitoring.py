"""In-process request/prediction monitoring, Prometheus text exposition.

Counters and a latency summary are kept in memory and rendered in the
Prometheus text format at ``GET /metrics``, so a real Prometheus server
could scrape the endpoint unchanged. Running Prometheus/Grafana itself
is part of the production design in the README, not this local demo.
"""

from __future__ import annotations

import threading
import time
from collections import Counter


class MetricsCollector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self.requests_total: Counter = Counter()  # (endpoint, status) -> count
        self.predictions_total: Counter = Counter()  # label -> count
        self.drift_checks_total = 0
        self.retraining_triggers_total = 0
        self._latency_sum: Counter = Counter()  # endpoint -> seconds
        self._latency_count: Counter = Counter()

    def record_request(self, endpoint: str, status_code: int, latency_seconds: float) -> None:
        with self._lock:
            self.requests_total[(endpoint, str(status_code))] += 1
            self._latency_sum[endpoint] += latency_seconds
            self._latency_count[endpoint] += 1

    def record_prediction(self, label: int) -> None:
        with self._lock:
            self.predictions_total[str(label)] += 1

    def record_drift_check(self, triggered: bool) -> None:
        with self._lock:
            self.drift_checks_total += 1
            if triggered:
                self.retraining_triggers_total += 1

    def render_prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP http_requests_total HTTP requests by endpoint and status.",
                "# TYPE http_requests_total counter",
            ]
            for (endpoint, status), count in sorted(self.requests_total.items()):
                lines.append(
                    f'http_requests_total{{endpoint="{endpoint}",status="{status}"}} {count}'
                )
            lines += [
                "# HELP predictions_total Predictions served by predicted label.",
                "# TYPE predictions_total counter",
            ]
            for label, count in sorted(self.predictions_total.items()):
                lines.append(f'predictions_total{{label="{label}"}} {count}')
            lines += [
                "# HELP drift_checks_total Drift assessments performed.",
                "# TYPE drift_checks_total counter",
                f"drift_checks_total {self.drift_checks_total}",
                "# HELP retraining_triggers_total Drift checks that triggered retraining.",
                "# TYPE retraining_triggers_total counter",
                f"retraining_triggers_total {self.retraining_triggers_total}",
                "# HELP http_request_latency_seconds Request latency summary by endpoint.",
                "# TYPE http_request_latency_seconds summary",
            ]
            for endpoint in sorted(self._latency_count):
                lines.append(
                    f'http_request_latency_seconds_sum{{endpoint="{endpoint}"}} '
                    f"{self._latency_sum[endpoint]:.6f}"
                )
                lines.append(
                    f'http_request_latency_seconds_count{{endpoint="{endpoint}"}} '
                    f"{self._latency_count[endpoint]}"
                )
            lines += [
                "# HELP process_uptime_seconds Seconds since the metrics collector started.",
                "# TYPE process_uptime_seconds gauge",
                f"process_uptime_seconds {time.time() - self._started_at:.1f}",
            ]
            return "\n".join(lines) + "\n"
