
import os
import time

from contextlib import contextmanager


class PerformanceMonitor:

    def __init__(self):

        self.start_time = time.perf_counter()

        self.stage_times = {}

        self.token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }


    @contextmanager
    def track(self, stage_name):

        start = time.perf_counter()

        try:

            yield

        finally:

            elapsed = time.perf_counter() - start

            self.stage_times[stage_name] = round(
                self.stage_times.get(stage_name, 0)
                + elapsed,
                4
            )


    def add_token_usage(self, usage):

        for key in self.token_usage:

            self.token_usage[key] += (
                usage.get(key, 0) or 0
            )


    def estimate_cost(self):

        input_price = os.getenv(
            "INPUT_PRICE_PER_MILLION"
        )

        output_price = os.getenv(
            "OUTPUT_PRICE_PER_MILLION"
        )

        if input_price is None or output_price is None:

            return None

        input_cost = (
            self.token_usage["input_tokens"]
            / 1_000_000
        ) * float(input_price)

        output_cost = (
            self.token_usage["output_tokens"]
            / 1_000_000
        ) * float(output_price)

        return round(
            input_cost + output_cost,
            8
        )


    def report(self):

        return {
            "latency_seconds": round(
                time.perf_counter()
                - self.start_time,
                3
            ),

            "stage_latency_seconds": (
                self.stage_times.copy()
            ),

            "token_usage": (
                self.token_usage.copy()
            ),

            "estimated_cost_usd": (
                self.estimate_cost()
            )
        }
