"""Guided π0.5 chunk prediction and queue handoff for a caller-paced 30 Hz loop."""
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from lerobot.policies.rtc.configuration_rtc import RTCConfig


HZ = 30
CHUNK = 50
EXECUTION_HORIZON = 40


def make_predictor(model, pre, post):
    """Use a loaded SO-101 wrist policy and its saved pre/post processors."""
    if model.config.chunk_size != CHUNK or model.config.use_relative_actions:
        raise ValueError('The wrist checkpoint must use 50 absolute joint targets')
    model.config.rtc_config = RTCConfig(enabled=True, mode='guided', execution_horizon=EXECUTION_HORIZON)
    model.init_rtc_processor()
    device = next(model.parameters()).device

    def predict(observation, prefix, delay):
        started = perf_counter()
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            batch = pre(observation)
            kwargs = {}
            if prefix is not None:
                if not 1 <= delay <= len(prefix) or tuple(prefix.shape[1:]) != (6,):
                    raise ValueError('Invalid RTC conditioning prefix or delay')
                kwargs.update(prev_chunk_left_over=prefix.to(device), inference_delay=delay,
                              execution_horizon=EXECUTION_HORIZON)
            torch.manual_seed(101)
            normalized = model.predict_action_chunk(batch, **kwargs)[0].detach().float()
            targets = post(normalized).detach().float().cpu()
            normalized = normalized.cpu()
        for actions in (normalized, targets):
            if actions.shape != (CHUNK, 6) or not torch.isfinite(actions).all():
                raise ValueError('Expected 50 finite six-joint targets')
        return normalized, targets, perf_counter() - started

    return predict


def rtc_targets(observe, predict):
    """Yield one decoded target per tick. Call next only after the last target was sent.

    observe() must capture a fresh independent policy input. predict() returns parallel
    model-space and decoded chunks plus inference latency in seconds. The caller owns
    observation, calibration, control timing, hardware and cancellation.
    """
    normalized, targets, max_latency = predict(observe(), None, 0)
    index = sent = 0
    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        while True:
            yield targets[index]
            sent += 1
            index += 1
            remaining = len(targets) - index
            if pending is not None and (pending.done() or remaining == 0):
                normalized, targets, latency = pending.result(timeout=30)
                index = sent - sent_at_request
                if index >= len(targets):
                    raise RuntimeError('New RTC chunk has no targets left after accounting for delay')
                max_latency = max(max_latency, latency)
                pending = None
                continue
            delay = min(CHUNK - 1, max(1, ceil(max_latency * HZ)))
            threshold = min(CHUNK - 1, max(30, delay + 5))
            if pending is None and remaining <= threshold:
                if remaining < delay:
                    raise RuntimeError('Remaining prefix is shorter than the estimated inference delay')
                sent_at_request = sent
                pending = worker.submit(predict, observe(), normalized[index:], delay)
