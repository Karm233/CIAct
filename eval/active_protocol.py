"""One detector protocol shared by every CIAct benchmark.

The query becomes available at ``question_time``.  The complete observable
prefix is replayed first.  If it contains an alarm, the system responds at the
question time; otherwise the same detector continues causally into the future.
An alarm always resets the accumulator immediately and there is no cooldown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ResetOnAlarmCUSUM:
    """One-sided decayed CUSUM with immediate reset and no cooldown.

    At the 1-FPS protocol used by all launchers this is exactly
    ``S=max(0, decay*S + z-c)``.  The three-argument update form retained for
    OVO forward data time-normalizes the same recurrence when ``dt != 1``.
    """

    def __init__(self, c: float, h: float, decay: float = 1.0):
        self.c = float(c)
        self.h = float(h)
        self.decay = float(decay)
        self.value = 0.0
        self.positive_start = None

    def update(self, *values):
        if len(values) == 1:
            timestamp = None
            residual = float(values[0])
            dt = 1.0
            extended_result = False
        elif len(values) == 3:
            timestamp, residual, dt = values
            timestamp = float(timestamp)
            residual = float(residual)
            dt = float(dt)
            extended_result = True
        else:
            raise TypeError("update expects z or (timestamp, z, dt)")

        old = self.value
        accumulated = max(
            0.0,
            old * (self.decay ** dt) + (residual - self.c) * dt,
        )
        if old <= 0.0 < accumulated:
            self.positive_start = timestamp
        alarm = accumulated >= self.h
        start = self.positive_start
        if alarm:
            self.value = 0.0
            self.positive_start = None
        else:
            self.value = accumulated
            if accumulated == 0.0:
                self.positive_start = None
        if extended_result:
            return alarm, accumulated, start
        return alarm, accumulated


def first_alarm_curve(similarities, external_mean, external_sigma, c, h,
                      decay=1.0, frame_indices=None, source_fps=1.0,
                      save_curve=True, start_pos=0):
    """Compatibility entry point using the shared recurrence."""
    similarities = np.asarray(similarities, dtype=np.float64)
    if frame_indices is None:
        frame_indices = np.arange(len(similarities), dtype=np.int64)
    if len(frame_indices) != len(similarities):
        raise ValueError("frame_indices and similarities must have equal length")
    start_pos = int(start_pos)
    if not 0 <= start_pos <= len(similarities):
        raise ValueError("start_pos must be within the similarity timeline")
    detector = ResetOnAlarmCUSUM(c, h, decay)
    curve = []
    alarm_pos = None
    last_accumulated = 0.0
    for pos in range(start_pos, len(similarities)):
        similarity = similarities[pos]
        z_value = ((float(similarity) - float(external_mean)) /
                   float(external_sigma))
        alarm, accumulated = detector.update(z_value)
        last_accumulated = accumulated
        if save_curve:
            curve.append({
                "sample_pos": pos,
                "source_frame": int(frame_indices[pos]),
                "time_sec": float(frame_indices[pos] / source_fps),
                "similarity": float(similarity),
                "z": z_value,
                "cusum": accumulated,
                "alarm": bool(alarm),
            })
        if alarm:
            alarm_pos = pos
            break
    return alarm_pos, last_accumulated, curve


@dataclass
class DetectionResult:
    response_pos: int | None
    response_time: float | None
    reason: str
    evidence_alarm_pos: int | None
    curve: list[dict]
    history_count: int


def detect_history_then_future(similarities, times, question_time,
                               external_mean, external_sigma, c, h, decay,
                               end_time=None, eos_fallback=True,
                               save_curve=True):
    """Apply the same two-stage decision order to any benchmark.

    All points strictly before ``question_time`` form retrospective history.
    A point exactly at the question time is the first active-monitoring point.
    History is fully consumed so retrieval may use the complete observable
    prefix.  Any history alarm produces an immediate response at question time.
    With no history alarm, monitoring continues until the first future alarm.
    """
    similarities = np.asarray(similarities, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if similarities.shape != times.shape or similarities.ndim != 1:
        raise ValueError("similarities and times must be aligned 1-D arrays")
    if not len(times):
        raise ValueError("the monitoring timeline is empty")
    if end_time is None:
        end_time = float(times[-1])
    eligible = np.flatnonzero(times <= float(end_time) + 1e-9)
    if not len(eligible):
        eligible = np.asarray([0], dtype=np.int64)
    last_eligible = int(eligible[-1])
    history_count = int(np.searchsorted(
        times[:last_eligible + 1], float(question_time), side="left"))
    history_count = max(0, min(history_count, last_eligible + 1))

    detector = ResetOnAlarmCUSUM(c, h, decay)
    curve = []
    history_alarm = None
    future_alarm = None
    def consume(pos, phase):
        z_value = ((float(similarities[pos]) - float(external_mean)) /
                   float(external_sigma))
        alarm, accumulated = detector.update(z_value)
        point = {
            "sample_pos": pos,
            "time_sec": float(times[pos]),
            "similarity": float(similarities[pos]),
            "z": z_value,
            "phase": phase,
            "S_before_reset": accumulated,
            "S_after_update": detector.value,
            "alarm": bool(alarm),
        }
        if save_curve:
            curve.append(point)
        return alarm

    for pos in range(history_count):
        if consume(pos, "history"):
            history_alarm = pos

    # History is a retrospective decision made when the question arrives.
    # Once it contains evidence, no future frame is inspected.
    if history_alarm is not None:
        response_pos = max(0, history_count - 1)
        return DetectionResult(
            response_pos, float(question_time), "history_alarm",
            history_alarm, curve, history_count)

    for pos in range(history_count, last_eligible + 1):
        if consume(pos, "future"):
            future_alarm = pos
            break

    if future_alarm is not None:
        return DetectionResult(
            future_alarm, float(times[future_alarm]), "future_alarm",
            future_alarm, curve, history_count)
    if eos_fallback:
        return DetectionResult(
            last_eligible, float(times[last_eligible]), "end_of_video",
            None, curve, history_count)
    return DetectionResult(None, None, "no_response", None, curve, history_count)
