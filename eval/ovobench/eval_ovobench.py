#!/usr/bin/env python3
"""Single OVO-Bench entry point for backward, realtime and forward tasks."""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from ..active_protocol import ResetOnAlarmCUSUM


def annotation_detect_response(frame_vectors, frame_indices, source_fps, query,
                               external_mean, external_sigma, question_time,
                               args):
    """OVO annotation adapter with the strict shared history boundary."""
    times = frame_indices.astype(np.float64) / source_fps
    history_count = int(np.searchsorted(times, question_time, side="left"))
    detector = ResetOnAlarmCUSUM(
        args.cusum_c, args.cusum_h, args.cusum_decay)
    similarities, curve, history_alarms = [], [], []

    def consume(start, stop, phase):
        for pos in range(start, stop):
            similarity = float(torch.dot(
                frame_vectors[pos].float(), query.float()).item())
            z_value = (similarity - external_mean) / external_sigma
            alarm, accumulated = detector.update(z_value)
            similarities.append(similarity)
            point = {
                "sample_pos": pos,
                "source_frame": int(frame_indices[pos]),
                "time_sec": float(times[pos]),
                "phase": phase,
                "sim": similarity,
                "z": z_value,
                "S_before_reset": accumulated,
                "S_after_update": detector.value,
                "alarm": bool(alarm),
            }
            if args.save_curve:
                curve.append(point)
            if alarm:
                if phase == "history":
                    history_alarms.append(point)
                else:
                    return point
        return None

    consume(0, history_count, "history")
    if history_alarms:
        response_pos = max(0, history_count - 1)
        reason = "history_alarm"
        evidence = history_alarms[-1]
    else:
        response_pos, reason, evidence = None, "no_response", None
        future_batch = max(1, int(args.future_encode_batch))
        for start in range(history_count, len(frame_indices), future_batch):
            alarm = consume(
                start, min(start + future_batch, len(frame_indices)), "future")
            if alarm is not None:
                response_pos = int(alarm["sample_pos"])
                reason, evidence = "future_alarm", alarm
                break
        if response_pos is None and args.eos_fallback:
            response_pos = len(frame_indices) - 1
            reason = "end_of_video"
    return {
        "response_pos": response_pos,
        "reason": reason,
        "evidence_alarm": evidence,
        "history_alarms": history_alarms,
        "similarities": np.asarray(similarities, dtype=np.float64),
        "times": times[:len(similarities)],
        "curve": curve,
        "history_count": history_count,
        "cusum_final": detector.value,
    }


def forward_replay_detector(unit, args):
    """Replay complete CRR history, then continue causally when needed."""
    question_time = float(unit["question_time"])
    end_time = max(float(point["realtime"]) for point in unit["test_info"])
    dt = 1.0 / float(unit["candidate_fps"])
    detector = ResetOnAlarmCUSUM(args.cusum_c, args.cusum_h, args.cusum_decay)
    alarms, curve, excursion_best = [], [], None
    start_time = 0.0
    history_hit = False
    for source_point in unit["curve"]:
        timestamp = float(source_point["t"])
        if timestamp < start_time - 1e-9 or timestamp > end_time + 1e-9:
            continue
        phase = "history" if timestamp < question_time - 1e-9 else "future"
        if phase == "future" and history_hit:
            break
        similarity = float(source_point["sim"])
        residual = ((similarity - unit["external_mean"]) /
                    unit["external_std"])
        alarm, accumulated, positive_start = detector.update(
            timestamp, residual, dt)
        if accumulated > 0.0:
            candidate = (similarity, int(source_point["frame_idx"]), timestamp)
            if excursion_best is None or candidate[0] > excursion_best[0]:
                excursion_best = candidate
        point = {
            "t": timestamp,
            "frame_idx": int(source_point["frame_idx"]),
            "sim": similarity,
            "external_z": residual,
            "S_before_reset": accumulated,
            "S_after_update": detector.value,
            "positive_start": positive_start,
            "phase": phase,
            "alarm": bool(alarm),
        }
        curve.append(point)
        if alarm:
            best = excursion_best or candidate
            alarms.append({
                "time_sec": timestamp,
                "frame_idx": int(source_point["frame_idx"]),
                "positive_start": positive_start,
                "representative_frame_idx": int(best[1]),
                "representative_time_sec": float(best[2]),
                "representative_similarity": float(best[0]),
                "phase": phase,
            })
            excursion_best = None
            if phase == "history":
                history_hit = True
            elif unit["task"] in ("CRR", "SSR"):
                break
        elif detector.value == 0.0:
            excursion_best = None
    return curve, alarms, start_time, end_time


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=("backward_realtime", "forward"),
                        required=True)
    known, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    if known.suite == "backward_realtime":
        from . import annotation_impl as evaluator
        evaluator.ResetOnAlarmCUSUM = ResetOnAlarmCUSUM
        evaluator.detect_response = annotation_detect_response
    else:
        from . import forward_impl as evaluator
        evaluator.ResetOnAlarmCUSUM = ResetOnAlarmCUSUM
        evaluator.replay_detector = forward_replay_detector
        original_load_units = evaluator.load_units

        def load_units_with_dataset_question_times(args):
            units = original_load_units(args)
            for unit in units:
                # SSR and REC are known from video start. CRR uses its annotated
                # question point and replays every preceding sampled frame.
                if unit["task"] in ("SSR", "REC"):
                    unit["question_time"] = 0.0
            return units

        evaluator.load_units = load_units_with_dataset_question_times
    evaluator.main()


if __name__ == "__main__":
    main()
