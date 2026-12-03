#!/usr/bin/env python3
"""Proactive OVO-Bench backward/realtime evaluation.

Protocol
--------
The question becomes available at the annotation's ``realtime`` timestamp.
SigLIP2 first compares the question with stored frames from the observed
history. A per-question external reference bank supplies mean/std; one shared
reset-on-alarm CUSUM (c, H) is used for every task. If history contains an
alarm, the system answers immediately at question time. Otherwise it consumes
future frames causally until the first alarm (or optional end-of-video
fallback).

At response time, observed real RGB frames are ranked individually by their
background-standardized question similarity and temporal distance from the response.

This is an experimental proactive conversion of OVO-Bench's reactive
backward/realtime tasks. Multiple-choice answer accuracy follows OVO-Bench;
the autonomous response-time protocol itself is additional to the benchmark.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

from .answer import (
    build_prompt,
    score_response,
    vlm_answer,
)
from ...model.qwen_eval import (
    add_backbone_args,
    load_eval_backbone_without_mlp,
)
from ...model.siglip2_similarity import (
    add_siglip2_similarity_args,
    load_siglip2_similarity,
    safe_video_batch,
)
from ...utils.data_utils import BACKWARD_TASKS, REAL_TIME_TASKS
from .frame_utils import (
    frame_score_select,
    load_or_encode_frame_vectors,
    sampled_indices as canonical_sampled_indices,
)
from ..active_siglip2_common import (
    ExternalReferenceCalibrator,
    detection_text,
)


TASKS = list(BACKWARD_TASKS) + list(REAL_TIME_TASKS)
PROTOCOL = "mymodel_v4_ovobench_history_first_active_frame_score_v1"

# Installed by the public entry point before evaluation starts.
detect_response = None


def sampled_indices(vr: VideoReader, candidate_fps: float) -> tuple[np.ndarray, float, int]:
    return canonical_sampled_indices(vr, candidate_fps)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="CIAct proactive OVO backward/realtime evaluation")
    add_backbone_args(parser)
    add_siglip2_similarity_args(parser)
    parser.add_argument("--model_path", default=str(
        ROOT / "models/llava-onevision-qwen2-7b-ov-hf"))
    parser.add_argument("--anno_path", default=str(
        ROOT / "datasets/OVOBench/ovo_bench_new.json"))
    parser.add_argument("--video_dir", default=str(
        ROOT / "datasets/OVOBench/data/src_videos"))
    parser.add_argument("--reference_bank", default=str(
        ROOT / "CIAct/reference_bank/"
               "llava-video-academic-balanced-16384.npz"))
    parser.add_argument("--frame_feature_cache_dir", default=None)
    parser.add_argument("--result_dir", default=str(
        ROOT / "CIAct/results/ovobench-active-siglip2"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)

    parser.add_argument("--candidate_fps", type=float, default=1.0)
    parser.add_argument("--history_encode_batch", type=int, default=64)
    parser.add_argument("--future_encode_batch", type=int, default=1,
                        help="1 is strict causal monitoring after question time")
    parser.add_argument("--cusum_c", type=float, default=0.15,
                        help="shared drift c for all nine tasks")
    parser.add_argument("--cusum_h", type=float, default=12.0,
                        help="shared alarm threshold H for all nine tasks")
    parser.add_argument("--cusum_decay", type=float, default=1.0,
                        help="geometric decay gamma in (0,1] on the accumulated "
                             "statistic before each update; 1.0 is classical CUSUM")
    parser.add_argument("--cusum_sigma_floor", type=float, default=1e-6)
    parser.add_argument("--question_include_options", type=int, choices=(0, 1), default=0)
    parser.add_argument("--eos_fallback", type=int, choices=(0, 1), default=1)
    parser.add_argument("--save_curve", type=int, choices=(0, 1), default=0)

    parser.add_argument("--input_frames", type=int, default=64)
    parser.add_argument("--time_half_life", type=float, default=60.0,
                        help="seconds from question time for the recency bonus to halve")
    parser.add_argument("--time_weight_floor", type=float, default=0.25,
                        help="minimum temporal weight retained by very old/future clues")
    parser.add_argument("--max_new_tokens", type=int, default=64)

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--shard_idx", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)
    # Shared cache helper uses one query-independent image-encoding batch size.
    args.encode_batch = args.history_encode_batch
    args.tasks = sorted(set(args.tasks))

    if args.similarity_backend != "siglip2":
        parser.error("this evaluator requires --similarity_backend siglip2")
    finite = (args.candidate_fps, args.cusum_c, args.cusum_h,
              args.cusum_decay, args.cusum_sigma_floor, args.time_half_life,
              args.time_weight_floor)
    if not all(math.isfinite(x) for x in finite):
        parser.error("all numeric protocol parameters must be finite")
    if args.candidate_fps <= 0 or min(args.history_encode_batch,
                                      args.future_encode_batch,
                                      args.input_frames) < 1:
        parser.error("FPS, batches, and input_frames must be positive")
    if args.cusum_c < 0 or args.cusum_h <= 0 or args.cusum_sigma_floor <= 0:
        parser.error("CUSUM requires c >= 0, H > 0, and sigma_floor > 0")
    if not 0 < args.cusum_decay <= 1:
        parser.error("CUSUM decay must be in (0, 1]")
    if args.time_half_life <= 0:
        parser.error("time_half_life must be positive")
    if not 0 <= args.time_weight_floor <= 1:
        parser.error("time_weight_floor must lie in [0, 1]")
    if args.shard_idx is not None and args.num_shards is None:
        parser.error("num_shards is required when shard_idx is supplied")
    if args.num_shards is not None and args.num_shards < 1:
        parser.error("num_shards must be positive")
    if args.shard_idx is not None and not 0 <= args.shard_idx < args.num_shards:
        parser.error("invalid shard index")
    return args


def config_identity(args):
    keys = (
        "backbone", "model_path", "attn_implementation",
        "visual_tokens_per_frame", "qwen_answer_input_mode", "siglip_path",
        "siglip_attn_implementation", "siglip_text_padding_mask",
        "reference_bank", "frame_feature_cache_dir", "candidate_fps",
        "history_encode_batch",
        "future_encode_batch", "cusum_c", "cusum_h", "cusum_decay",
        "cusum_sigma_floor",
        "question_include_options", "eos_fallback", "input_frames",
        "time_half_life", "time_weight_floor",
        "max_new_tokens", "tasks", "seed", "num_shards", "max_samples",
    )
    result = {key: getattr(args, key) for key in keys}
    result["protocol"] = PROTOCOL
    result["retrieval_mode"] = "z_frame_score"
    result["selection_score_type"] = "z"
    return result


def output_prefix(args):
    return (f"ovobench_{'_'.join(args.tasks)}_active_siglip2_zframescore_v1_"
            f"c{args.cusum_c:g}_H{args.cusum_h:g}_g{args.cusum_decay:g}_"
            f"top{args.input_frames}_timehl{args.time_half_life:g}_"
            f"floor{args.time_weight_floor:g}_fps{args.candidate_fps:g}")


def result_path(args):
    suffix = (f"_shard{args.shard_idx:02d}of{args.num_shards}.jsonl"
              if args.shard_idx is not None else ".jsonl")
    return os.path.join(args.result_dir, output_prefix(args) + suffix)


def merged_path(args):
    return os.path.join(args.result_dir, output_prefix(args) + ".json")


@torch.no_grad()
def evaluate_sample(model, processor, matcher, calibrator, sample, args, device):
    video_path = os.path.join(args.video_dir, sample["video"])
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    indices, source_fps, source_step = sampled_indices(vr, args.candidate_fps)
    if len(indices) == 0:
        raise ValueError("video contains no candidate frames")
    duration = len(vr) / source_fps
    annotated_question_time = float(sample["realtime"])
    question_time = min(max(annotated_question_time, 0.0), duration)
    query_text = detection_text(
        sample["question"], sample["options"], bool(args.question_include_options))
    query = matcher.encode_text(query_text)
    external_mean, external_raw_std, external_sigma = calibrator.stats(query)

    frame_vectors, cache_hit, cache_path = load_or_encode_frame_vectors(
        matcher, vr, indices, video_path, source_fps, source_step, args)

    detected = detect_response(
        frame_vectors, indices, source_fps, query, external_mean,
        external_sigma, question_time, args)
    response_pos = detected["response_pos"]
    response = None
    score = 0
    selected_meta = []
    if response_pos is not None:
        observed_count = response_pos + 1
        if detected["reason"] == "history_alarm":
            selection_reference_time = question_time
        elif detected["reason"] == "end_of_video":
            selection_reference_time = duration
        else:
            selection_reference_time = float(indices[response_pos] / source_fps)
        z_scores = (detected["similarities"][:observed_count]
                    - external_mean) / external_sigma
        selected_records = frame_score_select(
            z_scores,
            detected["times"][:observed_count], selection_reference_time,
            args.input_frames, args.time_half_life, args.time_weight_floor)
        selected = np.asarray(
            [record["representative_pos"] for record in selected_records],
            dtype=np.int64)
        selected_source = indices[selected]
        raw_frames = safe_video_batch(vr, selected_source)
        selected_meta = []
        for record in selected_records:
            pos = int(record["representative_pos"])
            selected_meta.append({
                **record,
                "selection_source": "z_frame_score",
                "sample_pos": pos,
                "source_frame": int(indices[pos]),
                "time_sec": float(detected["times"][pos]),
                "frame_similarity": float(detected["similarities"][pos]),
                "frame_score_z": float(z_scores[pos]),
            })
        prompt = build_prompt(sample["question"], sample["options"])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(model, "is_qwen_retrieval", False):
            response = model.answer(
                list(raw_frames), prompt, args.max_new_tokens,
                selected_source.tolist(), source_fps, len(vr),
                input_mode=args.qwen_answer_input_mode)
        else:
            response = vlm_answer(
                model, processor, list(raw_frames), prompt,
                device, args.max_new_tokens)
        score = score_response(response, sample["gt"])
        del raw_frames
    else:
        observed_count = len(detected["similarities"])

    if response_pos is None:
        response_time = None
    elif detected["reason"] == "history_alarm":
        # Historical evidence is searched when the question arrives. The last
        # sampled history frame can precede the exact query timestamp by <1/FPS,
        # but the observable response is issued at the query timestamp itself.
        response_time = question_time
    elif detected["reason"] == "end_of_video":
        response_time = duration
    else:
        response_time = float(indices[response_pos] / source_fps)
    logical_viewed_fraction = (
        min(1.0, response_time / duration)
        if response_time is not None and duration > 0 else 1.0)
    result = {
        "protocol": PROTOCOL,
        "retrieval_mode": "z_frame_score",
        "selection_score_type": "z",
        "id": sample["id"],
        "task": sample["task"],
        "video": sample["video"],
        "question": sample["question"],
        "options": sample["options"],
        "gt": sample["gt"],
        "gt_letter": chr(65 + int(sample["gt"])),
        "query_text": query_text,
        "question_time_sec": annotated_question_time,
        "effective_question_time_sec": question_time,
        "response_time_sec": response_time,
        "response_delay_sec": (response_time - question_time
                               if response_time is not None else None),
        "trigger_reason": detected["reason"],
        "evidence_alarm_time_sec": (
            detected["evidence_alarm"]["time_sec"]
            if detected["evidence_alarm"] is not None else None),
        "history_alarm_times_sec": [
            point["time_sec"] for point in detected["history_alarms"]],
        "external_mean": external_mean,
        "external_raw_std": external_raw_std,
        "external_sigma": external_sigma,
        "reference_size": calibrator.n_reference,
        "candidate_fps": args.candidate_fps,
        "source_fps": source_fps,
        "source_sample_step": source_step,
        "video_duration_sec": duration,
        "n_candidates_total": len(indices),
        "n_candidates_observed": observed_count,
        "logical_viewed_fraction": logical_viewed_fraction,
        "logical_saved_fraction": 1.0 - logical_viewed_fraction,
        "frame_feature_cache_hit": bool(cache_hit),
        "frame_feature_cache_path": cache_path,
        "selection_formula": (
            "max(standardized_siglip2_cosine,0) * "
            "(floor+(1-floor)*2^(-(response_time-frame_time)/half_life))"),
        "selection_reference_time": "response_time",
        "selected_frames": selected_meta,
        "n_frames_fed": len(selected_meta),
        "response": response,
        "score": score,
    }
    if args.save_curve:
        result["cusum_curve"] = detected["curve"]
    del frame_vectors
    return result


def load_samples(args):
    with open(args.anno_path, "r") as handle:
        rows = [row for row in json.load(handle) if row["task"] in args.tasks]
    random.Random(args.seed).shuffle(rows)
    if args.shard_idx is not None:
        rows = rows[args.shard_idx::args.num_shards]
    if args.max_samples is not None:
        rows = rows[:args.max_samples]
    return rows


def merge_and_score(args):
    prefix = output_prefix(args)
    files = sorted(glob.glob(os.path.join(
        args.result_dir, f"{prefix}_shard*of{args.num_shards}.jsonl")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.result_dir, f"{prefix}.jsonl")))
    if not files:
        raise FileNotFoundError(f"no result shards for {prefix}")
    by_key = {}
    for path in files:
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["id"], row["task"])
                previous = by_key.get(key)
                if previous is None or ("error" in previous and "error" not in row):
                    by_key[key] = row
    results = sorted(by_key.values(), key=lambda row: (row["task"], row["id"]))
    errors = [row for row in results if "error" in row]
    if errors:
        raise RuntimeError(
            f"refusing to score incomplete run: {len(errors)} rows contain errors")
    summary = {
        "protocol": PROTOCOL,
        "n_samples": len(results),
        "config": config_identity(args),
        "tasks": {},
    }
    task_accs = []
    for task in TASKS:
        rows = [row for row in results if row["task"] == task]
        if not rows:
            continue
        accuracy = sum(int(row["score"]) for row in rows) / len(rows)
        mean_viewed = float(np.mean([
            row["logical_viewed_fraction"] for row in rows]))
        history_rate = sum(
            row["trigger_reason"] == "history_alarm" for row in rows) / len(rows)
        future_rate = sum(
            row["trigger_reason"] == "future_alarm" for row in rows) / len(rows)
        summary["tasks"][task] = {
            "n": len(rows), "accuracy": accuracy,
            "mean_logical_viewed_fraction": mean_viewed,
            "history_alarm_rate": history_rate,
            "future_alarm_rate": future_rate,
        }
        task_accs.append(accuracy)
        print(f"{task}: ACC={100*accuracy:.2f}% n={len(rows)} "
              f"viewed={100*mean_viewed:.2f}% history={100*history_rate:.2f}% "
              f"future={100*future_rate:.2f}%")
    backward = [summary["tasks"][t]["accuracy"]
                for t in BACKWARD_TASKS if t in summary["tasks"]]
    realtime = [summary["tasks"][t]["accuracy"]
                for t in REAL_TIME_TASKS if t in summary["tasks"]]
    summary["backward_avg"] = float(np.mean(backward)) if backward else None
    summary["realtime_avg"] = float(np.mean(realtime)) if realtime else None
    summary["overall_task_macro_avg"] = float(np.mean(task_accs)) if task_accs else None
    with open(merged_path(args), "w") as handle:
        json.dump({"summary": summary, "results": results}, handle,
                  ensure_ascii=False, indent=2)
    print(f"Backward Avg: {100*summary['backward_avg']:.2f}%" if backward else "")
    print(f"Realtime Avg: {100*summary['realtime_avg']:.2f}%" if realtime else "")
    print(f"Task-macro Avg: {100*summary['overall_task_macro_avg']:.2f}%")
    print(f"Merged -> {merged_path(args)}")


def run_eval(args):
    samples = load_samples(args)
    os.makedirs(args.result_dir, exist_ok=True)
    output = result_path(args)
    done = set()
    if args.resume and os.path.exists(output):
        with open(output) as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if "error" not in row:
                        done.add((row["id"], row["task"]))

    model, processor, device = load_eval_backbone_without_mlp(args)
    matcher = load_siglip2_similarity(args, device)
    calibrator = ExternalReferenceCalibrator(
        args.reference_bank, device, args.cusum_sigma_floor,
        bool(args.siglip_text_padding_mask))
    print(f"samples={len(samples)} tasks={args.tasks} c={args.cusum_c:g} "
          f"H={args.cusum_h:g} gamma={args.cusum_decay:g} "
          f"reference={calibrator.n_reference} "
          f"top={args.input_frames} -> {output}")

    with open(output, "a") as handle:
        for sample in tqdm(samples, desc="CIAct OVO active"):
            key = (sample["id"], sample["task"])
            if key in done:
                continue
            try:
                row = evaluate_sample(
                    model, processor, matcher, calibrator,
                    sample, args, device)
            except Exception as exc:
                row = {
                    "id": sample["id"], "task": sample["task"],
                    "video": sample["video"], "error": repr(exc),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                raise
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        rows = load_samples(args)
        counts = defaultdict(int)
        for row in rows:
            counts[row["task"]] += 1
        print(json.dumps({"counts": counts, "config": config_identity(args)},
                         ensure_ascii=False, indent=2))
    elif args.merge_only:
        merge_and_score(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
