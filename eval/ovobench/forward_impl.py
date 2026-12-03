#!/usr/bin/env python3
"""Evaluate OVO-Bench CRR/SSR/REC with one shared active detector.

The evaluator computes SigLIP2 question/frame similarities at evaluation time.
Every query keeps its own external-reference mean/std, while
CRR, SSR and REC share exactly one pair of CUSUM parameters (c, H).  CRR first
replays every historical frame available at its annotated question time and
continues into the future only if history contains no alarm.  SSR and REC have
their questions at video time zero.  CRR and SSR latch Yes after the first
alarm.  REC resets immediately after every alarm and continues without cooldown
so repeated events can be counted.

Official point-wise outputs are deliberately separated from detection:

* CRR/SSR latch to Yes after the first alarm.
* REC treats every alarm as a request to recount the observed prefix with the
  answer VLM.  The reported cumulative count is constrained not to decrease.

Only raw RGB frames are passed to the answer VLM.  Runtime SigLIP2 similarities
are background-standardized for detection and per-frame answer selection.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import random
import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]

from .answer import vlm_answer
from ...model.qwen_eval import add_backbone_args, load_eval_backbone_without_mlp
from ...model.siglip2_similarity import (
    add_siglip2_similarity_args,
    load_siglip2_similarity,
    safe_video_batch,
)
from .frame_utils import (
    frame_score_select,
    load_or_encode_frame_vectors,
    sampled_indices,
)
from ..active_siglip2_common import ExternalReferenceCalibrator


TASKS = ("CRR", "REC", "SSR")
PROTOCOL = (
    "ovobench_forward_external_siglip2_shared_cusum_"
    "runtime_crr_historyfirst_binaryfirstalarm_rec_multi_framescore_v5"
)

# Installed by the public entry point before evaluation starts.
replay_detector = None


def parse_count(response):
    if response is None:
        return None
    match = re.search(r"\d+", str(response))
    return int(match.group()) if match else None


def rec_prompt(activity: str, current_time: float, previous_count: int) -> str:
    return (
        f'Count completed occurrences of the activity "{activity}" from the '
        f'beginning of the video through {current_time:.3f} seconds.\n'
        f"Your previous cumulative estimate was {previous_count}.\n"
        "The frames are selected from the entire observed prefix and may be "
        "temporally sparse. Count distinct completed occurrences, not frames.\n"
        "Do not increase the count merely because you are asked again. "
        "Return only the cumulative total as one non-negative integer."
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="CIAct unified active OVO forward evaluation")
    add_backbone_args(parser)
    add_siglip2_similarity_args(parser)
    parser.add_argument("--model_path", default=str(
        ROOT / "models/llava-onevision-qwen2-7b-ov-hf"))
    parser.add_argument("--anno_path", default=str(
        ROOT / "datasets/OVOBench/ovo_bench_new.json"))
    parser.add_argument("--reference_bank", default=str(
        ROOT / "CIAct/reference_bank/"
               "llava-video-academic-balanced-16384.npz"))
    parser.add_argument("--frame_feature_cache_dir", default=None)
    parser.add_argument("--video_dir", default=str(
        ROOT / "datasets/OVOBench/data/src_videos"))
    parser.add_argument("--result_dir", default=str(
        ROOT / "CIAct/results/ovobench-forward-siglip2"))
    parser.add_argument("--candidate_fps", type=float, default=1.0)
    parser.add_argument("--encode_batch", type=int, default=64)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))

    parser.add_argument("--cusum_c", type=float, default=0.15)
    parser.add_argument("--cusum_h", type=float, default=12.0)
    parser.add_argument("--cusum_decay", type=float, default=1.0,
                        help="geometric decay gamma in (0,1]; 1.0 is classical CUSUM")
    parser.add_argument("--sigma_floor", type=float, default=1e-6)

    parser.add_argument("--input_frames", type=int, default=64)
    parser.add_argument("--time_half_life", type=float, default=60.0)
    parser.add_argument("--time_weight_floor", type=float, default=0.25)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--rec_eos_fallback", type=int, choices=(0, 1), default=1)

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum units per task before sharding")
    parser.add_argument("--keys", nargs="*", default=None,
                        help="Optional exact unit keys for recovery/work stealing")
    parser.add_argument("--output_tag", default=None,
                        help="Unique result suffix used together with --keys")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge_only", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)
    args.tasks = sorted(set(args.tasks))

    if args.similarity_backend != "siglip2":
        parser.error("this evaluator requires --similarity_backend siglip2")

    finite = (args.cusum_c, args.cusum_h, args.cusum_decay, args.sigma_floor,
              args.candidate_fps,
              args.time_half_life, args.time_weight_floor)
    if not all(math.isfinite(value) for value in finite):
        parser.error("all detector parameters must be finite")
    if args.cusum_c < 0 or args.cusum_h <= 0 or args.sigma_floor <= 0:
        parser.error("CUSUM requires c >= 0, H > 0, sigma_floor > 0")
    if not 0 < args.cusum_decay <= 1:
        parser.error("CUSUM decay must be in (0, 1]")
    if args.input_frames < 1 or args.time_half_life <= 0 or args.encode_batch < 1:
        parser.error("input_frames, time_half_life and encode_batch must be positive")
    if not 0 <= args.time_weight_floor <= 1:
        parser.error("time_weight_floor must lie in [0, 1]")
    if args.candidate_fps <= 0:
        parser.error("candidate_fps must be positive")
    if not 0 <= args.shard_idx < args.num_shards:
        parser.error("invalid shard")
    if args.output_tag is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.output_tag):
        parser.error("output_tag contains unsafe characters")
    if args.keys is not None and not args.output_tag:
        parser.error("--keys requires a unique --output_tag")
    return args


def config_identity(args):
    keys = (
        "backbone", "model_path", "attn_implementation",
        "visual_tokens_per_frame", "qwen_answer_input_mode",
        "anno_path", "reference_bank", "frame_feature_cache_dir",
        "video_dir", "tasks", "candidate_fps", "encode_batch",
        "cusum_c",
        "cusum_h", "cusum_decay", "sigma_floor", "input_frames",
        "siglip_path",
        "siglip_attn_implementation", "siglip_text_padding_mask",
        "time_half_life",
        "time_weight_floor",
        "max_new_tokens", "rec_eos_fallback", "seed", "num_shards",
        "max_samples",
    )
    config = {key: getattr(args, key) for key in keys}
    config["protocol"] = PROTOCOL
    config["retrieval_mode"] = "z_frame_score"
    config["selection_score_type"] = "z"
    return config


def output_prefix(args):
    return (f"ovobench_{'_'.join(args.tasks)}_forward_shared_"
            "runtime_historyfirst_binaryfirst_v5_"
            f"c{args.cusum_c:g}_H{args.cusum_h:g}_g{args.cusum_decay:g}_"
            f"top{args.input_frames}_zframescore_"
            f"timehl{args.time_half_life:g}_floor{args.time_weight_floor:g}")


def result_path(args):
    if args.output_tag:
        return Path(args.result_dir) / f"{output_prefix(args)}_{args.output_tag}.jsonl"
    return Path(args.result_dir) / (
        f"{output_prefix(args)}_shard{args.shard_idx:02d}of{args.num_shards}.jsonl")


def merged_path(args):
    return Path(args.result_dir) / f"{output_prefix(args)}.json"


def load_units(args):
    units = []
    for original in json.loads(Path(args.anno_path).read_text()):
        task = original["task"]
        if task not in args.tasks:
            continue
        row = dict(original)
        if task == "SSR":
            for step_index, step in enumerate(row["all_steps"]):
                tests = [dict(test, test_idx=index)
                         for index, test in enumerate(row["test_info"])
                         if test["step"] == step]
                if tests:
                    units.append(dict(
                        row,
                        key=f"{task}:{row['id']}:{step_index}",
                        step_index=step_index,
                        content=step,
                        question_time=0.0,
                        test_info=tests,
                    ))
        elif task == "REC":
            units.append(dict(
                row,
                key=f"{task}:{row['id']}:None",
                step_index=None,
                content=row["activity"],
                question_time=0.0,
                test_info=[dict(test, test_idx=index)
                           for index, test in enumerate(row["test_info"])],
            ))
        else:
            units.append(dict(
                row,
                key=f"{task}:{row['id']}:None",
                step_index=None,
                content=row["question"],
                question_time=float(row["ask_time"]),
                test_info=[dict(test, test_idx=index)
                           for index, test in enumerate(row["test_info"])],
            ))
    units.sort(key=lambda row: (row["task"], row["id"],
                                -1 if row.get("step_index") is None
                                else row["step_index"]))
    if args.max_samples is not None:
        units = [unit for task in args.tasks
                 for unit in [x for x in units if x["task"] == task][
                     :args.max_samples]]
    random.Random(args.seed).shuffle(units)
    if args.keys is not None:
        requested = set(args.keys)
        units = [unit for unit in units if unit["key"] in requested]
        missing = requested - {unit["key"] for unit in units}
        if missing:
            raise KeyError(f"unknown requested unit keys: {sorted(missing)}")
    return units


@torch.no_grad()
def prepare_runtime_scores(unit, args, matcher, calibrator):
    """Build one unit's causal SigLIP2 score curve during evaluation."""
    video_path = Path(args.video_dir) / unit["video"]
    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    all_indices, source_fps, source_step = sampled_indices(
        vr, args.candidate_fps)
    if len(all_indices) == 0:
        raise ValueError(f"video contains no candidate frames: {video_path}")

    indices = all_indices
    monitor_start = 0.0

    query = matcher.encode_text(unit["content"])
    external_mean, external_raw_std, external_std = calibrator.stats(query)
    frame_vectors, cache_hit, cache_path = load_or_encode_frame_vectors(
        matcher, vr, indices, str(video_path), source_fps, source_step, args)
    similarities = torch.mv(frame_vectors.float(), query.float()).numpy()
    times = indices.astype(np.float64) / source_fps
    end_time = max(float(point["realtime"]) for point in unit["test_info"])
    stop = int(np.searchsorted(times, end_time + 1e-9, side="right"))
    if stop == 0:
        raise ValueError("OVO forward monitoring window contains no frames")

    prepared = dict(unit)
    prepared.update({
        "curve": [
            {"frame_idx": int(indices[pos]),
             "t": float(times[pos]),
             "sim": float(similarities[pos])}
            for pos in range(stop)
        ],
        "candidate_fps": float(args.candidate_fps),
        "external_mean": external_mean,
        "external_raw_std": external_raw_std,
        "external_std": external_std,
        "reference_size": int(calibrator.n_reference),
        "query_text": unit["content"],
        "source_fps": float(source_fps),
        "source_sample_step": int(source_step),
        "n_candidates_total": int(len(all_indices)),
        "n_candidates_monitored": int(stop),
        "monitor_start_time": monitor_start,
        "frame_feature_cache_hit": bool(cache_hit),
        "frame_feature_cache_path": cache_path,
    })
    del similarities, frame_vectors, vr
    return prepared


def select_rec_frames(vr, unit, alarm, args):
    observed_count = sum(
        float(point["t"]) <= alarm["time_sec"] + 1e-9
        for point in unit["curve"])
    observed = unit["curve"][:observed_count]
    if observed_count == 0:
        return [], {"n_frames_fed": 0}

    times = np.asarray([float(point["t"]) for point in observed])
    z_scores = (np.asarray([float(point["sim"]) for point in observed])
                - unit["external_mean"]) / unit["external_std"]
    selected_records = frame_score_select(
        z_scores, times,
        float(alarm["time_sec"]), args.input_frames,
        args.time_half_life, args.time_weight_floor)
    selected = np.asarray(
        [record["representative_pos"] for record in selected_records],
        dtype=np.int64)
    ordered = [int(observed[int(position)]["frame_idx"]) for position in selected]
    if len(ordered) > args.input_frames:
        raise RuntimeError(
            f"REC frame budget violated: selected={len(ordered)}, "
            f"budget={args.input_frames}")
    raw = (safe_video_batch(vr, np.asarray(ordered, dtype=np.int64)) if ordered
           else np.empty((0,), dtype=np.uint8))
    timeline = []
    for record in selected_records:
        position = int(record["representative_pos"])
        timeline.append({
            **record,
            "selection_source": "z_frame_score",
            "frame_idx": int(observed[position]["frame_idx"]),
            "time_sec": float(times[position]),
            "frame_similarity": float(observed[position]["sim"]),
            "frame_score_z": float(z_scores[position]),
        })
    return list(raw), {
        "selection": "siglip2_per_frame_z_times_response_time_weight",
        "retrieval_mode": "z_frame_score",
        "selection_score_type": "z",
        "selection_formula": (
            "max(standardized_siglip2_cosine,0) * "
            "(floor+(1-floor)*2^(-(response_time-frame_time)/half_life))"),
        "selection_reference_time_sec": float(alarm["time_sec"]),
        "input_frame_budget": args.input_frames,
        "n_frames_fed": len(ordered),
        "timeline": timeline,
    }


def answer_count(model, processor, frames, prompt, frame_indices,
                 source_fps, video_length, args, device):
    if not frames:
        return None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(model, "is_qwen_retrieval", False):
        return model.answer(
            frames, prompt, args.max_new_tokens, frame_indices,
            source_fps, video_length, input_mode=args.qwen_answer_input_mode)
    return vlm_answer(
        model, processor, frames, prompt, device, args.max_new_tokens)


@torch.no_grad()
def evaluate_unit(model, processor, matcher, calibrator, unit, args, device):
    unit = prepare_runtime_scores(unit, args, matcher, calibrator)
    curve, alarms, start_time, end_time = replay_detector(unit, args)
    first_alarm_time = alarms[0]["time_sec"] if alarms else None
    # CRR's query is presented at question_time.  A historical alarm is
    # evidence available for an immediate answer then, not a response sent
    # before the question existed.
    first_response_time = (
        max(first_alarm_time, float(unit["question_time"]))
        if first_alarm_time is not None and unit["task"] == "CRR"
        else first_alarm_time
    )
    result = {
        "protocol": PROTOCOL,
        "retrieval_mode": "z_frame_score",
        "selection_score_type": "z",
        "key": unit["key"],
        "id": unit["id"],
        "task": unit["task"],
        "video": unit["video"],
        "step_index": unit.get("step_index"),
        "content": unit["content"],
        "test_info": unit["test_info"],
        "query_text": unit["query_text"],
        "external_mean": unit["external_mean"],
        "external_raw_std": unit["external_raw_std"],
        "external_std": unit["external_std"],
        "reference_size": unit["reference_size"],
        "source_fps": unit["source_fps"],
        "source_sample_step": unit["source_sample_step"],
        "n_candidates_total": unit["n_candidates_total"],
        "n_candidates_monitored": unit["n_candidates_monitored"],
        "frame_feature_cache_hit": unit["frame_feature_cache_hit"],
        "frame_feature_cache_path": unit["frame_feature_cache_path"],
        "monitor_start_time": start_time,
        "question_time": float(unit["question_time"]),
        "evaluation_end_time": end_time,
        "alarms": alarms,
        "n_alarms": len(alarms),
        "first_alarm_time": first_alarm_time,
        "first_response_time": first_response_time,
        "first_alarm_phase": alarms[0]["phase"] if alarms else None,
        "history_alarm_times": [alarm["time_sec"] for alarm in alarms
                                if alarm["phase"] == "history"],
        "future_alarm_times": [alarm["time_sec"] for alarm in alarms
                               if alarm["phase"] == "future"],
        "responses": [],
    }

    if unit["task"] == "REC":
        if model is None:
            raise RuntimeError("REC requires an answer model")
        video_path = Path(args.video_dir) / unit["video"]
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        source_fps = float(vr.get_avg_fps())
        if not unit["curve"]:
            raise ValueError("REC score curve contains no frames")
        effective_count = 0
        for index, alarm in enumerate(alarms):
            frames, retrieval = select_rec_frames(
                vr, unit, alarm, args)
            prompt = rec_prompt(unit["content"], alarm["time_sec"], effective_count)
            frame_indices = [point["frame_idx"] for point in retrieval["timeline"]]
            raw_response = answer_count(
                model, processor, frames, prompt, frame_indices,
                source_fps, len(vr), args, device)
            parsed = parse_count(raw_response)
            previous = effective_count
            if parsed is not None:
                effective_count = max(effective_count, parsed)
            result["responses"].append({
                "trigger_time": alarm["time_sec"],
                "raw_response": raw_response,
                "parsed_count": parsed,
                "previous_count": previous,
                "effective_count": effective_count,
                "monotonic_clamped": parsed is not None and parsed < previous,
                "prompt": prompt,
                "retrieval": retrieval,
            })
            del frames
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.rec_eos_fallback and (
                not alarms or alarms[-1]["time_sec"] < end_time - 1e-9):
            fallback_alarm = {
                "time_sec": end_time,
                "representative_frame_idx": int(unit["curve"][-1]["frame_idx"]),
            }
            frames, retrieval = select_rec_frames(
                vr, unit, fallback_alarm, args)
            prompt = rec_prompt(unit["content"], end_time, effective_count)
            frame_indices = [point["frame_idx"] for point in retrieval["timeline"]]
            raw_response = answer_count(
                model, processor, frames, prompt, frame_indices,
                source_fps, len(vr), args, device)
            parsed = parse_count(raw_response)
            previous = effective_count
            if parsed is not None:
                effective_count = max(effective_count, parsed)
            result["responses"].append({
                "trigger_time": end_time, "fallback": True,
                "raw_response": raw_response, "parsed_count": parsed,
                "previous_count": previous, "effective_count": effective_count,
                "monotonic_clamped": parsed is not None and parsed < previous,
                "prompt": prompt, "retrieval": retrieval,
            })
            del frames

        del vr

    result["preds"] = score_unit(unit, result)
    return result


def score_unit(unit, result):
    predictions = []
    if unit["task"] in ("CRR", "SSR"):
        trigger = result.get(
            "first_response_time", result.get("first_alarm_time"))
        for test_index, test in enumerate(unit["test_info"]):
            realtime = float(test["realtime"])
            pred = int(trigger is not None and trigger <= realtime + 1e-9)
            gt = int(test["type"])
            predictions.append({
                **test, "test_idx": test.get("test_idx", test_index),
                "pred": pred, "response": "Yes" if pred else "No",
                "correct": int(pred == gt),
            })
    else:
        responses = result.get("responses", [])
        times = [float(response["trigger_time"]) for response in responses]
        for test_index, test in enumerate(unit["test_info"]):
            position = bisect_right(times, float(test["realtime"]) + 1e-9) - 1
            pred = int(responses[position]["effective_count"]) if position >= 0 else 0
            gt = int(test["count"])
            predictions.append({
                **test, "test_idx": test.get("test_idx", test_index),
                "pred": pred, "response": str(pred),
                "correct": int(pred == gt),
            })
    return predictions


def binary_metrics(points):
    tp = sum(point["pred"] == 1 and int(point["type"]) == 1 for point in points)
    fp = sum(point["pred"] == 1 and int(point["type"]) == 0 for point in points)
    fn = sum(point["pred"] == 0 and int(point["type"]) == 1 for point in points)
    tn = sum(point["pred"] == 0 and int(point["type"]) == 0 for point in points)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "balanced_accuracy": (recall + tnr) / 2}


def merge_and_score(args, units):
    prefix = output_prefix(args)
    files = sorted(glob.glob(str(
        Path(args.result_dir) / f"{prefix}_*.jsonl")))
    if not files:
        raise FileNotFoundError(f"no result shards for {prefix}")
    got = {}
    for path in files:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["key"] not in got or (
                    "error" in got[row["key"]] and "error" not in row):
                got[row["key"]] = row
    expected = {unit["key"] for unit in units}
    missing = expected - got.keys()
    errors = [row for key, row in got.items()
              if key in expected and "error" in row]
    if missing or errors:
        raise RuntimeError(
            f"refusing incomplete merge: missing={len(missing)}, errors={len(errors)}")
    rows = [got[unit["key"]] for unit in units]
    summary = {"protocol": PROTOCOL, "config": config_identity(args), "tasks": {}}
    task_accs = []
    for task in args.tasks:
        task_rows = [row for row in rows if row["task"] == task]
        points = [point for row in task_rows for point in row["preds"]]
        correct = sum(point["correct"] for point in points)
        item = {
            "n_units": len(task_rows), "n_test_info": len(points),
            "correct": correct, "accuracy": correct / len(points),
            "avg_alarms_per_unit": float(np.mean([
                row["n_alarms"] for row in task_rows])),
        }
        if task in ("CRR", "SSR"):
            item.update(binary_metrics(points))
        summary["tasks"][task] = item
        task_accs.append(item["accuracy"])
        diagnostic = (f" P/R/F1={100*item['precision']:.2f}/"
                      f"{100*item['recall']:.2f}/{100*item['f1']:.2f}"
                      if task in ("CRR", "SSR") else "")
        print(f"{task}: ACC={100*item['accuracy']:.2f}% "
              f"({correct}/{len(points)}) alarms/unit={item['avg_alarms_per_unit']:.2f}"
              f"{diagnostic}")
    summary["forward_macro_accuracy"] = float(np.mean(task_accs))
    summary["complete"] = True
    destination = merged_path(args)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(
        {"summary": summary, "results": sorted(
            rows, key=lambda row: (row["task"], row["id"],
                                    -1 if row.get("step_index") is None
                                    else row["step_index"]))},
        ensure_ascii=False, indent=2) + "\n")
    print(f"Forward Avg: {100*summary['forward_macro_accuracy']:.2f}%")
    print(f"Merged -> {destination}")


def run_eval(args, units):
    selected = units if args.keys is not None else units[args.shard_idx::args.num_shards]
    destination = result_path(args)
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume:
        # Recovery/work-stealing files are valid results under the same hashed
        # configuration.  Read all of them so a later normal launch does not
        # recompute keys already completed by another shard.
        for existing in destination.parent.glob(f"{output_prefix(args)}_*.jsonl"):
            for line in existing.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if "error" not in row:
                        done.add(row["key"])
    elif destination.exists():
        raise FileExistsError(destination)

    remaining = [unit for unit in selected if unit["key"] not in done]
    if not remaining:
        print(f"units={len(selected)} remaining=0 -> {destination}", flush=True)
        return

    model = processor = None
    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    if "REC" in args.tasks and any(unit["task"] == "REC" and
                                    unit["key"] not in done for unit in selected):
        model, processor, device = load_eval_backbone_without_mlp(args)
    matcher = load_siglip2_similarity(args, device)
    if matcher is None:
        raise RuntimeError("Forward runtime scoring requires SigLIP2")
    calibrator = ExternalReferenceCalibrator(
        args.reference_bank, device, args.sigma_floor,
        bool(args.siglip_text_padding_mask))
    print(f"units={len(selected)} remaining={sum(unit['key'] not in done for unit in selected)} "
          f"tasks={args.tasks} c={args.cusum_c:g} H={args.cusum_h:g} "
          f"gamma={args.cusum_decay:g} "
          f"reference={calibrator.n_reference} "
          f"-> {destination}", flush=True)

    with destination.open("a") as handle:
        for unit in tqdm(selected, desc="CIAct OVO forward"):
            if unit["key"] in done:
                continue
            try:
                result = evaluate_unit(
                    model, processor, matcher, calibrator,
                    unit, args, device)
            except Exception as exc:
                result = {"key": unit["key"], "id": unit["id"],
                          "task": unit["task"], "video": unit["video"],
                          "error": f"{type(exc).__name__}: {exc}"}
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                raise
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main(argv=None):
    args = parse_args(argv)
    units = load_units(args)
    if args.dry_run:
        counts = defaultdict(lambda: [0, 0])
        for unit in units:
            counts[unit["task"]][0] += 1
            counts[unit["task"]][1] += len(unit["test_info"])
        print(json.dumps({"counts": counts, "config": config_identity(args)},
                         ensure_ascii=False, indent=2))
    elif args.merge_only:
        merge_and_score(args, units)
    else:
        run_eval(args, units)


if __name__ == "__main__":
    main()
