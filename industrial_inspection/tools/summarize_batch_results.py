"""核验已有批量检测报告，不加载模型，也不重新处理视频。

直接运行默认汇总 E:/youyan/test_dataset/9-24测试视频。
--results-dir 可换结果目录；--output-dir 可换汇总目录。
默认仅有下料记录时按仅下料核验；出现任何上料记录后要求完整上下料。
缺少整组、未完整处理或存在报警时仍需复核。
确认全批都有完整上下料时传 --expected-phases both。
--expectations JSON 可按视频文件名覆盖，例如：
{"camera_B_20260923_011428.avi": "unload", "sample.part.avi": "ignore"}
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path


DEFAULT_RESULTS_DIR = Path(r"E:\youyan\test_dataset\9-24测试视频6")
PHASE_LABELS = {"unload": "下料", "load": "上料"}
EXPECTATIONS = {"auto": ("unload", "load"), "both": ("unload", "load"),
                "unload": ("unload",), "load": ("load",), "ignore": ()}
FINISHED_STATUSES = {"hatch_closed", "end_of_stream"}
RESULT_LABELS = ("通过", "异常", "待复核", "运行失败", "结果缺失", "报告损坏", "已忽略")
REPORT_FILES = {"summary.json", "group_process_report.json", "batch_error.txt"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sequence_text(sequence):
    return " → ".join(f"S{slot}" for slot in sequence) or "未记录"


def discover_jobs(root):
    """合并批次清单与结果目录，失败且未创建目录的视频也不会漏掉。"""
    jobs = {}
    batch_file = root / "batch_results.csv"
    if batch_file.exists():
        with batch_file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                folder, video = row.get("source_folder", ""), row.get("video_name", "")
                if not video:
                    continue
                result_dir = (root / folder / Path(video).stem).resolve()
                if not result_dir.is_relative_to(root):
                    raise ValueError(f"批次记录的结果目录超出输入目录：{folder}/{video}")
                jobs[result_dir] = {"result_dir": result_dir, "video": video,
                                    "batch_status": row.get("status", ""),
                                    "batch_error": row.get("error", "")}
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {"regression_runs", "evaluation_summary"})
        if REPORT_FILES.intersection(files):
            result_dir = Path(directory).resolve()
            jobs.setdefault(result_dir, {"result_dir": result_dir, "video": result_dir.name,
                                         "batch_status": "", "batch_error": ""})
            dirs[:] = []  # 不把单视频附带的回归结果算作本批视频。
    return sorted(jobs.values(), key=lambda item: str(item["result_dir"]).casefold())


def has_phase_activity(report):
    return any(group.get("observed") or group.get("sequence") or group.get("completed")
               or any(group.get("slot_completed") or []) for group in report.get("groups", []))


def check_sequences(reports, expected="auto", group_count=5, *, load_observed=False):
    phases = EXPECTATIONS[expected]
    if (expected == "auto" and has_phase_activity(reports.get("unload", {}))
            and not (load_observed or has_phase_activity(reports.get("load", {})))):
        phases = ("unload",)
    indexed = {}
    global_issues = []
    for phase in phases:
        groups = reports.get(phase, {}).get("groups", [])
        indexed[phase] = {}
        for group in groups:
            gid = int(group["group_id"])
            if gid in indexed[phase]:
                global_issues.append(f"{PHASE_LABELS[phase]}重复报告G{gid}")
            indexed[phase][gid] = group
            if group.get("observed") and gid not in range(1, group_count + 1):
                global_issues.append(f"{PHASE_LABELS[phase]}出现预期之外的G{gid}")
    details = []
    for gid in range(1, group_count + 1):
        issues, uncertain = [], []
        pair = {phase: indexed[phase].get(gid, {}) for phase in phases}
        sequences = {phase: group.get("sequence", []) for phase, group in pair.items()}
        for phase, group in pair.items():
            label, sequence = PHASE_LABELS[phase], sequences[phase]
            if not isinstance(sequence, list):
                raise ValueError(f"G{gid}{label}sequence应为列表")
            if not group.get("observed"):
                (uncertain if expected == "auto" else issues).append(f"{label}未识别到该组")
                continue
            if len(sequence) != 4 or sorted(sequence) != [1, 2, 3, 4]:
                issues.append(f"{label}漏槽、重复槽或槽号无效")
            if not group.get("completed"):
                issues.append(f"{label}未完成")
            if phases == ("unload",) and group.get("order_result") == "fail":
                issues.append(f"{label}顺序核验未通过")
            slots = group.get("slot_completed")
            if slots is not None and (len(slots) != 4 or not all(slots)):
                issues.append(f"{label}完成矩阵未满4/4")
        if len(phases) == 2 and all(pair[p].get("observed") for p in phases):
            if sequences["unload"] != sequences["load"]:
                issues.append("上下料原槽号顺序不一致")
        details.append({"group_id": gid,
                        "unload_sequence": sequences.get("unload", []),
                        "load_sequence": sequences.get("load", []),
                        "status": "异常" if issues else "待复核" if uncertain else "通过",
                        "issues": issues, "review_reasons": uncertain})
    status = ("异常" if global_issues or any(g["issues"] for g in details) else
              "无法完整核验" if any(g["review_reasons"] for g in details) else "通过")
    return {"status": status, "groups": details, "issues": global_issues, "phases": list(phases)}


def evaluate_job(job, expected="auto", group_count=5):
    folder = job["result_dir"]
    result = {"video": job["video"], "result_dir": str(folder), "expected_phases": expected,
              "status": "结果缺失", "sequence_status": "无法完整核验", "end_status": "",
              "issues": [], "review_reasons": [], "groups": [], "alarms": [],
              "alarm_count": 0, "unload_completed": 0, "load_completed": 0,
              "filled_count": None, "required_count": None, "weights": ""}
    if expected == "ignore":
        return dict(result, status="已忽略")
    summary_path, report_path = folder / "summary.json", folder / "group_process_report.json"
    if not summary_path.exists() and not report_path.exists():
        error_file = folder / "batch_error.txt"
        if job.get("batch_status") == "failed" or error_file.exists():
            error = job.get("batch_error") or (error_file.read_text(encoding="utf-8-sig")
                                               if error_file.exists() else "批次记录为运行失败，但未提供错误详情")
            return dict(result, status="运行失败", issues=[error.strip()])
        return dict(result, issues=["未找到summary.json或group_process_report.json"])
    try:
        summary = read_json(summary_path) if summary_path.exists() else {}
        reports = (read_json(report_path) if report_path.exists()
                   else summary.get("group_process_reports", {}))
        if "phase" in reports and "groups" in reports:
            reports = {reports["phase"]: reports}
        if not isinstance(reports, dict) or not reports:
            raise ValueError("缺少结构化工序报告")
        result["end_status"] = summary.get("status", "unknown")
        result["weights"] = summary.get("weights", "")
        fullness = summary.get("loading_fullness_report")
        if fullness is None and (folder / "loading_fullness_report.json").exists():
            fullness = read_json(folder / "loading_fullness_report.json")
        load_observed = (any(event.get("phase") == "load" for event in summary.get("events", []))
                         or bool(fullness and (has_phase_activity(fullness)
                                               or fullness.get("confirmed_filled_count", 0))))
        check = check_sequences(reports, expected, group_count, load_observed=load_observed)
        result.update(sequence_status=check["status"], groups=check["groups"],
                      evaluated_phases=check["phases"])
        result["issues"].extend(check["issues"])
        for phase in PHASE_LABELS:
            result[phase + "_completed"] = sum(
                bool(g.get("completed")) for g in reports.get(phase, {}).get("groups", [])
                if int(g["group_id"]) in range(1, group_count + 1))
        alarms = summary.get("operation_alarms")
        if alarms is None:
            result["review_reasons"].append("缺少流程报警数据")
            alarms = []
        if not isinstance(alarms, list) or any(not isinstance(alarm, dict) for alarm in alarms):
            raise ValueError("流程报警数据应为对象列表")
        result["alarms"], result["alarm_count"] = alarms, len(alarms)
        if alarms:
            result["review_reasons"].append(f"有{len(alarms)}条流程报警，需复核真伪")
        if fullness and "load" in check["phases"]:
            result["filled_count"] = fullness.get("confirmed_filled_count")
            result["required_count"] = fullness.get("required_slot_count")
            if fullness.get("started") and fullness.get("finalized") and not fullness.get("all_filled"):
                observed_incomplete = any(g.get("observed") and not g.get("all_filled")
                                          for g in fullness.get("groups", []))
                uncertain_fullness = expected == "auto" and not observed_incomplete
                target = result["review_reasons"] if uncertain_fullness else result["issues"]
                target.append("关门时上料满槽核验未通过" +
                              ("，需先确认未观测组是否在视频中实际上料" if uncertain_fullness else ""))
            elif fullness.get("started") and not fullness.get("finalized"):
                result["review_reasons"].append("上料最终满槽核验尚未结束")
        if result["end_status"] not in FINISHED_STATUSES:
            result["review_reasons"].append(f"视频未完整处理或结束状态未知：{result['end_status']}")
        if summary.get("start_frame", 0) or summary.get("end_frame_exclusive") is not None:
            result["review_reasons"].append("本结果仅处理了指定视频片段")
        if result["issues"] or check["status"] == "异常":
            result["status"] = "异常"
        elif result["review_reasons"] or check["status"] != "通过":
            result["status"] = "待复核"
        else:
            result["status"] = "通过"
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        result.update(status="报告损坏", issues=[f"{type(exc).__name__}: {exc}"])
    return result


def all_reasons(result):
    reasons = [*result["issues"], *result["review_reasons"]]
    for group in result["groups"]:
        reasons.extend(f"G{group['group_id']}：{reason}" for reason in
                       [*group["issues"], *group["review_reasons"]])
    return reasons


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def write_outputs(output, root, records, group_count):
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter(r["status"] for r in records)
    report = {"results_dir": str(root), "created_at": datetime.now().astimezone().isoformat(),
              "video_count": len(records), "counts": dict(counts), "videos": records}
    (output / "video_evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output / "video_evaluation_summary.csv",
              ["视频", "结论", "原槽号顺序核验", "结束状态", "下料完成组数", "上料完成组数",
               "满槽数", "要求满槽数", "报警数", "预期工序", "原因", "模型", "结果目录"],
              [[r["video"], r["status"], r["sequence_status"], r["end_status"],
                r["unload_completed"], r["load_completed"], r["filled_count"], r["required_count"],
                r["alarm_count"], r["expected_phases"], "；".join(all_reasons(r)),
                r["weights"], r["result_dir"]] for r in records])
    write_csv(output / "video_evaluation_groups.csv",
              ["视频", "组号", "下料原槽号顺序", "上料原槽号顺序", "结论", "原因"],
              [[r["video"], g["group_id"], sequence_text(g["unload_sequence"]),
                sequence_text(g["load_sequence"]), g["status"],
                "；".join([*g["issues"], *g["review_reasons"]])]
               for r in records for g in r["groups"]])
    lines = ["批量视频流程报告核验汇总", f"结果目录：{root}", f"视频数：{len(records)}",
             "；".join(f"{label} {counts[label]}" for label in RESULT_LABELS),
             "通过标准：预期组均完整、每组S1–S4各一次；完整上下料要求原槽号顺序完全相同，且无待复核项。",
             "仅依据已有报告判断一致性，不代表对照人工真值的检测准确率。",
             "auto模式下仅有下料记录时按仅下料核验；出现上料记录后检查完整上下料。缺少整组仍需复核。",
             "可用--expected-phases both强制要求完整上下料，或用--expectations逐视频配置。", ""]
    for r in records:
        filled = (f"{r['filled_count']}/{r['required_count']}" if r["filled_count"] is not None else "未提供")
        lines.extend([f"[{r['status']}] {r['video']}",
                      f"  下料 {r['unload_completed']}/{group_count}组；上料 {r['load_completed']}/{group_count}组；"
                      f"满槽 {filled}；报警 {r['alarm_count']}条；结束 {r['end_status']}"])
        lines.extend(f"  {reason}" for reason in all_reasons(r))
        for g in r["groups"]:
            lines.append(f"  G{g['group_id']} [{g['status']}] 下料 {sequence_text(g['unload_sequence'])}；"
                         f"上料 {sequence_text(g['load_sequence'])}")
        for alarm in r["alarms"]:
            lines.append(f"  报警 {alarm.get('at', '?')}s：{alarm.get('message', alarm.get('headline', str(alarm)))}")
        lines.extend([f"  结果目录：{r['result_dir']}", ""])
    (output / "video_evaluation_report.txt").write_text("\n".join(lines), encoding="utf-8-sig")
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-phases", choices=["auto", "both", "unload", "load"], default="auto")
    parser.add_argument("--expectations", type=Path, help="按视频文件名配置auto/both/unload/load/ignore的JSON")
    parser.add_argument("--groups", type=int, default=5)
    args = parser.parse_args(argv)
    root = args.results_dir.expanduser().resolve()
    if not root.is_dir() or args.groups < 1:
        parser.error("结果目录须存在，组数须大于0")
    overrides = read_json(args.expectations) if args.expectations else {}
    if not isinstance(overrides, dict) or any(not isinstance(v, str) or v not in EXPECTATIONS
                                              for v in overrides.values()):
        parser.error("expectations须为视频名称到auto/both/unload/load/ignore的映射")
    jobs = discover_jobs(root)
    if not jobs:
        parser.error("未找到检测结果或批次清单")
    used, records = set(), []
    for job in jobs:
        candidates = (job["result_dir"].relative_to(root).as_posix(), job["video"],
                      Path(job["video"]).stem, job["result_dir"].name)
        key = next((key for key in candidates if key in overrides), None)
        if key is not None:
            used.add(key)
        records.append(evaluate_job(job, overrides[key] if key is not None else args.expected_phases, args.groups))
    output = (args.output_dir or root / "evaluation_summary").expanduser().resolve()
    counts = write_outputs(output, root, records, args.groups)
    for r in records:
        scope = "仅下料；" if r.get("evaluated_phases") == ["unload"] else ""
        print(f"[{r['status']}] {r['video']}：{scope}顺序{r['sequence_status']}；"
              f"下料{r['unload_completed']}/{args.groups}组，上料{r['load_completed']}/{args.groups}组；报警{r['alarm_count']}条")
        for reason in all_reasons(r):
            print(f"  {reason}")
    print("\n共" + str(len(records)) + "个视频：" + "；".join(f"{k}{counts[k]}" for k in RESULT_LABELS))
    print(f"汇总已保存：{output}")
    if set(overrides) - used:
        print("未匹配到视频的配置：" + "、".join(sorted(set(overrides) - used)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
