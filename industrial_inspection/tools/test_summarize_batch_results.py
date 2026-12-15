import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from industrial_inspection.tools.summarize_batch_results import (
    check_sequences, discover_jobs, evaluate_job, main,
)


def reports(sequence=(2, 1, 3, 4)):
    return {phase: {"groups": [dict(group_id=gid, observed=True, completed=True,
                                  slot_completed=[1]*4, sequence=list(sequence), order_result="pass")
                              for gid in range(1, 6)]} for phase in ("unload", "load")}


def summary():
    return {"status": "hatch_closed", "group_process_reports": reports(), "operation_alarms": [],
            "loading_fullness_report": {"started": True, "finalized": True, "all_filled": True,
                                        "confirmed_filled_count": 20, "required_slot_count": 20}}


class SequenceTests(unittest.TestCase):
    def test_complete_equal_original_sequences_pass(self):
        self.assertEqual(check_sequences(reports())["status"], "通过")

    def test_cyclic_shift_fails_even_when_both_order_results_pass(self):
        r = reports()
        r["load"]["groups"][3]["sequence"] = [1, 3, 4, 2]
        check = check_sequences(r)
        self.assertEqual(check["status"], "异常")
        self.assertIn("上下料原槽号顺序不一致", check["groups"][3]["issues"])

    def test_duplicate_slot_fails_even_with_full_completion_matrix(self):
        self.assertEqual(check_sequences(reports((3, 3, 2, 1)))["status"], "异常")

    def test_unload_only_passes_in_auto_but_explicit_both_still_requires_load(self):
        r = reports()
        del r["load"]
        self.assertEqual(check_sequences(r)["status"], "通过")
        self.assertEqual(check_sequences(r)["phases"], ["unload"])
        self.assertEqual(check_sequences(r, "both")["status"], "异常")
        self.assertEqual(check_sequences(r, "unload")["status"], "通过")

    def test_unobserved_loading_placeholders_do_not_require_loading(self):
        r = reports()
        for group in r["load"]["groups"]:
            group.update(observed=False, completed=False, slot_completed=[0]*4, sequence=[])
        self.assertEqual(check_sequences(r)["status"], "通过")

    def test_partial_loading_is_not_downgraded_to_unload_only(self):
        r = reports()
        r["load"]["groups"] = r["load"]["groups"][:1]
        self.assertEqual(check_sequences(r)["status"], "无法完整核验")
        self.assertEqual(check_sequences(r)["phases"], ["unload", "load"])

    def test_unload_only_with_wrong_order_or_missing_group_cannot_pass(self):
        r = {"unload": reports()["unload"]}
        r["unload"]["groups"][0]["order_result"] = "fail"
        self.assertEqual(check_sequences(r)["status"], "异常")
        r["unload"]["groups"][0]["order_result"] = "pass"
        r["unload"]["groups"].pop()
        self.assertEqual(check_sequences(r)["status"], "无法完整核验")

    def test_missing_fifth_group_is_not_silently_ignored(self):
        r = reports()
        for report in r.values():
            report["groups"].pop()
        self.assertEqual(check_sequences(r, "both")["status"], "异常")

    def test_duplicate_group_id_is_not_silently_overwritten(self):
        r = reports()
        r["load"]["groups"].append(r["load"]["groups"][0].copy())
        self.assertEqual(check_sequences(r)["status"], "异常")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "event" / "camera_B_sample"
        self.folder.mkdir(parents=True)
        self.job = dict(result_dir=self.folder, video="camera_B_sample.avi")

    def save(self, value):
        (self.folder / "summary.json").write_text(json.dumps(value), encoding="utf-8")

    def test_report_pass_requires_sequence_check_and_no_unresolved_alarm(self):
        s = summary()
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "通过")
        s["operation_alarms"] = [{"at": 12, "message": "需人工判断的报警"}]
        self.save(s)
        r = evaluate_job(self.job)
        self.assertEqual((r["status"], r["sequence_status"]), ("待复核", "通过"))

    def test_twenty_filled_slots_cannot_hide_sequence_error(self):
        s = summary()
        s["group_process_reports"]["load"]["groups"][0]["sequence"] = [1, 2, 3, 4]
        self.save(s)
        r = evaluate_job(self.job)
        self.assertEqual((r["filled_count"], r["status"]), (20, "异常"))

    def test_absent_load_does_not_become_failure_only_because_door_report_expects_twenty(self):
        s = summary()
        del s["group_process_reports"]["load"]
        s["loading_fullness_report"].update(all_filled=False, confirmed_filled_count=0,
                                            groups=[dict(observed=False, all_filled=False)])
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "通过")
        self.assertEqual(evaluate_job(self.job)["evaluated_phases"], ["unload"])
        self.assertEqual(evaluate_job(self.job, "both")["status"], "异常")
        self.assertEqual(evaluate_job(self.job, "unload")["status"], "通过")

    def test_loading_evidence_outside_phase_report_prevents_unload_only_pass(self):
        for evidence in ("event", "fullness"):
            with self.subTest(evidence=evidence):
                s = summary()
                del s["group_process_reports"]["load"]
                s["loading_fullness_report"] = {"started": True, "finalized": True,
                    "all_filled": False, "confirmed_filled_count": 0, "groups": []}
                if evidence == "event":
                    s["events"] = [{"phase": "load", "action": "load"}]
                else:
                    s["loading_fullness_report"]["groups"] = [dict(observed=True, all_filled=False)]
                self.save(s)
                result = evaluate_job(self.job)
                self.assertNotEqual(result["status"], "通过")
                self.assertEqual(result["evaluated_phases"], ["unload", "load"])

    def test_unload_only_alarms_and_partial_processing_still_require_review(self):
        s = summary()
        del s["group_process_reports"]["load"]
        s["loading_fullness_report"] = {"started": True, "finalized": False,
                                      "confirmed_filled_count": 0, "groups": []}
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "通过")
        s["operation_alarms"] = [{"message": "下料异常"}]
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "待复核")
        s["operation_alarms"] = []
        s["status"] = "frame_limit"
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "待复核")

    def test_failed_video_without_result_directory_stays_in_summary(self):
        r = evaluate_job(dict(result_dir=self.root / "missing", video="failed.avi",
                              batch_status="failed", batch_error="ROI aspect ratio changed"))
        self.assertEqual(r["status"], "运行失败")
        self.assertIn("ROI", r["issues"][0])

    def test_corrupt_report_does_not_abort_the_batch(self):
        (self.folder / "summary.json").write_text("{", encoding="utf-8")
        self.assertEqual(evaluate_job(self.job)["status"], "报告损坏")

    def test_frame_limited_result_cannot_pass(self):
        s = summary()
        s["status"] = "frame_limit"
        self.save(s)
        self.assertEqual(evaluate_job(self.job)["status"], "待复核")

    def test_report_only_without_end_status_is_marked_for_review(self):
        (self.folder / "group_process_report.json").write_text(json.dumps(reports()), encoding="utf-8-sig")
        self.assertEqual(evaluate_job(self.job)["status"], "待复核")

    def test_discovery_includes_failed_manifest_jobs_and_skips_attached_regressions(self):
        self.save(summary())
        nested = self.folder / "regression_runs" / "other"
        nested.mkdir(parents=True)
        (nested / "summary.json").write_text("{}", encoding="utf-8")
        with (self.root / "batch_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["source_folder", "video_name", "status", "error"])
            w.writeheader()
            w.writerow(dict(source_folder="event", video_name="camera_B_sample.avi", status="completed"))
            w.writerow(dict(source_folder="event2", video_name="failed.avi", status="failed", error="ROI"))
        jobs = discover_jobs(self.root)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(sum(evaluate_job(j)["status"] == "运行失败" for j in jobs), 1)

    def test_main_writes_video_and_group_reports_without_changing_original(self):
        self.save(summary())
        original = (self.folder / "summary.json").read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--results-dir", str(self.root)]), 0)
        output = self.root / "evaluation_summary"
        report = json.loads((output / "video_evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["counts"], {"通过": 1})
        with (output / "video_evaluation_groups.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 5)
        self.assertEqual((self.folder / "summary.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
