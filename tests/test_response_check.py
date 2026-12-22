"""The post-quantization response check: probing, choosing, scoring, gating.

Offline by construction, like the rest of the suite. The generation path is
exercised through the real `native_common._server` with its existing seams
(port, spawn, urlopen) faked, so the request shape and the answer parsing are
covered without a model or a build.
"""
import json
from pathlib import Path

import pytest

from agentquantix import config
from agentquantix.pipeline import response_check as rc
from agentquantix.pipeline import run
from agentquantix.pipeline.job import Job, Status


SYSINFO = {
    "fast_memory_gb": 16.0,
    "ram_total_gb": 16.0,
    "ram_available_gb": 12.0,
    "vram_total_gb": 4.0,
    "vram_free_gb": 4.0,
    "gpus": [{"name": "TestGPU", "vram_total_gb": 4.0}],
    "cpu": {"name": "Test CPU", "logical_cores": 8, "physical_cores": 4},
    "disk_free_gb": 100.0,
}

META = {"architecture": "llama", "block_count": 32, "embedding_length": 4096,
        "head_count": 32, "head_count_kv": 8, "context_length": 8192}


# =====================================================
# risk, hosting, table
# =====================================================
def test_drift_risk_separates_low_bit_from_near_lossless():
    assert rc.drift_risk("Q2_K")[0] == "high"
    assert rc.drift_risk("IQ1_S")[0] == "high"
    assert rc.drift_risk("Q4_K_M")[0] == "medium"
    assert rc.drift_risk("Q8_0")[0] == "low"
    assert "imatrix" in rc.drift_risk("IQ2_M")[1]
    assert rc.drift_risk("Q8_0")[1] == ""


def test_hosting_counts_kv_cache_and_respects_the_budget():
    small = rc.hosting("Q4_K_M", sysinfo=SYSINFO, size_gb=4.0, meta=META)
    assert small["supported"] and not small["kv_estimated"]
    # 32 layers x 8 kv heads x 128 dim x 2 (K and V) x 4096 ctx x 2 bytes.
    assert small["kv_cache_gb"] == pytest.approx(0.5, abs=0.01)

    estimated = rc.hosting("Q4_K_M", sysinfo=SYSINFO, size_gb=4.0)
    assert estimated["kv_estimated"]
    assert estimated["kv_cache_gb"] == pytest.approx(4.0 * rc.KV_FALLBACK_RATIO, abs=0.01)

    huge = rc.hosting("Q8_0", sysinfo=SYSINFO, size_gb=40.0, meta=META)
    assert not huge["supported"]
    assert "only" in huge["reason"]


def test_unknown_memory_is_never_reported_as_supported():
    verdict = rc.hosting("Q4_K_M", sysinfo={"fast_memory_gb": 0}, size_gb=1.0)
    assert not verdict["supported"]
    assert verdict["reason"] == "machine memory unknown"


def test_table_recommends_only_high_drift_quants_the_machine_can_host():
    assessment = {"params": 7_000_000_000, "quant_sizes_gb": {"Q8_0": 40.0}}
    rows = rc.quant_table(["Q2_K", "Q4_K_M", "Q8_0"], assessment=assessment,
                          sysinfo=SYSINFO)
    by_quant = {row["quant"]: row for row in rows}
    assert by_quant["Q2_K"]["recommended"] and by_quant["Q2_K"]["hostable"]
    assert not by_quant["Q4_K_M"]["recommended"]
    assert not by_quant["Q8_0"]["hostable"]
    assert "Q8_0" not in rc.parse_selection("recommended", rows)
    assert rc.parse_selection("all", rows) == ["Q2_K", "Q4_K_M", "Q8_0"]


def test_selection_accepts_numbers_names_and_reports_unknowns():
    rows = rc.quant_table(["Q2_K", "Q4_K_M", "Q8_0"],
                          assessment={"params": 7_000_000_000}, sysinfo=SYSINFO)
    assert rc.parse_selection("", rows) == []
    assert rc.parse_selection("1,3", rows) == ["Q2_K", "Q8_0"]
    assert rc.parse_selection("q4_k_m", rows) == ["Q4_K_M"]
    assert rc.parse_selection("Q2_K, Q2_K", rows) == ["Q2_K"]
    assert rc.parse_selection("Q2_K, nope", rows) == ["Q2_K", "?nope"]


# =====================================================
# scoring and comparison
# =====================================================
@pytest.mark.parametrize("case_id,answer,passed", [
    ("arith-add", "42", True),
    ("arith-add", "43", False),
    ("arith-add", "no number here", False),
    ("uppercase", "HELLO", True),
    ("uppercase", "hello", False),
    ("list-three", "red, green, blue", True),
    ("list-three", "red, green", False),
    ("json", '{"a": 1, "b": 2}', True),
    ("json", '{"a": 1, "b": 3}', False),
    ("json", "a=1 b=2", False),
    ("yesno", "yes", True),
    ("yesno", "no", False),
])
def test_every_check_type_scores_its_answer(case_id, answer, passed):
    case = next(c for c in rc.BUILTIN_SUITE if c["id"] == case_id)
    assert rc.score(case, answer)[0] is passed


def test_comparison_reports_the_sharper_direction():
    cases = rc.BUILTIN_SUITE[:2]
    reference = [{"id": "arith-add", "answer": "42"},
                 {"id": "arith-mul", "answer": "wrong"}]
    quant = [{"id": "arith-add", "answer": "41"},
             {"id": "arith-mul", "answer": "156"}]
    summary = rc.compare(cases, quant, reference)
    assert summary["wins"] == 1 and summary["losses"] == 1
    assert summary["verdict"] == "matches" and "hold" not in summary

    sharper = rc.compare(cases, [{"id": "arith-add", "answer": "42"},
                                 {"id": "arith-mul", "answer": "156"}], reference)
    assert sharper["wins"] == 1 and sharper["losses"] == 0
    assert sharper["verdict"] == "sharper" and "hold" not in sharper


def test_a_regression_is_reported_and_never_blocks():
    cases = rc.BUILTIN_SUITE[:2]
    reference = [{"id": "arith-add", "answer": "42"},
                 {"id": "arith-mul", "answer": "156"}]
    quant = [{"id": "arith-add", "answer": "41"},
             {"id": "arith-mul", "answer": "156"}]
    summary = rc.compare(cases, quant, reference)
    assert summary["losses"] == 1 and summary["wins"] == 0
    assert summary["verdict"] == "regressed"
    assert "hold" not in summary


def test_without_a_reference_the_suite_still_scores():
    cases = rc.BUILTIN_SUITE[:2]
    summary = rc.compare(cases, [{"id": "arith-add", "answer": "42"},
                                 {"id": "arith-mul", "answer": "no"}])
    assert summary["verdict"] == "no-reference"
    assert summary["passed"] == 1 and summary["reference_total"] == 0
    assert "hold" not in summary


def test_a_custom_suite_can_extend_the_built_in_one(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"include_builtin": True, "cases": [
        {"id": "mine", "prompt": "Say hi\nAnswer:",
         "check": {"type": "contains", "value": "hi"}},
        {"id": "arith-add", "prompt": "Compute 2 + 2. Answer with only the number.\nAnswer:",
         "check": {"type": "number", "value": 4}}]}), encoding="utf-8")
    cases = rc.suite_cases(str(path))
    ids = [case["id"] for case in cases]
    assert "mine" in ids
    assert len(ids) == len(rc.BUILTIN_SUITE) + 1        # one override, one addition
    assert next(case for case in cases if case["id"] == "arith-add")["check"]["value"] == 4


def test_a_custom_suite_is_validated(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"cases": [
        {"id": "one", "prompt": "Say hi\nAnswer:", "check": {"type": "contains", "value": "hi"}}]}),
        encoding="utf-8")
    assert rc.suite_cases(str(path))[0]["id"] == "one"

    path.write_text(json.dumps({"cases": [{"id": "bad", "prompt": "x"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported check"):
        rc.suite_cases(str(path))


# =====================================================
# hosting a model and asking it
# =====================================================
class _Response:
    def __init__(self, payload=None, status=200):
        self._payload = payload
        self.status = status

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Process:
    def __init__(self):
        self.terminated = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.terminated = True


def test_generation_posts_deterministic_completions_and_parses_answers(tmp_path):
    calls, process = [], _Process()

    def open_url(target, timeout=None):
        if isinstance(target, str):                 # the /health poll
            return _Response(status=200)
        calls.append(json.loads(target.data.decode("utf-8")))
        return _Response({"content": " 42 "})

    results = rc.generate("llama-server", tmp_path / "model.gguf",
                          rc.BUILTIN_SUITE[:1], root=tmp_path,
                          open_url=open_url, spawn=lambda *a, **k: process,
                          free_port_fn=lambda: 4321)
    assert results[0]["answer"] == "42"
    assert results[0]["error"] is None
    assert calls[0]["temperature"] == 0.0 and calls[0]["seed"] == rc.SEED
    assert calls[0]["n_predict"] == rc.BUILTIN_SUITE[0]["max_tokens"]
    assert process.terminated


def test_a_failed_request_is_recorded_rather_than_raised(tmp_path):
    def open_url(target, timeout=None):
        if isinstance(target, str):
            return _Response(status=200)
        raise OSError("connection reset")

    results = rc.generate("llama-server", tmp_path / "model.gguf",
                          rc.BUILTIN_SUITE[:1], root=tmp_path,
                          open_url=open_url, spawn=lambda *a, **k: _Process(),
                          free_port_fn=lambda: 4321)
    assert results[0]["answer"] == ""
    assert "connection reset" in results[0]["error"]


# =====================================================
# the plan object
# =====================================================
def _job(tmp_path, quants=("Q4_0",)):
    job = Job("org/Demo", "Demo", "owner/Demo-GGUF", list(quants))
    job.assessment = {"params": 7_000_000_000,
                      "quant_sizes_gb": {q: 1.0 for q in quants}}
    return job


def test_prepare_asks_once_and_records_what_was_chosen(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "compute_profile", lambda: dict(SYSINFO))
    monkeypatch.setattr(rc, "resolve_binary",
                        lambda llama_dir: (tmp_path / "llama-server", "checkout"))
    asked = []

    def ask(rows, profile):
        asked.append([row["quant"] for row in rows])
        return True, "1"

    check = rc.ResponseCheck(ask=ask, log=lambda *args: None)
    check.prepare([_job(tmp_path, ("Q4_0", "Q8_0"))], llama_dir=None)
    assert asked == [["Q4_0", "Q8_0"]]
    assert check.chosen["Demo"] == ["Q4_0"]
    assert check.wants(_job(tmp_path), "Q4_0")
    assert not check.wants(_job(tmp_path), "Q8_0")


def test_declining_the_prompt_disables_the_check(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "compute_profile", lambda: dict(SYSINFO))
    monkeypatch.setattr(rc, "resolve_binary", lambda llama_dir: (None, None))
    check = rc.ResponseCheck(ask=lambda rows, profile: (False, ""),
                             log=lambda *args: None)
    check.prepare([_job(tmp_path)], llama_dir=None)
    assert check.enabled is False
    assert not check.wants(_job(tmp_path), "Q4_0")


def test_a_tool_that_cannot_prompt_never_enables_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "compute_profile", lambda: dict(SYSINFO))
    monkeypatch.setattr(rc, "resolve_binary", lambda llama_dir: (None, None))
    check = rc.ResponseCheck(log=lambda *args: None)
    check.prepare([_job(tmp_path)], llama_dir=None)
    assert check.enabled is False and check.decided


def test_an_explicit_selection_is_filtered_to_this_job(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "compute_profile", lambda: dict(SYSINFO))
    monkeypatch.setattr(rc, "resolve_binary", lambda llama_dir: (None, None))
    check = rc.ResponseCheck(enabled=True, quants=("Q4_0", "Q9_NOPE"),
                             log=lambda *args: None)
    check.prepare([_job(tmp_path, ("Q4_0", "Q8_0"))], llama_dir=None)
    assert check.chosen["Demo"] == ["Q4_0"]


# =====================================================
# the pipeline hook
# =====================================================
@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TEMP_DIR", tmp_path)
    monkeypatch.setattr(config, "DELETE_AFTER_UPLOAD", True)
    monkeypatch.setattr(run.transfer, "pin", lambda *args: None)
    monkeypatch.setattr(run.time, "sleep", lambda *args: None)
    monkeypatch.setattr(run.sanity, "unloadable_reason", lambda *args: None)
    monkeypatch.setattr(run.imatrix_mod, "build", lambda *args: (True, [], None))
    monkeypatch.setattr(run.source_mod, "ensure_bf16",
                        lambda job, *args: job.bf16_path.write_bytes(b"source"))
    job = Job("org/Demo", "Demo", "owner/Demo-GGUF", ["Q4_0", "Q8_0"])

    class Api:
        remote = {job.bf16_path.name}
        uploads = []

        def list_repo_files(self, **kwargs):
            return sorted(self.remote)

        def create_repo(self, **kwargs):
            pass

        def upload_file(self, **kwargs):
            self.uploads.append(kwargs["path_in_repo"])
            self.remote.add(kwargs["path_in_repo"])

    api = Api()
    monkeypatch.setattr(run, "HfApi", lambda **kwargs: api)
    monkeypatch.setattr(run.build_mod, "run",
                        lambda cmd: Path(cmd[2]).write_bytes(b"quant"))
    return job, api, tmp_path


def _stub_check(job, order, *, verdict="sharper"):
    check = rc.ResponseCheck(enabled=True, quants=("Q4_0",),
                             decided=True, chosen={job.base_name: ["Q4_0"]},
                             profile=dict(SYSINFO), log=lambda *args: None)

    def fake_check(job_arg, quant, path, *, root):
        order.append(("check", quant, path.exists()))
        summary = {"verdict": verdict, "passed": 1, "total": 2}
        return {"quant": quant, "path": str(path), "reference": None,
                "summary": summary, "error": None}

    check.check = fake_check
    check.write_records = lambda job_arg, records: job_arg.work_dir / "response-checks"
    return check


def test_a_chosen_quant_is_checked_before_it_is_uploaded(harness):
    job, api, root = harness
    order = []
    check = _stub_check(job, order)
    original = api.upload_file

    def upload(**kwargs):
        order.append(("upload", kwargs["path_in_repo"]))
        original(**kwargs)

    api.upload_file = upload
    result = run.process(job, root, "quantizer", "imatrix",
                         run.RunOptions(sequential=True), response_check=check)

    assert order[0][0] == "check"
    assert order[0][2] is True                      # the file exists to be checked
    assert ("upload", job.quant_path("Q4_0").name) in order
    assert order.index(("upload", job.quant_path("Q4_0").name)) > 0
    assert result["response_checks"] == [{"quant": "Q4_0", "verdict": "sharper",
                                          "passed": 1, "total": 2, "error": None}]
    assert not result["failures"]
    assert job.quant_path("Q4_0").name in Status(job.status_file).load()["checked"]


def test_a_regressed_quant_is_reported_and_still_uploaded(harness):
    job, api, root = harness
    order = []
    check = _stub_check(job, order, verdict="regressed")
    result = run.process(job, root, "quantizer", "imatrix",
                         run.RunOptions(sequential=True), response_check=check)

    assert job.quant_path("Q4_0").name in api.uploads
    assert job.quant_path("Q8_0").name in api.uploads
    assert not result["failures"]
    assert result["response_checks"][0]["verdict"] == "regressed"


def test_a_resumed_run_does_not_check_the_same_quant_twice(harness):
    job, api, root = harness
    order = []
    check = _stub_check(job, order)
    run.process(job, root, "quantizer", "imatrix", run.RunOptions(sequential=True),
                response_check=check)
    assert len(order) == 1
    job.quants = ["Q4_0"]                            # resume with the same record
    api.uploads.clear()
    run.process(job, root, "quantizer", "imatrix", run.RunOptions(sequential=True),
                response_check=check)
    assert len(order) == 1                           # status.json said it was done


def test_plan_preview_reports_availability_without_breaking_planning(tmp_path, monkeypatch):
    from agentquantix import actions
    monkeypatch.setattr(rc, "compute_profile", lambda: dict(SYSINFO))
    monkeypatch.setattr(rc, "resolve_binary", lambda llama_dir: (None, None))
    preview = actions._response_check_preview([_job(tmp_path)])
    assert preview["available"] is False
    assert preview["jobs"]["Demo"][0]["quant"] == "Q4_0"


def test_tool_arguments_map_to_a_check_and_default_to_off():
    from agentquantix.agent import tools as tools_mod
    assert tools_mod._response_check(None) is None
    assert tools_mod._response_check({"enabled": False}) is None
    assert tools_mod._response_check({}) is None
    assert tools_mod._response_check({"enabled": True}).select == "recommended"
    named = tools_mod._response_check({"quants": ["Q4_K_M"]})
    assert named.enabled and named.quants == ("Q4_K_M",)


def test_cli_flags_build_the_check_and_never_ask_with_yes():
    from agentquantix import cli
    args = cli.build_parser().parse_args(["run", "org/Demo", "--yes"])
    quiet = cli._response_check(args, [])
    assert quiet.enabled is None and quiet.ask is None and not quiet.verbose

    args = cli.build_parser().parse_args(
        ["run", "org/Demo", "--yes", "--check-responses"])
    opted_in = cli._response_check(args, [])
    assert opted_in.enabled and opted_in.select == "recommended" and opted_in.ask is None

    args = cli.build_parser().parse_args(
        ["run", "org/Demo", "--yes", "--check-quants", "Q4_K_M,Q8_0"])
    named = cli._response_check(args, [])
    assert named.enabled and named.quants == ("Q4_K_M", "Q8_0")

    args = cli.build_parser().parse_args(["run", "org/Demo", "--yes", "--no-check-responses"])
    assert cli._response_check(args, []) is None


def test_response_check_flags_do_not_apply_to_other_pipelines():
    from agentquantix import cli
    from agentquantix.tasks import VOICE
    args = cli.build_parser().parse_args(["run", "org/Demo", "--check-responses"])
    with pytest.raises(ValueError, match="does not apply"):
        cli._check_applicable(args, VOICE)


def test_status_keeps_kinds_it_did_not_write_itself(tmp_path):
    status = Status(tmp_path / "status.json")
    status.mark("generated", "Demo-Q4_0.gguf")
    status.mark("checked", "Demo-Q4_0.gguf")
    loaded = status.load()
    assert loaded["generated"] == ["Demo-Q4_0.gguf"]
    assert loaded["checked"] == ["Demo-Q4_0.gguf"]
    assert loaded["uploaded"] == []
