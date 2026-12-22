"""Post-quantization response checks: does a quant still answer like the original?

The pipeline already refuses to publish a file llama.cpp cannot open
(`sanity.py`). That is a structural question, answered from the header in
milliseconds. It is not a behavioural one: a Q2_K that loads perfectly can
still answer differently from the model it was cut from - and the interesting
direction is not only worse. A smaller quant sometimes answers *better* on
narrow tasks, because the redundancy quantisation removes is behavioural as
well as numerical. Issue #19 asks for a check that can see both directions.

Shape of the feature:

  * BEFORE quantization, probe the machine and show every planned quant with
    (a) whether this machine could host it for local inference and (b) how
    likely it is to change behaviour at all. Nothing is offered that the
    machine cannot run.
  * The user opts in and picks quants - "all", "recommended", names, numbers.
  * AFTER each chosen quant is generated and BEFORE it is uploaded, host it
    locally, run a small deterministic prompt suite, and compare it against a
    reference: the BF16 source when it fits, otherwise the highest-precision
    quant already on disk.

Three rules keep this from endangering the run it is attached to:

  * It is opt-in. A run that does not ask for it behaves exactly as before.
  * It never raises into the sweep. A check that cannot run records why, and
    the quant is uploaded exactly as it would have been.
  * It reports. A failed check never changes what happens to a file: the quant
    is uploaded exactly as it would have been, with the verdict beside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from pathlib import Path

from .. import config, feasibility, sysprobe
from .sanity import _value

GB = 1024 ** 3

# Context the check asks for. Small on purpose: the suite is short-answer, and
# a 4k window keeps the KV cache from dominating the hosting estimate on a
# machine that could otherwise run the model.
DEFAULT_CONTEXT = 4096

# Same headroom convention feasibility.imatrix_plan uses (0.85 of fast memory),
# so "fits" means the same thing here as it does for the imatrix pass.
BUDGET = 0.85

# KV cache bytes per element (f16) and the fallback used when the header does
# not declare enough to compute it. The fallback is a ratio of weight size,
# which is crude - it is reported as an estimate rather than dressed up.
KV_BYTES_PER_ELEMENT = 2
KV_FALLBACK_RATIO = 0.20

# Compute buffers and allocator slack on top of weights + KV.
OVERHEAD_FIXED_GB = 0.5
OVERHEAD_RATIO = 0.05

SEED = 42
DEFAULT_MAX_TOKENS = 24
REQUEST_TIMEOUT = 600
SERVER_ARGS = ("--no-webui",)


# =====================================================
# WHICH QUANTS ARE WORTH CHECKING
# =====================================================
def drift_risk(quant):
    """('high' | 'medium' | 'low', why) for one quant type.

    Two things drive behavioural change: how few bits each weight keeps, and
    whether the type is shaped by an importance matrix (whose calibration text
    decides what survives). "high" is the low-bit and IQ territory where a
    quant can drift - in either direction - and is what "recommended" selects.
    "medium" is the Q3_K_M/Q4 range people actually download, which drifts
    less but is worth a look when there is compute to spare. Q5 and above are
    close enough to the original that checking them mostly measures noise.
    """
    bpw = config.BPW.get(quant, 4.5)
    if bpw < 3.5:
        level = "high"
    elif bpw < 5.1:
        level = "medium"
    else:
        level = "low"

    notes = []
    if quant in config.IMATRIX_REQUIRED:
        notes.append("needs an imatrix")
    elif quant in config.IMATRIX_GUIDED:
        notes.append("imatrix-guided")
    if quant.startswith("IQ"):
        notes.append("IQ codebook")
    if quant in config.GAP_AFFECTED:
        notes.append("gap-affected")
    return level, ", ".join(notes)


# =====================================================
# MACHINE
# =====================================================
def compute_profile(sysinfo=None):
    """The compute facts a hosting decision needs, from the existing probe.

    `measure_disk=False` because this runs before a sweep and must not write a
    throughput sample into the work tree just to print a table.
    """
    info = sysinfo if sysinfo is not None else sysprobe.probe(measure_disk=False)
    cpu = info.get("cpu") or {}
    llama = info.get("llama") or {}
    return {
        "platform": info.get("platform"),
        "cpu": cpu.get("name"),
        "logical_cores": cpu.get("logical_cores"),
        "physical_cores": cpu.get("physical_cores"),
        "ram_total_gb": info.get("ram_total_gb"),
        "ram_available_gb": info.get("ram_available_gb"),
        "gpus": info.get("gpus") or [],
        "vram_total_gb": info.get("vram_total_gb"),
        "vram_free_gb": info.get("vram_free_gb"),
        "fast_memory_gb": info.get("fast_memory_gb"),
        "disk_free_gb": info.get("disk_free_gb"),
        "backends": info.get("compute_backends") or {},
        "llama_present": bool(llama.get("present")),
    }


def describe_profile(profile):
    gpus = ", ".join(f"{g.get('name')} {g.get('vram_total_gb', 0):.0f} GB"
                     for g in profile.get("gpus") or []) or "none detected"
    cores = profile.get("logical_cores")
    physical = profile.get("physical_cores")
    core_text = f"{cores} logical" + (f" / {physical} physical" if physical else "")
    return "\n".join([
        f"compute    {profile.get('cpu') or 'unknown CPU'}  [{core_text}]",
        f"memory     {profile.get('ram_total_gb')} GB RAM "
        f"({profile.get('ram_available_gb')} GB available), "
        f"GPU {gpus} ({profile.get('vram_free_gb')} GB VRAM free)",
        f"fast mem   {profile.get('fast_memory_gb')} GB "
        f"(available RAM + free VRAM; {int(BUDGET * 100)}% usable)",
    ])


def resolve_binary(llama_dir):
    """(llama-server path, where it came from) or (None, None).

    A fork checkout is built for `llama-quantize` and `llama-imatrix` only, so
    the checkout is checked first and the managed runtime second. Reporting the
    source matters: a check run against a different build than the one that cut
    the quant is a weaker claim, and the record says which it was.
    """
    if llama_dir:
        from . import build as build_mod
        found = build_mod.find_binary(llama_dir, "llama-server")
        if found:
            return Path(found), "checkout"
    try:
        from .. import runtime_control
        handle = runtime_control.handle_for("llama.cpp")
        binaries = getattr(handle, "binaries", None) or {}
        if "llama-server" in binaries:
            return Path(binaries["llama-server"]), "managed runtime"
    except Exception:
        pass
    return None, None


# =====================================================
# HOSTING
# =====================================================
def model_metadata(path):
    """The GGUF header fields a KV-cache estimate needs, or {}."""
    try:
        import gguf
    except ImportError:
        return {}
    try:
        reader = gguf.GGUFReader(str(path))
        architecture = _value(reader.fields.get("general.architecture"))
        if not isinstance(architecture, str) or not architecture:
            return {}

        def get(name):
            value = _value(reader.fields.get(f"{architecture}.{name}"))
            return int(value) if isinstance(value, (int, float)) else 0

        return {
            "architecture": architecture,
            "block_count": get("block_count"),
            "embedding_length": get("embedding_length"),
            "head_count": get("attention.head_count"),
            "head_count_kv": get("attention.head_count_kv"),
            "context_length": get("context_length"),
        }
    except Exception:
        return {}


def kv_cache_gb(meta, context, *, fallback_weights_gb=None):
    """(gigabytes, estimated?) for one context window of KV cache."""
    if meta:
        blocks = meta.get("block_count") or 0
        hidden = meta.get("embedding_length") or 0
        heads = meta.get("head_count") or 0
        kv_heads = meta.get("head_count_kv") or heads
        if blocks and hidden and heads and kv_heads:
            head_dim = hidden / heads
            elements = 2 * blocks * kv_heads * head_dim * context
            return elements * KV_BYTES_PER_ELEMENT / GB, False
    if fallback_weights_gb is not None:
        return fallback_weights_gb * KV_FALLBACK_RATIO, True
    return 0.0, True


def hosting(quant, *, sysinfo, size_gb=None, params=None, meta=None,
            context=DEFAULT_CONTEXT):
    """Can this machine hold `quant` in fast memory and generate with it?

    Weights + KV cache + compute buffers against the same 85% budget the
    imatrix planner uses. `size_gb` wins over `params` when a real file size
    is known; `meta` (from model_metadata) replaces the KV estimate with a
    computed one.
    """
    weights = float(size_gb) if size_gb else feasibility.quant_size_gb(params or 0, quant)
    kv, kv_estimated = kv_cache_gb(meta, context, fallback_weights_gb=weights)
    overhead = OVERHEAD_FIXED_GB + OVERHEAD_RATIO * weights
    required = weights + kv + overhead
    fast = float((sysinfo or {}).get("fast_memory_gb") or 0)
    available = fast * BUDGET
    supported = bool(fast) and required <= available
    if supported:
        reason = (f"needs ~{required:.1f} GB, {available:.1f} GB usable"
                  + (" (KV estimated)" if kv_estimated else ""))
    elif not fast:
        reason = "machine memory unknown"
    else:
        reason = (f"needs ~{required:.1f} GB, only {available:.1f} GB usable"
                  + (" (KV estimated)" if kv_estimated else ""))
    return {
        "quant": quant,
        "weights_gb": round(weights, 2),
        "kv_cache_gb": round(kv, 2),
        "kv_estimated": kv_estimated,
        "overhead_gb": round(overhead, 2),
        "required_gb": round(required, 2),
        "available_gb": round(available, 2),
        "supported": supported,
        "reason": reason,
    }


def quant_table(quants, *, assessment=None, sysinfo, meta=None,
                context=DEFAULT_CONTEXT):
    """One row per planned quant: size, hostability, drift risk."""
    assessment = assessment or {}
    params = assessment.get("params") or 0
    sizes = assessment.get("quant_sizes_gb") or {}
    rows = []
    for quant in quants:
        level, note = drift_risk(quant)
        host = hosting(quant, sysinfo=sysinfo,
                       size_gb=sizes.get(quant), params=params,
                       meta=meta, context=context)
        rows.append({
            "quant": quant,
            "size_gb": host["weights_gb"],
            "bpw": config.BPW.get(quant, 4.5),
            "risk": level,
            "risk_note": note,
            "recommended": level == "high",
            "hostable": host["supported"],
            "required_gb": host["required_gb"],
            "available_gb": host["available_gb"],
            "reason": host["reason"],
        })
    return rows


def render_table(rows):
    """The table the user sees before opting in."""
    if not rows:
        return "  (no quants planned)"
    header = (f"  {'#':>2}  {'quant':<10} {'size':>8}  {'hostable':<9} "
              f"{'drift':<7} note")
    lines = [header, "  " + "-" * (len(header) - 2)]
    for index, row in enumerate(rows, start=1):
        hostable = "yes" if row["hostable"] else "no"
        note = row["risk_note"] or ""
        if not row["hostable"]:
            note = f"{note}; {row['reason']}".strip("; ")
        lines.append(f"  {index:>2}  {row['quant']:<10} {row['size_gb']:>7.2f}G  "
                     f"{hostable:<9} {row['risk']:<7} {note}")
    recommended = sum(1 for row in rows if row["recommended"] and row["hostable"])
    medium = sum(1 for row in rows if row["risk"] == "medium" and row["hostable"])
    lines.append("")
    lines.append(f"  recommended = {recommended} high-drift quant(s) this machine "
                 f"can host; {medium} more are medium-drift")
    return "\n".join(lines)


def parse_selection(raw, rows):
    """Turn what the user typed into a list of quant names.

    Accepts "all", "recommended", numbers (1-based, as printed), and quant
    names, comma separated. Blank means none - the same convention the model
    picker uses.
    """
    text = (raw or "").strip()
    if not text:
        return []
    names = [row["quant"] for row in rows]
    lowered = {name.casefold(): name for name in names}
    chosen, unknown = [], []
    for token in (t.strip() for t in text.split(",") if t.strip()):
        folded = token.casefold()
        if folded == "all":
            chosen.extend(names)
            continue
        if folded == "recommended":
            chosen.extend(row["quant"] for row in rows
                          if row["recommended"] and row["hostable"])
            continue
        if token.isdigit() and 1 <= int(token) <= len(rows):
            chosen.append(names[int(token) - 1])
            continue
        if folded in lowered:
            chosen.append(lowered[folded])
            continue
        unknown.append(token)
    ordered, seen = [], set()
    for name in chosen:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered if not unknown else ordered + [f"?{token}" for token in unknown]


# =====================================================
# THE SUITE
# =====================================================
# Completion-style on purpose. The pipeline's models are original base
# checkpoints, which usually have no chat template, so `/v1/chat/completions`
# is the wrong endpoint; `/completion` works for base and instruct models
# alike. Every case has a checkable answer, which is what makes the
# "sharper than the original" direction visible: a quant can pass a case the
# reference fails.
BUILTIN_SUITE = [
    {"id": "arith-add",
     "prompt": "Compute 17 + 25. Answer with only the number.\nAnswer:",
     "check": {"type": "number", "value": 42}, "max_tokens": 12},
    {"id": "arith-mul",
     "prompt": "Compute 12 * 13. Answer with only the number.\nAnswer:",
     "check": {"type": "number", "value": 156}, "max_tokens": 12},
    {"id": "sequence",
     "prompt": "Continue the sequence: 2, 4, 8, 16,\nAnswer:",
     "check": {"type": "number", "value": 32}, "max_tokens": 12},
    {"id": "count-letters",
     "prompt": "How many letters are in the word \"quantization\"? "
               "Answer with only the number.\nAnswer:",
     "check": {"type": "number", "value": 12}, "max_tokens": 12},
    {"id": "uppercase",
     "prompt": "Write the word \"hello\" in uppercase. Output only the word.\nAnswer:",
     "check": {"type": "exact", "value": "HELLO"}, "max_tokens": 12},
    {"id": "copy",
     "prompt": "Repeat this word exactly: banana\nAnswer:",
     "check": {"type": "exact", "value": "banana"}, "max_tokens": 12},
    {"id": "list-three",
     "prompt": "List exactly three colors, lowercase, separated by commas. "
               "Output only the list.\nAnswer:",
     "check": {"type": "regex", "value": r"^[a-z]+,\s*[a-z]+,\s*[a-z]+$"},
     "max_tokens": 24},
    {"id": "json",
     "prompt": "Output a JSON object with keys \"a\" and \"b\" where a is 1 and "
               "b is 2. Output only the JSON.\nAnswer:",
     "check": {"type": "json", "value": {"a": 1, "b": 2}}, "max_tokens": 32},
    {"id": "yesno",
     "prompt": "Is the Sun a star? Answer yes or no.\nAnswer:",
     "check": {"type": "regex", "value": r"^\s*yes\b"}, "max_tokens": 8},
]

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def load_suite(path):
    """A suite from JSON: {"cases": [{id, prompt, check, max_tokens?}]}.

    The file REPLACES the built-in suite. Add `"include_builtin": true` to run
    your cases as well as the built-in ones; a case whose id matches a built-in
    case replaces it, so one file can override a single question without
    dropping the rest.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError("response suite must be a non-empty list of cases")
    for case in cases:
        if not isinstance(case, dict) or not case.get("id") or not case.get("prompt"):
            raise ValueError("every response case needs an id and a prompt")
        check = case.get("check")
        if not isinstance(check, dict) or check.get("type") not in (
                "number", "exact", "contains", "regex", "json"):
            raise ValueError(f"case {case['id']}: unsupported check {check!r}")
    if isinstance(data, dict) and data.get("include_builtin"):
        overridden = {case["id"] for case in cases}
        return ([case for case in BUILTIN_SUITE if case["id"] not in overridden]
                + list(cases))
    return cases


def suite_cases(path=None):
    return load_suite(path) if path else list(BUILTIN_SUITE)


def _normalise(text, *, fold=True):
    """Whitespace-collapsed text, case-folded unless a check needs the case.

    Case matters for an instruction like "write this in uppercase": folding
    both sides would make a model that ignored the instruction pass.
    """
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    return collapsed.casefold() if fold else collapsed


def score(case, answer):
    """(passed, detail) for one case's answer."""
    check = case.get("check") or {}
    kind, expected = check.get("type"), check.get("value")
    text = (answer or "").strip()
    try:
        if kind == "number":
            found = _NUMBER.search(text.replace(",", ""))
            if not found:
                return False, "no number in answer"
            value = float(found.group(0))
            return abs(value - float(expected)) < 1e-6, f"{value:g} vs {expected}"
        if kind == "exact":
            return (_normalise(text, fold=False)
                    == _normalise(str(expected), fold=False)), repr(text[:60])
        if kind == "contains":
            return _normalise(str(expected)) in _normalise(text), repr(text[:60])
        if kind == "regex":
            return bool(re.search(str(expected), text, re.IGNORECASE)), repr(text[:60])
        if kind == "json":
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                return False, "no JSON object in answer"
            parsed = json.loads(text[start:end + 1])
            if not isinstance(parsed, dict):
                return False, "JSON is not an object"
            missing = {k: v for k, v in (expected or {}).items()
                       if parsed.get(k) != v}
            return not missing, ("missing/mismatched: " + json.dumps(missing)
                                 if missing else "ok")
    except Exception as e:                       # a malformed answer is a failure
        return False, f"{type(e).__name__}: {e}"
    return False, f"unsupported check {kind!r}"


# =====================================================
# RUNNING ONE MODEL
# =====================================================
def _post(url, payload, *, open_url=None, timeout=REQUEST_TIMEOUT):
    from urllib.request import Request, urlopen
    opener = open_url or urlopen
    request = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with opener(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def generate(binary, model, cases, *, root, context=DEFAULT_CONTEXT,
             open_url=None, spawn=None, free_port_fn=None, monotonic=None,
             sleep=None):
    """Run every case against one hosted model.

    Returns one record per case: {id, prompt, answer, seconds, error}. A case
    that fails to produce an answer records the error instead of raising - the
    caller is a sweep that must not die because one prompt timed out.
    """
    from . import native_common

    results = []
    arguments = ["-c", str(context), *SERVER_ARGS]
    with native_common._server(binary, model, root, arguments,
                               free_port_fn=free_port_fn, open_url=open_url,
                               spawn=spawn, monotonic=monotonic, sleep=sleep) as base_url:
        for case in cases:
            began = time.time()
            record = {"id": case["id"], "prompt": case["prompt"],
                      "answer": "", "seconds": 0.0, "error": None}
            try:
                payload = {
                    "prompt": case["prompt"],
                    "n_predict": int(case.get("max_tokens") or DEFAULT_MAX_TOKENS),
                    "temperature": 0.0,
                    "seed": SEED,
                    "stop": case.get("stop") or ["\n"],
                    "cache_prompt": False,
                }
                data = _post(f"{base_url}/completion", payload, open_url=open_url)
                record["answer"] = (data.get("content") or "").strip()
            except Exception as e:
                record["error"] = f"{type(e).__name__}: {e}"
            record["seconds"] = round(time.time() - began, 2)
            results.append(record)
    return results


# =====================================================
# COMPARING TWO MODELS
# =====================================================
def compare(cases, quant_results, reference_results=None):
    """Score a quant against the suite, and against a reference when there is one.

    `wins` is the direction the issue is about: cases the quant gets right and
    the reference gets wrong.
    """
    by_id = {record["id"]: record for record in (reference_results or [])}
    rows, passed, ref_passed, wins, losses, agreed = [], 0, 0, 0, 0, 0
    for case, record in zip(cases, quant_results):
        quant_ok, quant_detail = score(case, record.get("answer", ""))
        passed += bool(quant_ok)
        reference = by_id.get(case["id"])
        if reference is None:
            rows.append({"id": case["id"], "passed": bool(quant_ok),
                         "detail": quant_detail, "answer": record.get("answer", ""),
                         "reference": None, "reference_passed": None})
            continue
        ref_ok, ref_detail = score(case, reference.get("answer", ""))
        ref_passed += bool(ref_ok)
        if quant_ok and not ref_ok:
            wins += 1
        elif ref_ok and not quant_ok:
            losses += 1
        if _normalise(record.get("answer", "")) == _normalise(reference.get("answer", "")):
            agreed += 1
        rows.append({"id": case["id"], "passed": bool(quant_ok),
                     "detail": quant_detail, "answer": record.get("answer", ""),
                     "reference": reference.get("answer", ""),
                     "reference_passed": bool(ref_ok),
                     "reference_detail": ref_detail})

    total = len(cases)
    compared = len(by_id)
    summary = {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "reference_total": compared,
        "reference_passed": ref_passed if compared else None,
        "reference_pass_rate": (round(ref_passed / compared, 3)
                                if compared else None),
        "wins": wins,
        "losses": losses,
        "agreement": round(agreed / compared, 3) if compared else None,
        "cases": rows,
    }
    if not compared:
        summary["verdict"] = "no-reference"
    elif wins > losses:
        summary["verdict"] = "sharper"
    elif losses > wins:
        summary["verdict"] = "regressed"
    else:
        summary["verdict"] = "matches"
    return summary


def render_summary(quant, summary, *, reference_label=None):
    lines = [f"  {quant}: {summary['passed']}/{summary['total']} cases passed"]
    if summary.get("reference_total"):
        lines.append(
            f"    vs {reference_label or 'reference'}: "
            f"{summary['reference_passed']}/{summary['reference_total']} passed, "
            f"{summary['wins']} better, {summary['losses']} worse, "
            f"agreement {summary['agreement']:.0%} -> {summary['verdict']}")
    else:
        lines.append("    no reference could be hosted - scored against the "
                     "suite only")
    for row in summary["cases"]:
        if row["reference"] is None:
            mark = "ok " if row["passed"] else "FAIL"
            lines.append(f"      {mark} {row['id']}: {row['detail']}")
            continue
        if row["passed"] and not row["reference_passed"]:
            mark = "WIN "
        elif row["reference_passed"] and not row["passed"]:
            mark = "LOSS"
        else:
            mark = "ok  " if row["passed"] else "fail"
        lines.append(f"      {mark} {row['id']}: quant {row['detail']} | "
                     f"reference {row.get('reference_detail', '')}")
    return "\n".join(lines)


# =====================================================
# THE PLAN OBJECT THE PIPELINE CARRIES
# =====================================================
@dataclass
class ResponseCheck:
    """Configuration plus the state one run accumulates.

    `enabled=None` means "undecided": an interactive caller supplies `ask` and
    the user decides; an MCP caller passes `enabled` explicitly, because a tool
    must never prompt.
    """

    enabled: bool | None = None
    quants: tuple = ()              # explicit quant names
    select: str | None = None       # "all" | "recommended"
    reference: str = "auto"         # auto | original | best
    suite_path: str | None = None
    context: int = DEFAULT_CONTEXT
    ask: object = None              # callable(rows, profile) -> (enabled, raw answer)
    log: object = None              # callable(str); defaults to print
    verbose: bool = True            # print the per-quant table, not just a line

    profile: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)        # base_name -> rows
    chosen: dict = field(default_factory=dict)     # base_name -> [quant]
    binary: Path | None = None
    binary_source: str | None = None
    cases: list = field(default_factory=list)
    reference_cache: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)     # base_name -> {quant: summary}
    decided: bool = False
    unavailable: str | None = None

    # ---- plumbing ---------------------------------------------------
    def _say(self, message=""):
        (self.log or print)(message)

    def _resolve_choice(self, base_name):
        rows = self.rows.get(base_name) or []
        names = [row["quant"] for row in rows]
        if self.select == "all":
            return names
        if self.select == "recommended":
            return [row["quant"] for row in rows
                    if row["recommended"] and row["hostable"]]
        chosen = [name for name in self.quants if name in names]
        if chosen:
            return chosen
        # An explicit selection that matches nothing in this job is not a
        # reason to check everything; a run that asked for Q4_K_M on one model
        # should not silently check twenty-nine types on another.
        return []

    def prepare(self, jobs, *, llama_dir=None, interactive=True):
        """Probe, tabulate, and decide. Safe to call once per run."""
        self.profile = compute_profile()
        self.binary, self.binary_source = resolve_binary(llama_dir)
        if not self.binary:
            self.unavailable = ("no llama-server binary in this llama.cpp build "
                                "or managed runtime")
        try:
            self.cases = suite_cases(self.suite_path)
        except Exception as e:
            self.unavailable = f"response suite unusable: {e}"
            self.cases = []

        for job in jobs:
            self.rows[job.base_name] = quant_table(
                list(job.all_quants or job.quants),
                assessment=job.assessment, sysinfo=self.profile,
                context=self.context)

        availability = ("unavailable: " + self.unavailable if self.unavailable
                         else f"available ({self.binary_source} llama-server)")
        if not self.verbose:
            # A run that never asked for a check should not be made to read a
            # table it cannot act on. One line, and how to turn it on.
            if self.enabled is True:
                self._say(f"Response check: {availability}; enabled.")
            else:
                self._say(f"Response check: {availability}; not enabled "
                          "(--check-responses to opt in).")
                if self.enabled is None:
                    self.enabled = False
            self.decided = True
            return self

        self._say("")
        self._say("Response check (opt-in, before quantization):")
        self._say(describe_profile(self.profile))
        self._say("")
        for job in jobs:
            self._say(f"  {job.repo_id} - {len(self.rows[job.base_name])} quant(s) planned")
            self._say(render_table(self.rows[job.base_name]))
        if self.unavailable:
            self._say(f"  unavailable: {self.unavailable}")
            if self.enabled is not True:
                # Nothing to offer. Asking "check responses?" when no
                # llama-server exists would collect an answer the run cannot
                # honour, so the question is not asked at all.
                self._say("  not offered for this run.")
                self.enabled = False
                self.decided = True
                return self

        if self.enabled is False:
            self.decided = True
            return self
        if self.enabled is None:
            if not interactive or self.ask is None:
                self.enabled = False
                self.decided = True
                self._say("  not enabled for this run.")
                return self
            for job in jobs:
                enabled, raw = self.ask(self.rows[job.base_name], self.profile)
                self.enabled = bool(enabled)
                if not self.enabled:
                    break
                selection = parse_selection(raw, self.rows[job.base_name])
                unknown = [name for name in selection if name.startswith("?")]
                if unknown:
                    self._say("  ignored: " + ", ".join(name[1:] for name in unknown))
                    selection = [name for name in selection if not name.startswith("?")]
                self.chosen[job.base_name] = selection
                self._say(f"  {job.repo_id}: checking "
                          f"{', '.join(selection) if selection else 'nothing'}")
                self._warn_unhostable(job.base_name, selection)
            self.decided = True
            return self

        for job in jobs:
            selection = self._resolve_choice(job.base_name)
            self.chosen[job.base_name] = selection
            self._warn_unhostable(job.base_name, selection)
        self.decided = True
        return self

    def _warn_unhostable(self, base_name, selection):
        """Say so when a chosen quant is one this machine cannot host.

        The check still runs and records why it could not - a selection the
        user made is not silently dropped - but they are told here rather than
        hours later, when the quant is already built.
        """
        rows = {row["quant"]: row for row in self.rows.get(base_name) or []}
        unhostable = [name for name in selection
                      if name in rows and not rows[name]["hostable"]]
        if unhostable:
            self._say("  cannot be hosted here, will be skipped: "
                      + ", ".join(unhostable))

    def wants(self, job, quant):
        """Whether this quant was chosen.

        Deliberately independent of `unavailable`: an explicit opt-in that
        turns out to have no llama-server must record that per quant, not
        vanish.
        """
        if not self.decided or not self.enabled:
            return False
        return quant in (self.chosen.get(job.base_name) or [])

    def bind(self, llama_dir):
        """Re-resolve llama-server against the checkout that cuts the quants.

        `prepare` runs before any checkout exists, so it can only see the
        managed runtime. A fork checkout may ship its own build, and a fork
        that was compiled for llama-quantize alone has none - in which case
        the managed runtime's answer is kept and the record says so.
        """
        binary, source = resolve_binary(llama_dir)
        if binary and (self.binary is None or Path(binary) != Path(self.binary)):
            self._say(f"  response check binary: {binary} ({source})")
            self.binary, self.binary_source = Path(binary), source
            if self.unavailable and "llama-server" in self.unavailable:
                self.unavailable = None
        return self.binary

    # ---- the check itself -------------------------------------------
    def _hostable(self, path, *, quant=None):
        size_gb = path.stat().st_size / GB if path.exists() else None
        return hosting(quant or path.stem, sysinfo=self.profile,
                       size_gb=size_gb, meta=model_metadata(path),
                       context=self.context)

    def _reference(self, job, quant_path):
        """(label, path) for the model to compare against, or (None, None)."""
        mode = self.reference
        candidates = []
        if mode in ("auto", "original") and job.bf16_path.exists():
            candidates.append(("original BF16", job.bf16_path))
        if mode in ("auto", "best"):
            best = None
            for quant in (job.all_quants or job.quants):
                path = job.quant_path(quant)
                if not path.exists() or path == quant_path:
                    continue
                bpw = config.BPW.get(quant, 0)
                if best is None or bpw > best[0]:
                    best = (bpw, quant, path)
            if best:
                candidates.append((f"quant {best[1]}", best[2]))
        for label, path in candidates:
            host = self._hostable(path)
            if host["supported"]:
                return label, path
        return None, None

    def check(self, job, quant, path, *, root):
        """Run the suite against one generated quant. Never raises."""
        record = {"quant": quant, "path": str(path), "reference": None,
                  "summary": None, "error": None}
        try:
            if not self.binary:
                raise RuntimeError(self.unavailable or "no llama-server binary")
            host = self._hostable(path, quant=quant)
            if not host["supported"]:
                raise RuntimeError(f"cannot host {quant} here: {host['reason']}")

            quant_results = generate(self.binary, path, self.cases, root=root,
                                     context=self.context)
            label, reference_path = self._reference(job, path)
            reference_results = None
            if reference_path is not None:
                cache_key = f"{job.base_name}:{label}"
                if cache_key not in self.reference_cache:
                    self.reference_cache[cache_key] = generate(
                        self.binary, reference_path, self.cases, root=root,
                        context=self.context)
                reference_results = self.reference_cache[cache_key]
                record["reference"] = {"label": label, "path": str(reference_path)}
            summary = compare(self.cases, quant_results, reference_results)
            summary["hosting"] = host
            record["summary"] = summary
            self.results.setdefault(job.base_name, {})[quant] = summary
            self._say("")
            self._say(render_summary(quant, summary, reference_label=label))
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
            self._say(f"  {quant}: response check unavailable - {record['error']}")
        return record

    def write_records(self, job, records):
        """Per-quant JSON plus a summary, next to the models they describe."""
        directory = job.work_dir / "response-checks"
        directory.mkdir(parents=True, exist_ok=True)
        for record in records:
            (directory / f"{record['quant']}.json").write_text(
                json.dumps(record, indent=2, default=str), encoding="utf-8")
        summary = {
            "reference_mode": self.reference,
            "context": self.context,
            "binary": str(self.binary) if self.binary else None,
            "binary_source": self.binary_source,
            "profile": self.profile,
            "results": self.results.get(job.base_name, {}),
        }
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return directory
