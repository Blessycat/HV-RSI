"""Offline, dependency-free reports. Only export fields explicitly allowed for display."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from .observability import _items, _json, _knobs, _numbers, _obj, _snapshot

_MARKER = "<!doctype html>\n<!-- HV-RSI standalone report -->"
_TRACE_FIELDS = ("forward_count", "requested_forwards", "card", "first_batch", "last_batch", "device_kernels",
                 "kernel_span_ms", "kernel_union_ms", "kernel_sum_ms", "launch_calls", "replay_calls")
_STEP_FIELDS = ("step", "peak", "mean_decode_batch", "decode_batches", "waiting_max", "cap",
                "tiny_batch_share", "actor_microbatches", "actor_max_tokens", "sampling_s",
                "sleep_s", "weights_s", "actor_s")


def profile_summary(path):
    """Accept aggregates from a separate diagnostic run. Never import timings into the gate."""
    return _clean_profile(_json(Path(path)))


def _clean_profile(data):
    trace = _numbers(data.get("trace"), _TRACE_FIELDS)
    span = trace.get("kernel_span_ms", 0)
    covered = trace.get("kernel_union_ms", -1)
    if (data.get("source") != "torch_npu" or span <= 0 or not 0 <= covered <= span
            or trace.get("device_kernels", 0) < 1 or trace.get("forward_count", trace.get("requested_forwards", 0)) < 1):
        raise ValueError("expected a completed torch_npu diagnostic summary with valid kernel times")
    trace["coverage"] = covered / span
    steps = []
    for raw in _items(data.get("steps")):
        row = _numbers(raw, _STEP_FIELDS)
        if row.get("step", 0) <= 0:
            continue
        cards = _obj(_obj(raw).get("cards"))
        gaps = [v["median_gap_ms"] for v in (_numbers(c, ("median_gap_ms",)) for c in cards.values())
                if v.get("median_gap_ms", -1) >= 0]
        row.update(profiled=_obj(raw).get("profiled") is True, median_gaps_ms=sorted(gaps))
        steps.append(row)
    return {"source": "torch_npu", "trace": trace, "steps": steps, "knobs": _knobs(data.get("knobs"))}


def _campaign(run):
    data = _snapshot(run)
    baseline = next((t for t in data["trials"] if t["kind"] == "baseline"), None)
    policy = data["summary"]["policy"]
    warm = policy.get("warmup")
    for trial in data["trials"]:
        if not baseline or type(warm) is not int or warm < 0:
            continue
        count = len(trial["rows"])
        if count <= warm or count > len(baseline["rows"]):
            continue
        # Older reports did not persist the exact reference used for a short probe.
        prefix = baseline["rows"][warm:count]
        if not all(r.get("tokens", 0) > 0 and r.get("step_time_s", 0) > 0 for r in prefix):
            continue
        rate = sum(r["tokens"] for r in prefix) / sum(r["step_time_s"] for r in prefix)
        if math.isfinite(rate):
            trial["reference_tps"] = rate
    return data


def render_html(run, include=(), profile_base=None, profile_candidate=None):
    """Render one immutable snapshot. No network fetch, embedded logs or external assets."""
    payload = {"campaigns": [_campaign(Path(path)) for path in (run, *include)],
               "profiles": {key: profile_summary(path) for key, path in
                            (("base", profile_base), ("candidate", profile_candidate)) if path}}
    if not payload["profiles"] and len(payload["campaigns"]) == 1:
        saved = _obj(_json(Path(run) / "adapter.json").get("profile_base"))
        if saved:
            payload["profiles"]["base"] = _clean_profile(saved)
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = raw.translate(str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026",
                                       "\u2028": r"\u2028", "\u2029": r"\u2029"}))
    template = files(__package__).joinpath("report.html").read_text(encoding="utf-8")
    script = template.split("<script>", 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
    return template.replace("__SCRIPT_HASH__", digest).replace("__REPORT_DATA__", safe)


def export_html(run, out, include=(), profile_base=None, profile_candidate=None):
    body = render_html(run, include, profile_base, profile_candidate)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(body)
    return out


def refresh_report(run):
    """Update our snapshot atomically. Reporting must never change a training verdict."""
    target = run / "report.html"
    temp = None
    try:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            return
        if target.exists():
            with target.open("rb") as f:
                if f.read(len(_MARKER)) != _MARKER.encode():
                    return
        body = render_html(run)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=run, prefix=".report-", delete=False) as f:
            temp = Path(f.name)
            f.write(body)
        os.replace(temp, target)
    except Exception as error:
        print(f"HV-RSI report unavailable ({type(error).__name__})", file=sys.stderr)
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
