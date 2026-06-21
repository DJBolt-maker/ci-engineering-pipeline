"""
controls/pr_summary.py
~~~~~~~~~~~~~~~~~~~~~~~
Generate an AI-written PR summary describing simulation drift and performance changes.

In CI this runs as a post-step after the parameter sweep, reads the sweep CSV
and optional regression log, and posts a structured comment to the GitHub PR.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .sweep import SweepPoint


def generate_pr_summary(
    current: list[SweepPoint],
    regression_messages: list[str],
    pr_number: Optional[int] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Generate an AI-written PR description of simulation sweep results.

    Falls back to a template if OPENAI_API_KEY is not set.

    Parameters
    ----------
    current:
        Sweep results from this CI run.
    regression_messages:
        Output from check_regression().
    pr_number:
        GitHub PR number for context.
    api_key:
        OpenAI API key (defaults to env var).

    Returns
    -------
    str — Markdown-formatted PR comment.
    """
    stable_count = sum(1 for p in current if p.stable)
    total = len(current)
    avg_settling = sum(p.settling_time_s for p in current if p.stable) / max(stable_count, 1)
    avg_overshoot = sum(p.overshoot_pct for p in current) / max(total, 1)
    has_regressions = any("REGRESSION" in m for m in regression_messages)

    key = api_key or os.getenv("OPENAI_API_KEY")

    if not key:
        return _template_summary(
            total, stable_count, avg_settling, avg_overshoot,
            has_regressions, regression_messages, pr_number
        )

    try:
        import openai  # type: ignore

        client = openai.OpenAI(api_key=key)
        payload = {
            "sweep_points": total,
            "stable_count": stable_count,
            "avg_settling_time_s": round(avg_settling, 3),
            "avg_overshoot_pct": round(avg_overshoot, 2),
            "regressions": [m for m in regression_messages if "REGRESSION" in m],
        }
        prompt = (
            "You are a controls engineer reviewing a GitHub PR's automated CI sweep results. "
            "Write a concise Markdown PR comment (use headers and a bullet summary) "
            "describing the sweep outcome, any regressions, and a recommendation. "
            "Keep it under 200 words.\n\n"
            f"Data:\n{json.dumps(payload, indent=2)}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
        )
        return resp.choices[0].message.content or _template_summary(
            total, stable_count, avg_settling, avg_overshoot,
            has_regressions, regression_messages, pr_number
        )
    except Exception as exc:  # noqa: BLE001
        return f"<!-- LLM unavailable: {exc} -->\n" + _template_summary(
            total, stable_count, avg_settling, avg_overshoot,
            has_regressions, regression_messages, pr_number
        )


def _template_summary(
    total: int,
    stable: int,
    avg_settling: float,
    avg_overshoot: float,
    has_regressions: bool,
    messages: list[str],
    pr_number: Optional[int],
) -> str:
    pr_ref = f"PR #{pr_number}" if pr_number else "this PR"
    status = "⚠️ Regressions detected" if has_regressions else "✅ No regressions"
    lines = [
        f"## 🔁 CI Parameter Sweep Summary — {pr_ref}",
        "",
        f"**Status:** {status}",
        "",
        "### Metrics",
        f"- Sweep points: **{total}**",
        f"- Stable configurations: **{stable}/{total}** ({stable/max(total,1)*100:.0f}%)",
        f"- Avg settling time: **{avg_settling:.3f} s**",
        f"- Avg overshoot: **{avg_overshoot:.2f}%**",
        "",
        "### Regression Details",
    ]
    for m in messages[:10]:
        lines.append(f"- {m}")
    if not messages:
        lines.append("- No baseline available or no regressions found.")
    return "\n".join(lines)
