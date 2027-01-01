# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Render a static overview and four-step detail from allowlisted Host trace intervals."""

import math

_CASES = {"EP8", "B8", "B16", "B32", "B64", "B128", "B256", "16K", "128K"}
_LABELS = {
    "submit": "Submit",
    "dispatch": "Dispatch",
    "prepare": "Native Prepare",
    "complete": "Complete",
    "device": "Device execution",
}
_COLORS = {
    "submit": "#7243C8",
    "dispatch": "#BE5804",
    "prepare": "#2873C7",
    "complete": "#B7215B",
    "device": "#008375",
}
_INK, _MUTED, _GRID = "#142B46", "#435B75", "#DCE5F0"
_LEFT, _RIGHT = 156, 1080


def _number(value):
    # Never interpolate trace strings, custom formatting hooks or non-finite coordinates.
    return type(value) in (int, float) and abs(value) < 1e18 and math.isfinite(value)


def _window(step):
    if not isinstance(step, dict) or set(step) != _LABELS.keys():
        raise ValueError("Expected only the five Host swimlane fields")
    start, end = math.inf, -math.inf
    for key in _LABELS:
        spans = step[key]
        expected = (1, 8) if key == "submit" else (8,)
        if not isinstance(spans, list) or len(spans) not in expected:
            raise ValueError(f"Unexpected number of {key} intervals")
        for span in spans:
            if not isinstance(span, (tuple, list)) or len(span) != 2 or not all(map(_number, span)):
                raise ValueError(f"Invalid {key} interval")
            a, b = span
            if a > b or (a == b and key in ("device", "prepare")):
                raise ValueError(f"Invalid {key} duration")
            start, end = min(a, start), max(b, end)
    return start, end


def render_svg(case: str, steps: list[dict], gap_ms: float, uncertainty_us: float) -> str:
    """Render measured steps on a common microsecond clock without exposing raw trace metadata."""
    if type(case) is not str or case not in _CASES or not isinstance(steps, list) or len(steps) < 2:
        raise ValueError("Invalid Host swimlane case or too few measured steps")
    if not all(_number(v) and v >= 0 for v in (gap_ms, uncertainty_us)):
        raise ValueError("Invalid Host swimlane metric")
    high = case.startswith("B")
    windows = [_window(step) for step in steps]
    first = max(0, (len(steps) - 4) // 2)
    stop = min(first + 4, len(steps))
    begin = min(a for a, _ in windows)
    end = max(b for _, b in windows)
    left = min(a for a, _ in windows[first:stop])
    right = max(b for _, b in windows[first:stop])
    name = f"Throughput · {case} per card" if high else f"Low latency · {case} context"
    if case == "EP8":
        name = "Accuracy · native EP8"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="944" viewBox="0 0 1120 944" '
        'font-family="Arial, Helvetica, sans-serif" role="img">',
        f"<title>{name} · Host swimlane</title>",
        f"<desc>All {len(steps)} measured steps with steps {first + 1}–{stop} enlarged. "
        "Each rank has separate host and device tracks. Units are milliseconds.</desc>",
    ]
    draw = parts.append

    def text(x, y, label, size=16, color=_MUTED, weight=400, anchor="start"):
        draw(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{label}</text>'
        )

    def rect(x, y, w, h, color, title=""):
        tip = f"<title>{title}</title>" if title else ""
        draw(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}">{tip}</rect>')

    def marker(key, x, y, tip=""):
        # Tiny command intervals would vanish at millisecond scales. Show dispatch
        # starts above the host track and completions below, without widening bars.
        if key == "submit":
            rect(x - 1.6, y - 7, 3.2, 14, _COLORS[key], tip)
            return
        sign = 1 if key == "dispatch" else -1
        draw(
            f'<path d="M{x:.3f} {y} l-5 {-8 * sign} h10 Z" fill="{_COLORS[key]}">'
            f"<title>{tip or _LABELS[key]}</title></path>"
        )

    def axis(a, b, top, bottom):
        # Both scales are relative to the first measured event, never the machine epoch.
        for tick in range(5):
            x = _LEFT + (_RIGHT - _LEFT) * tick // 4
            rect(x, top, 1, bottom - top, _GRID)
            elapsed = (a - begin + (b - a) * tick / 4) / 1000
            text(x, bottom + 23, f"{elapsed:.2f}", anchor="end" if tick == 4 else "middle")

    def overview(t):
        return _LEFT + (_RIGHT - _LEFT) * (t - begin) / (end - begin)

    def detail(t):
        return _LEFT + (_RIGHT - _LEFT) * (t - left) / (right - left)

    rect(0, 0, 1120, 944, "#FFFFFF")
    text(30, 43, name, 28, _INK, 700)
    text(30, 72, f"Host swimlane · 8 ranks · {len(steps)} measured steps")
    text(622, 35, "Median device gap")
    text(622, 71, f"{gap_ms:.3f} ms", 26, _INK, 700)
    text(855, 35, "Max placement uncertainty")
    text(855, 71, f"{uncertainty_us:.1f} µs", 26, _INK, 700)
    rect(0, 93, 1120, 46, "#F0F5FB")
    for x, key in zip((42, 223, 423, 679, 886), _LABELS, strict=True):
        if key in ("prepare", "device"):
            rect(x - 10, 110, 20, 12, _COLORS[key])
        else:
            marker(key, x, 116 + {"submit": 0, "dispatch": 4, "complete": -4}[key])
        text(x + 19, 122, _LABELS[key], 17, _INK, 600)

    text(30, 172, "All steps", 20, _INK, 700)
    text(_RIGHT, 172, "Native Prepare and device execution per rank · elapsed ms", anchor="end")
    rect(_LEFT, 185, _RIGHT - _LEFT, 114, "#F5F8FC")
    rect(overview(left), 185, overview(right) - overview(left), 114, "#DBE6FC")
    axis(begin, end, 185, 299)
    for rank in range(8):
        y = 190 + 14 * rank
        text(_LEFT - 18, y + 10, f"R{rank}", 13, anchor="end")
        for key, dy in (("prepare", 0), ("device", 5)):
            segments = " ".join(
                f"M{overview(a):.2f} {y + dy} H{overview(b):.2f}" for a, b in (s[key][rank] for s in steps)
            )
            draw(f'<path stroke="{_COLORS[key]}" stroke-width="4" fill="none" d="{segments}"/>')
    for t in (left, right):
        rect(overview(t) - 1, 185, 2, 114, _INK)

    text(30, 362, f"Steps {first + 1}–{stop}", 20, _INK, 700)
    text(_RIGHT, 362, "Enlarged window · elapsed ms", anchor="end")
    text(30, 401, "Submit", 16, _INK, 600)
    rect(_LEFT, 395, _RIGHT - _LEFT, 1, _GRID)
    for rank in range(8):
        y = 418 + 50 * rank
        if rank % 2 == 0:
            rect(17, y, 1086, 50, "#F5F8FC")
        text(30, y + 31, f"R{rank}", 18, _INK, 700)
        for key, dy in (("Host", 14), ("Device", 36)):
            text(_LEFT - 18, y + dy + 5, key, 15, anchor="end")
            rect(_LEFT, y + dy, _RIGHT - _LEFT, 1, _GRID)
    axis(left, right, 382, 818)
    for index in range(first, stop):
        for key in _LABELS:
            for rank, (a, b) in enumerate(steps[index][key]):
                tip = (
                    f"Step {index + 1} · {_LABELS[key]} · {(a - begin) / 1000:.4f}–"
                    f"{(b - begin) / 1000:.4f} ms"
                )
                y = 432 + 50 * rank
                if key == "submit":
                    marker(key, detail(a), 395, tip)
                elif key == "dispatch":
                    marker(key, detail(a), y - 6, tip)
                elif key == "complete":
                    marker(key, detail(b), y + 6, tip)
                else:
                    rect(
                        detail(a),
                        y - 6 if key == "prepare" else y + 16,
                        detail(b) - detail(a),
                        12,
                        _COLORS[key],
                        tip,
                    )

    rect(0, 861, 1120, 83, "#F0F5FB")
    text(
        30, 885, "Markers show submit and dispatch starts and completion ends. Bars show measured durations."
    )
    text(
        30,
        908,
        "At each step boundary, take the largest gap across ranks. The headline gap is the median of these values.",
    )
    text(
        30, 931, "Device bars use the earliest feasible host time. Uncertainty is the widest placement range."
    )
    draw("</svg>")
    return "\n".join(parts) + "\n"
