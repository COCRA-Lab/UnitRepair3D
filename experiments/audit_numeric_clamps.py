#!/usr/bin/env python3
"""Inventory hard-coded numeric clamp bounds in reconstruction code.

This is intentionally a *candidate generator*, not a dimensional type checker.
A literal clamp is only a units bug when the clamped quantity carries nonzero
length exponent. The output records enough source context for the researcher to
classify each candidate instead of silently treating every epsilon as physical.
"""
from __future__ import annotations

import argparse
import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = [
    "third_party/depthsplat/src",
    "third_party/mvsplat/src",
    "third_party/f4splat/src",
    "third_party/pf3plat/src",
]


@dataclass
class Candidate:
    repository: str
    path: str
    line: int
    column: int
    call: str
    bound_kind: str
    literal_value: float
    source: str
    context_before: list[str]
    context_after: list[str]


def numeric_literal(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = numeric_literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def literal_bounds(node: ast.Call) -> Iterable[tuple[str, float]]:
    name = call_name(node)
    if name == "clamp_min":
        arg = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg in {"min", "minimum"}), None
        )
        value = numeric_literal(arg)
        if value is not None:
            yield "min", value
        return
    if name == "clamp_max":
        arg = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg in {"max", "maximum"}), None
        )
        value = numeric_literal(arg)
        if value is not None:
            yield "max", value
        return
    if name in {"clamp", "clip"}:
        # Tensor.clamp(min, max) positional form.
        positional = list(node.args)
        if positional:
            value = numeric_literal(positional[0])
            if value is not None:
                yield "min", value
        if len(positional) > 1:
            value = numeric_literal(positional[1])
            if value is not None:
                yield "max", value
        for kw in node.keywords:
            if kw.arg in {"min", "max"}:
                value = numeric_literal(kw.value)
                if value is not None:
                    yield kw.arg, value


def scan_file(path: Path, repository: str, context_lines: int) -> list[Candidate]:
    try:
        text = path.read_text(errors="replace")
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, UnicodeError):
        return []
    lines = text.splitlines()
    out: list[Candidate] = []

    # A common hidden pattern is `def warp(..., clamp_min_depth=1e-3)` followed
    # by `z.clamp(min=clamp_min_depth)`. The clamp call itself no longer contains
    # a literal, so inspect semantically suspicious numeric defaults too.
    suspicious_default_names = {
        "clamp_min_depth",
        "min_depth",
        "max_depth",
        "near",
        "far",
        "depth_epsilon",
        "depth_eps",
    }
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        positional = list(fn.args.posonlyargs) + list(fn.args.args)
        defaults = [None] * (len(positional) - len(fn.args.defaults)) + list(fn.args.defaults)
        default_pairs = list(zip(positional, defaults)) + list(zip(fn.args.kwonlyargs, fn.args.kw_defaults))
        for arg, default in default_pairs:
            if arg.arg not in suspicious_default_names:
                continue
            value = numeric_literal(default)
            if value is None:
                continue
            line = int(getattr(arg, "lineno", getattr(fn, "lineno", 1)))
            start = max(0, line - 1 - context_lines)
            stop = min(len(lines), line + context_lines)
            out.append(
                Candidate(
                    repository=repository,
                    path=str(path.relative_to(ROOT)),
                    line=line,
                    column=int(getattr(arg, "col_offset", 0)),
                    call="parameter_default",
                    bound_kind=arg.arg,
                    literal_value=value,
                    source=(ast.get_source_segment(text, fn) or lines[line - 1].strip()).splitlines()[0],
                    context_before=lines[start : line - 1],
                    context_after=lines[line:stop],
                )
            )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node)
        if name not in {"clamp", "clip", "clamp_min", "clamp_max"}:
            continue
        for kind, value in literal_bounds(node):
            line = int(getattr(node, "lineno", 1))
            start = max(0, line - 1 - context_lines)
            stop = min(len(lines), line + context_lines)
            out.append(
                Candidate(
                    repository=repository,
                    path=str(path.relative_to(ROOT)),
                    line=line,
                    column=int(getattr(node, "col_offset", 0)),
                    call=name or "",
                    bound_kind=kind,
                    literal_value=value,
                    source=(ast.get_source_segment(text, node) or lines[line - 1].strip()),
                    context_before=lines[start : line - 1],
                    context_after=lines[line:stop],
                )
            )
    return out


def repository_name(path: Path) -> str:
    parts = path.parts
    if "third_party" in parts:
        i = parts.index("third_party")
        if i + 1 < len(parts):
            return parts[i + 1]
    return path.name


def main(args):
    candidates: list[Candidate] = []
    for target_string in args.targets:
        target = (ROOT / target_string).resolve()
        if not target.exists():
            continue
        repo = repository_name(target)
        files = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for path in files:
            candidates.extend(scan_file(path, repo, args.context_lines))

    candidates.sort(key=lambda x: (x.repository, x.path, x.line, x.bound_kind))
    payload = {
        "scope": args.targets,
        "candidate_count": len(candidates),
        "candidates": [asdict(x) for x in candidates],
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"candidates={len(candidates)}")
    by_repo: dict[str, int] = {}
    for c in candidates:
        by_repo[c.repository] = by_repo.get(c.repository, 0) + 1
    print("by_repository=" + json.dumps(by_repo, sort_keys=True))
    for c in candidates:
        print(
            f"{c.repository:12s} {c.path}:{c.line} "
            f"{c.call}[{c.bound_kind}]={c.literal_value:g} :: {c.source.strip()}"
        )
    print(f"RESULT_JSON={out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("targets", nargs="*", default=DEFAULT_TARGETS)
    p.add_argument("--context-lines", type=int, default=2)
    p.add_argument("--output", default="results/numeric_clamp_candidates.json")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
