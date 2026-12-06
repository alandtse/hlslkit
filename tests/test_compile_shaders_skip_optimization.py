"""Tests for compiling selected shaders with /Od (--skip-optimization)."""

import argparse
import sys
from unittest.mock import MagicMock, patch

import pytest

from hlslkit import compile_shaders
from hlslkit.compile_shaders import (
    SKIP_OPTIMIZATION_LEVEL,
    compile_shader,
    parse_arguments,
    parse_skip_optimization,
    process_warnings_and_errors,
    task_optimization_level,
)
from hlslkit.dedupe import group_variants


def test_parse_skip_optimization_normalizes_file_and_type():
    pairs = parse_skip_optimization(" Shaders/Lighting.hlsl:pshader , Effect.hlsl:PSHADER,,")
    assert pairs == {("lighting.hlsl", "PSHADER"), ("effect.hlsl", "PSHADER")}


def test_parse_skip_optimization_empty_is_empty():
    assert parse_skip_optimization("") == frozenset()


@pytest.mark.parametrize("value", ["Lighting.hlsl", "Lighting.hlsl:GSHADER", ":PSHADER"])
def test_parse_skip_optimization_rejects_malformed_items(value):
    with pytest.raises(ValueError):
        parse_skip_optimization(value)


def test_parse_arguments_reports_bad_skip_optimization():
    argv = ["hlslkit-compile", "--config", "c.yaml", "--skip-optimization", "Lighting.hlsl"]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        parse_arguments(4)


def test_parse_arguments_builds_skip_optimization_set():
    argv = ["hlslkit-compile", "--config", "c.yaml", "--skip-optimization", "Lighting.hlsl:PSHADER"]
    with patch.object(sys, "argv", argv):
        args = parse_arguments(4)
    assert args.skip_optimization_set == {("lighting.hlsl", "PSHADER")}


def _args(skip: str, level: str = "3") -> argparse.Namespace:
    return argparse.Namespace(optimization_level=level, skip_optimization_set=parse_skip_optimization(skip))


def test_task_optimization_level_matches_file_and_type_only():
    args = _args("Lighting.hlsl:PSHADER")
    assert task_optimization_level(("Lighting.hlsl", "PSHADER", "Lighting:Pixel:1", []), args) == "d"
    assert task_optimization_level(("lighting.hlsl", "pshader", "Lighting:Pixel:1", []), args) == "d"
    assert task_optimization_level(("Lighting.hlsl", "VSHADER", "Lighting:Vertex:1", []), args) == "3"
    assert task_optimization_level(("Water.hlsl", "PSHADER", "Water:Pixel:1", []), args) == "3"


@patch("hlslkit.compile_shaders.validate_shader_inputs", return_value=None)
@patch("hlslkit.compile_shaders.subprocess.Popen")
@patch("hlslkit.compile_shaders.os.makedirs")
@patch("hlslkit.compile_shaders.os.path.exists", return_value=True)
def test_compile_shader_skip_optimization_passes_od(_exists, _makedirs, mock_popen, _validate):
    process = MagicMock()
    process.communicate.return_value = ("", "")
    process.returncode = 0
    mock_popen.return_value = process

    result = compile_shader(
        "fxc.exe",
        "Lighting.hlsl",
        "PSHADER",
        "Lighting:Pixel:1",
        [],
        "out",
        "shaders",
        optimization_level=SKIP_OPTIMIZATION_LEVEL,
    )

    assert "/Od" in result["cmd"]
    assert not any(arg.startswith("/O") and arg != "/Od" for arg in result["cmd"])
    assert result["optimization_level"] == SKIP_OPTIMIZATION_LEVEL


def _result(level: str) -> dict:
    return {
        "file": "Lighting.hlsl",
        "entry": "Lighting:Pixel:1",
        "type": "PSHADER",
        "log": "Lighting.hlsl(10,5): warning X4000: use of potentially uninitialized variable (x)",
        "success": True,
        "cmd": [],
        "optimization_level": level,
    }


def test_unoptimized_suppression_applies_only_to_od_results():
    results = [_result(SKIP_OPTIMIZATION_LEVEL), _result("3")]
    new_warnings, _all, _errors, suppressed = process_warnings_and_errors(results, {}, [], {}, ["X4000"])
    assert suppressed == 1
    assert len(new_warnings) == 1


def test_unoptimized_suppression_defaults_to_none():
    _new, _all, _errors, suppressed = process_warnings_and_errors([_result(SKIP_OPTIMIZATION_LEVEL)], {}, [], {})
    assert suppressed == 0


def test_group_variants_keeps_per_task_levels_apart():
    tasks = [
        ("Lighting.hlsl", "PSHADER", "a", []),
        ("Lighting.hlsl", "PSHADER", "b", []),
        ("Other.hlsl", "PSHADER", "c", []),
    ]
    levels = {"a": "d", "b": "d", "c": "3"}
    groups, failures = group_variants(
        tasks,
        lambda task: "same",
        optimization_level=lambda task: levels[task[2]],
        force_partial_precision=False,
        max_workers=1,
    )
    assert failures == 0
    assert groups == [[0, 1], [2]]


def test_compile_task_args_uses_task_level():
    args = argparse.Namespace(
        fxc="fxc.exe",
        extra_includes="",
        debug=False,
        strip_debug_defines=True,
        optimization_level="3",
        skip_optimization_set=parse_skip_optimization("Lighting.hlsl:PSHADER"),
        force_partial_precision=False,
        debug_defines_set=None,
    )
    od = compile_shaders._compile_task_args(("Lighting.hlsl", "PSHADER", "x", []), args, "s", "o")
    o3 = compile_shaders._compile_task_args(("Water.hlsl", "PSHADER", "x", []), args, "s", "o")
    assert od[9] == SKIP_OPTIMIZATION_LEVEL
    assert o3[9] == "3"
