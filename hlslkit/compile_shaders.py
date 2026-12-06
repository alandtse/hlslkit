"""Compile HLSL shaders using fxc.exe and generate a warning/error report.

This script compiles HLSL shaders specified in a YAML configuration file using Microsoft's `fxc.exe` compiler.
It supports parallel compilation, system-adaptive job management, and detailed logging of warnings and errors.
The output includes compiled shader objects and a `new_issues.log` file summarizing new warnings and errors.

Example:
    ```bash
    python compile_shaders.py --config shader_defines.yaml --shader-dir src --output-dir build
    ```

Dependencies:
    - `yaml`: For parsing configuration files.
    - `tqdm`: For progress bars.
    - `psutil` (optional): For system resource monitoring.
    - `gooey` (optional): For GUI support.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from types import FrameType

import yaml
from tqdm import tqdm

from hlslkit.include_graph import (
    build_include_graph,
    normalize_rel,
    select_affected_entrypoints,
)

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

running_processes = set()
running_processes_lock = threading.Lock()
stop_event = threading.Event()

WARNING_REGEX = r"^(.*?)\((\d+(?:,\d+(?:-\d+)?|\:\d+)?)\): warning (\w+): (.+)$"
ERROR_REGEX = r"^(.*?)\((\d+(?:,\d+(?:-\d+)?|\:\d+)?)\): error (\w+): (.+)$"
SKIP_OPTIMIZATION_LEVEL = "d"

try:
    from gooey import Gooey, GooeyParser

    HAS_GOOEY = True
except ImportError:
    Gooey = lambda x: x
    HAS_GOOEY = False


def normalize_path(file_path: str) -> str:
    """Normalize a file path by removing the 'Shaders' prefix and standardizing path separators.

    Args:
        file_path: The file path to normalize

    Returns:
        The normalized file path
    """
    if not file_path:
        return ""
    # Always normalize slashes first
    file_path = file_path.replace("\\", "/")
    # Split on 'Shaders' (case-insensitive) followed by a slash or end of string
    parts = re.split(r"(?i)Shaders(?:/|$)", file_path)
    if len(parts) > 1:
        normalized = parts[-1].strip("/")
        return normalized
    # If no 'Shaders' found, return the path with normalized slashes
    return file_path


def flatten_defines(defines: list) -> list[str]:
    """Flatten a list of defines, removing duplicates while preserving order.

    Args:
        defines (list): List of defines, possibly nested.

    Returns:
        list[str]: Flattened list of unique defines, sorted for deterministic output.

    Example:
        >>> flatten_defines([["A=1", "B"], "C"])
        ['A=1', 'B', 'C']
    """
    flat = []
    for d in defines:
        if isinstance(d, list):
            flat.extend(flatten_defines(d))
        else:
            flat.append(d)
    seen = set()
    result = [d for d in flat if d is not None and not (d in seen or seen.add(d))]
    return sorted(result)


def handle_termination(signum: int | None = None, frame: FrameType | None = None) -> None:
    """Handle termination signals by gracefully shutting down subprocesses.

    Args:
        signum (int | None): Signal number (e.g., SIGINT).
        frame (FrameType | None): Current stack frame.
    """
    logging.warning("Termination signal received. Shutting down gracefully...")
    stop_event.set()
    with running_processes_lock:
        for proc in list(running_processes):
            try:
                logging.info(f"Terminating subprocess: {proc.pid}")
                proc.terminate()
            except Exception:
                logging.exception(f"Failed to terminate process {proc.pid}")
    logging.info("Exiting...")


def validate_shader_inputs(
    fxc_path: str, shader_file: str, output_dir: str, defines: list[str], shader_dir: str
) -> str | None:
    """Validate inputs for shader compilation.

    Args:
        fxc_path (str): Path to fxc.exe.
        shader_file (str): Path to the shader file.
        output_dir (str): Output directory for compiled shaders.
        defines (list[str]): List of preprocessor defines.
        shader_dir (str): Directory containing shader files.

    Returns:
        str | None: Error message if validation fails, else None.

    Example:
        >>> validate_shader_inputs("fxc.exe", "test.hlsl", "build", [], "src")        None
    """
    fxc_executable = shutil.which(fxc_path)
    if not fxc_executable:
        return "fxc.exe not found in PATH or specified path"
    # Determine if shader_dir is a file or directory
    if os.path.isfile(shader_dir):
        shader_file_path = os.path.abspath(shader_file)
    else:
        shader_file_path = os.path.join(shader_dir, os.path.basename(shader_file))
    if not os.path.isfile(shader_file_path) or not shader_file.endswith((".hlsl", ".hlsli")):
        return f"Invalid shader file: {shader_file}"
    abs_output_dir = os.path.abspath(output_dir)
    if not os.path.isdir(abs_output_dir):
        return f"Invalid output directory: {output_dir}"
    valid_define_pattern = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*(?:=[\w\d]+)?$")
    invalid_defines = [d for d in defines if not valid_define_pattern.match(d)]
    if invalid_defines:
        return f"Invalid defines: {invalid_defines}"
    return None


_SHADER_EXTENSIONS = {"VSHADER": ".vso", "PSHADER": ".pso", "CSHADER": ".cso"}
_SHADER_MODELS = {"VSHADER": "vs_5_0", "PSHADER": "ps_5_0", "CSHADER": "cs_5_0"}
_DEFAULT_DEBUG_DEFINES = {"DEBUG", "_DEBUG", "D3D_DEBUG_INFO", "D3DCOMPILE_DEBUG", "D3DCOMPILE_SKIP_OPTIMIZATION"}


def shader_model(shader_type: str) -> str:
    """Return the fxc shader model for a shader type, e.g. VSHADER -> vs_5_0.

    Unknown types fall back to their upper-cased name so they still produce a
    deterministic value; compile_shader rejects them from the extension map.
    """
    return _SHADER_MODELS.get(shader_type.upper(), shader_type.upper())


def shader_output_path(output_dir: str, shader_file: str, shader_type: str, entry: str) -> str | None:
    """Return the compiled blob path for a variant, or None for an unsupported type.

    Shared with dedupe so a copied member blob lands exactly where a normal
    compile of that variant would have written it.
    """
    ext = _SHADER_EXTENSIONS.get(shader_type.upper())
    if ext is None:
        return None
    shader_name_no_ext, _ = os.path.splitext(os.path.basename(shader_file))
    return os.path.join(output_dir, shader_name_no_ext, entry.split(":")[-1] + ext)


def _resolve_shader_inputs(shader_file: str, shader_dir: str) -> tuple[str, str, str]:
    """Resolve the fxc input path, working directory and input basename.

    Single-file mode passes the shader file itself as shader_dir, so its parent
    becomes the working directory (Popen's cwd must be a directory).
    """
    shader_basename = os.path.basename(shader_file)
    if os.path.isfile(shader_dir):
        return os.path.abspath(shader_file), os.path.abspath(os.path.dirname(shader_dir)), shader_basename
    return os.path.join(shader_dir, shader_basename), os.path.abspath(shader_dir), shader_basename


def _build_include_dirs(shader_dir: str, shader_file: str, extra_includes: list[str] | None) -> list[str]:
    """Build the /I directories in the order compile and preprocess both use."""
    include_dirs = []
    if os.path.isdir(shader_dir):
        include_dirs.append(os.path.abspath(shader_dir))
    shader_parent = os.path.abspath(os.path.dirname(shader_file))
    if shader_parent not in include_dirs:
        include_dirs.append(shader_parent)
    if extra_includes:
        for inc in extra_includes:
            inc_path = os.path.abspath(inc)
            if inc_path not in include_dirs:
                include_dirs.append(inc_path)
    return include_dirs


def _strip_defines_for_compile(
    defines: list[str],
    strip_debug_defines: bool,
    debug_defines: set[str] | None,
    shader_file: str,
    entry: str,
) -> list[str]:
    """Apply --strip-debug-defines exactly as both compile and preprocess must."""
    if debug_defines is None:
        debug_defines = _DEFAULT_DEBUG_DEFINES
    if not strip_debug_defines:
        return defines
    # Work on a copy to avoid mutating the shared task definition
    filtered_defines = [d for d in defines if d.split("=", 1)[0].upper() not in debug_defines]
    if "D3DCOMPILE_AVOID_FLOW_CONTROL" not in filtered_defines:
        filtered_defines.append("D3DCOMPILE_AVOID_FLOW_CONTROL")
    logging.debug(
        f"Stripped debug defines and added D3DCOMPILE_AVOID_FLOW_CONTROL for {shader_file}:{entry}. Defines: {filtered_defines}"
    )
    return filtered_defines


def _build_fxc_command(fxc_path: str, base_args: list[str], defines: list[str], include_dirs: list[str]) -> list[str]:
    """Build an fxc argv with the shared /D and /I argument layout."""
    cmd = [fxc_path, *base_args]
    for d in defines:
        cmd.extend(["/D", d])
    for inc in include_dirs:
        cmd.extend(["/I", inc])
    return cmd


def build_preprocess_invocation(
    fxc_path: str,
    shader_file: str,
    entry: str,
    defines: list[str],
    shader_dir: str,
    output_path: str,
    strip_debug_defines: bool = False,
    debug_defines: set[str] | None = None,
    extra_includes: list[str] | None = None,
) -> tuple[list[str], str, str]:
    """Build an fxc /P invocation sharing compile_shader's define/include handling.

    Args:
        fxc_path: Path to fxc.exe.
        shader_file: Shader file as given in the task.
        entry: Entry id, used only in the strip-defines debug log.
        defines: Preprocessor defines before debug stripping.
        shader_dir: Directory containing shader files, or the shader file itself.
        output_path: Destination for fxc's /P preprocessed output.
        strip_debug_defines: Apply the same debug-define stripping as compile_shader.
        debug_defines: Defines treated as debug defines.
        extra_includes: Additional include directories.

    Returns:
        tuple[list[str], str, str]: Command, working directory, and resolved
        shader input path.
    """
    filtered = _strip_defines_for_compile(defines, strip_debug_defines, debug_defines, shader_file, entry)
    shader_path, compile_cwd, shader_basename = _resolve_shader_inputs(shader_file, shader_dir)
    include_dirs = _build_include_dirs(shader_dir, shader_file, extra_includes)
    cmd = _build_fxc_command(fxc_path, ["/P", output_path, shader_basename], filtered, include_dirs)
    return cmd, compile_cwd, shader_path


def compile_shader(
    fxc_path: str,
    shader_file: str,
    shader_type: str,
    entry: str,
    defines: list[str],
    output_dir: str,
    shader_dir: str,
    debug: bool = False,
    strip_debug_defines: bool = False,
    optimization_level: str = "1",
    force_partial_precision: bool = False,
    debug_defines: set[str] | None = None,
    extra_includes: list[str] | None = None,
) -> dict[str, object]:
    """Compile a shader using fxc.exe.

    Args:
        fxc_path (str): Path to fxc.exe.
        shader_file (str): Path to the shader file.
        shader_type (str): Type of shader (VSHADER, PSHADER, CSHADER).
        entry (str): Entry point for the shader.
        defines (list[str]): Preprocessor defines.
        output_dir (str): Output directory for compiled shaders.
        shader_dir (str): Directory containing shader files.
        debug (bool): Enable debug logging.
        strip_debug_defines (bool): Strip debug-related defines.
        optimization_level (str): Optimization level (0-3), or ``d`` for ``/Od``.
        force_partial_precision (bool): Force 16-bit precision.
        debug_defines (set[str] | None): Set of debug defines to strip.
        extra_includes (list[str] | None): List of additional include directories.

    Returns:
        dict[str, any]: Compilation result with file, entry, type, log, success, command and
        optimization level.

    Example:
        >>> compile_shader("fxc.exe", "test.hlsl", "PSHADER", "main:1234", [], "build", "src")
        {'file': 'test.hlsl', 'entry': 'main:1234', 'type': 'PSHADER', 'log': '...', 'success': True,
         'cmd': [...], 'duration_seconds': 0.01}
    """
    if stop_event.is_set():
        return {
            "file": shader_file,
            "entry": entry,
            "type": shader_type,
            "log": "Compilation aborted.",
            "success": False,
            "cmd": [],
            "duration_seconds": 0.0,
        }

    validation_error = validate_shader_inputs(fxc_path, shader_file, output_dir, defines, shader_dir)
    if validation_error:
        logging.error(validation_error)
        return {
            "file": shader_file,
            "entry": entry,
            "type": shader_type,
            "log": validation_error,
            "success": False,
            "cmd": [],
            "duration_seconds": 0.0,
        }

    entry_name = "main"
    output_path = shader_output_path(output_dir, shader_file, shader_type, entry)
    if output_path is None:
        return {
            "file": shader_file,
            "entry": entry,
            "type": shader_type,
            "log": f"Unsupported shader type: {shader_type}",
            "success": False,
            "cmd": [],
            "duration_seconds": 0.0,
        }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    model = shader_model(shader_type)

    shader_file_path, compile_cwd, shader_basename = _resolve_shader_inputs(shader_file, shader_dir)
    if not os.path.exists(shader_file_path):
        error_msg = f"Shader file not found in {shader_dir}: {shader_basename}"
        logging.error(error_msg)
        return {
            "file": shader_file,
            "entry": entry,
            "type": shader_type,
            "log": error_msg,
            "success": False,
            "cmd": [],
            "duration_seconds": 0.0,
        }

    defines = _strip_defines_for_compile(defines, strip_debug_defines, debug_defines, shader_file, entry)
    include_dirs = _build_include_dirs(shader_dir, shader_file, extra_includes)
    base_args = ["/T", model, "/E", entry_name, "/Fo", output_path, "/O" + optimization_level, shader_basename]
    if force_partial_precision:
        base_args.append("/Gfp")
    cmd = _build_fxc_command(fxc_path, base_args, defines, include_dirs)

    log = ""
    success = False
    process = None

    logging.debug(f"Executing command: {' '.join(cmd)}")
    # Defines are sanitized in validate_shader_inputs to prevent injection
    start_time = time.perf_counter()
    try:
        process = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=compile_cwd,
        )
        with running_processes_lock:
            running_processes.add(process)
        stdout, stderr = process.communicate()
        log = stdout + stderr
        success = process.returncode == 0
    except Exception as e:
        log = str(e)
        success = False
    finally:
        with running_processes_lock:
            if process in running_processes:
                running_processes.remove(process)
    duration_seconds = time.perf_counter() - start_time

    if debug:
        logging.debug(f"Command {'failed' if not success else 'succeeded'}: {' '.join(cmd)}")
        logging.debug(f"Output:\n{log}")

    return {
        "file": shader_file,
        "entry": entry,
        "type": shader_type,
        "log": log,
        "success": success,
        "cmd": cmd,
        "duration_seconds": duration_seconds,
        "optimization_level": optimization_level,
    }


def parse_skip_optimization(value: str) -> frozenset[tuple[str, str]]:
    """Parse ``--skip-optimization`` into (lowercase file name, shader type) pairs.

    Args:
        value: Comma-separated ``FILE:TYPE`` items, e.g. ``Lighting.hlsl:PSHADER``.

    Returns:
        frozenset[tuple[str, str]]: The pairs to compile with ``/Od``.

    Raises:
        ValueError: An item is not ``FILE:TYPE`` with a known shader type; the item is the message.
    """
    pairs = set()
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        file_name, _, shader_type = item.rpartition(":")
        if not file_name or shader_type.upper() not in _SHADER_MODELS:
            raise ValueError(item)
        pairs.add((os.path.basename(file_name).lower(), shader_type.upper()))
    return frozenset(pairs)


def task_optimization_level(task: tuple, args: argparse.Namespace) -> str:
    """Return the fxc optimization level for a (file, type, entry, defines) task."""
    if (os.path.basename(task[0]).lower(), task[1].upper()) in getattr(args, "skip_optimization_set", frozenset()):
        return SKIP_OPTIMIZATION_LEVEL
    return args.optimization_level


def parse_shader_configs(config_file: str) -> list[tuple]:
    """Parse shader configurations from a YAML file.

    Args:
        config_file (str): Path to the YAML configuration file.

    Returns:
        list[tuple]: List of tuples containing (file_name, shader_type, entry_name, defines).

    Example:
        >>> parse_shader_configs("shader_defines.yaml")
        [('test.hlsl', 'PSHADER', 'main:1234', ['A=1'])]
    """
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data or "shaders" not in data:
        logging.error("Invalid shader configuration: missing 'shaders' section")
        return []

    tasks = []
    for shader in data["shaders"]:
        file_name = shader["file"]
        if "configs" not in shader:
            logging.warning(f"Skipping shader {file_name}: missing 'configs' section")
            continue
        for shader_type, config in shader["configs"].items():
            if "entries" not in config:
                logging.warning(f"Skipping {shader_type} in {file_name}: missing 'entries'")
                continue
            common_defines = config.get("common_defines", [])
            if not isinstance(common_defines, list):
                logging.warning(f"common_defines is not a list in shader config: {file_name}")
                common_defines = []
            for entry in config["entries"]:
                entry_name = entry["entry"]
                entry_defines = entry.get("defines", [])
                if not isinstance(entry_defines, list):
                    logging.warning(f"entry defines is not a list in shader config: {file_name}")
                    entry_defines = []
                defines = flatten_defines(common_defines + entry_defines)
                tasks.append((file_name, shader_type, entry_name, defines))

    return tasks


def load_baseline_warnings(config_file: str) -> dict:
    """Load baseline warnings from a YAML configuration file.

    Args:
        config_file (str): Path to the YAML configuration file.

    Returns:
        dict: Dictionary of baseline warnings.

    Example:
        >>> load_baseline_warnings("shader_defines.yaml")
        {'x3206:implicit truncation': {'code': 'X3206', 'message': 'implicit truncation', 'instances': {...}}}
    """
    baseline_warnings = {}
    if config_file and os.path.exists(config_file):
        try:
            with open(config_file, encoding="utf-8") as f:
                config_data = yaml.safe_load(f)
                if config_data and "warnings" in config_data:
                    baseline_warnings = {k.lower(): v for k, v in config_data["warnings"].items()}
        except Exception as e:
            logging.warning(f"Failed to load baseline warnings from {config_file}: {e}")
    return baseline_warnings


def build_defines_lookup(config_file: str) -> dict:
    """Build a lookup table for shader defines from a YAML configuration.

    Args:
        config_file (str): Path to the YAML configuration file.

    Returns:
        dict: Lookup table mapping shader keys to (shader_type, defines).

    Example:
        >>> build_defines_lookup("shader_defines.yaml")
        {'test.hlsl:main:1234': ('PSHADER', ['A=1'])}
    """
    defines_lookup = {}
    if config_file and os.path.exists(config_file):
        try:
            with open(config_file, encoding="utf-8") as f:
                config_data = yaml.safe_load(f)
                if config_data and "shaders" in config_data:
                    for shader in config_data["shaders"]:
                        file_name = shader["file"]
                        for shader_type, config in shader.get("configs", {}).items():
                            for entry in config.get("entries", []):
                                entry_name = entry["entry"]
                                defines = flatten_defines(config.get("common_defines", []) + entry.get("defines", []))
                                defines_lookup[f"{file_name}:{entry_name}".lower()] = (
                                    shader_type,
                                    defines,
                                )
        except Exception as e:
            logging.warning(f"Failed to load shader configs from {config_file}: {e}")
    return defines_lookup


class IssueHandler:
    """Base class for handling compilation issues (warnings and errors)."""

    def __init__(self, result: dict):
        self.result = result
        self.file_name = os.path.basename(result["file"])
        self.shader_key = f"{self.file_name}:{result['entry']}"
        # Store both original and lowercase versions for lookups
        self.shader_key_lower = self.shader_key.lower()
        self.context = {"shader_type": result["type"], "entry_point": result["entry"]}

    def normalize_location(self, file_path: str, line_info: str) -> str:
        """Normalize file path and create location string."""
        norm_file_path = normalize_path(file_path)
        return f"{norm_file_path}:{line_info}"

    def create_issue_data(self, code: str, message: str, location: str) -> dict:
        """Create a standardized issue data structure."""
        return {"code": code, "message": message, "location": location, "context": self.context.copy()}

    def add_to_instances(self, instances: dict, location: str, issue_data: dict) -> None:
        """Add an issue to the instances dictionary."""
        if location not in instances:
            instances[location] = []
        if not any(
            i["code"] == issue_data["code"] and i["message"] == issue_data["message"] for i in instances[location]
        ):
            instances[location].append(issue_data)


class WarningHandler(IssueHandler):
    """Handler for compilation warnings."""

    def process(
        self,
        line: str,
        baseline_warnings: dict,
        suppress_warnings: list[str],
        all_warnings: dict,
        new_warnings_dict: dict,
        suppressed_count: int,
    ) -> tuple[dict, dict, int]:
        warning_match = re.match(WARNING_REGEX, line)
        if not warning_match:
            return all_warnings, new_warnings_dict, suppressed_count

        file_path, line_info, warning_code, warning_msg = warning_match.groups()
        location = self.normalize_location(file_path, line_info)
        warning_key = f"{warning_code}:{warning_msg}".lower()

        if warning_code.lower() in suppress_warnings:
            suppressed_count += 1
            logging.debug(f"Suppressed warning: {warning_code} at {location}")
            return all_warnings, new_warnings_dict, suppressed_count

        # Always use dict format for all_warnings
        if warning_key not in all_warnings or not isinstance(all_warnings[warning_key], dict):
            all_warnings[warning_key] = {"code": warning_code, "message": warning_msg, "instances": {}}
        if location not in all_warnings[warning_key]["instances"]:
            all_warnings[warning_key]["instances"][location] = {"entries": []}
        if self.context["entry_point"] not in all_warnings[warning_key]["instances"][location]["entries"]:
            all_warnings[warning_key]["instances"][location]["entries"].append(self.context["entry_point"])

        # Check if this is a new warning
        is_new_warning = True
        if warning_key in baseline_warnings:
            baseline_data = baseline_warnings[warning_key]
            instances = baseline_data.get("instances", {})
            if isinstance(instances, dict):
                baseline_count = sum(
                    1
                    for _loc, _inst in instances.items()
                    if self.context["entry_point"].lower() in [e.lower() for e in _inst.get("entries", [])]
                )
            else:  # legacy list format - count every occurrence
                baseline_count = len(instances)
                # Convert all_warnings to dict format if needed
                if not isinstance(all_warnings[warning_key], dict):
                    all_warnings[warning_key] = {"code": warning_code, "message": warning_msg, "instances": {}}
                for loc in instances:
                    if loc not in all_warnings[warning_key]["instances"]:
                        all_warnings[warning_key]["instances"][loc] = {"entries": []}
                    if self.context["entry_point"] not in all_warnings[warning_key]["instances"][loc]["entries"]:
                        all_warnings[warning_key]["instances"][loc]["entries"].append(self.context["entry_point"])
            current_instances = all_warnings[warning_key]["instances"]
            current_count = sum(
                1
                for _loc, _inst in current_instances.items()
                if self.context["entry_point"].lower() in [e.lower() for e in _inst.get("entries", [])]
            )
            is_new_warning = current_count > baseline_count

        if is_new_warning:
            warning_str = f"{self.shader_key}:{warning_code}: {warning_msg} ({location})"
            context_warning_key = (
                f"{warning_key}:{self.context['shader_type']}:{self.context['entry_point']}:{location.lower()}"
            )
            if context_warning_key not in new_warnings_dict:
                new_warnings_dict[context_warning_key] = {
                    "warning_key": warning_key,
                    "location": location,
                    "code": warning_code,
                    "message": warning_msg,
                    "example": warning_str,
                    "entries": [],
                    "instances": {},
                }
            if self.context["entry_point"] not in new_warnings_dict[context_warning_key]["entries"]:
                new_warnings_dict[context_warning_key]["entries"].append(self.context["entry_point"])
            if location not in new_warnings_dict[context_warning_key]["instances"]:
                new_warnings_dict[context_warning_key]["instances"][location] = {"entries": []}
            if (
                self.context["entry_point"]
                not in new_warnings_dict[context_warning_key]["instances"][location]["entries"]
            ):
                new_warnings_dict[context_warning_key]["instances"][location]["entries"].append(
                    self.context["entry_point"]
                )

        return all_warnings, new_warnings_dict, suppressed_count


class ErrorHandler(IssueHandler):
    """Handler for compilation errors."""

    def process(self, line: str, errors: dict) -> dict:
        """Process an error line."""
        error_match = re.match(ERROR_REGEX, line)
        if not error_match:
            return errors

        file_path, line_info, error_code, error_msg = error_match.groups()
        location = self.normalize_location(file_path, line_info)

        if self.shader_key_lower not in errors:
            errors[self.shader_key_lower] = {"instances": {}, "entries": [], "type": self.context["shader_type"]}

        error_data = self.create_issue_data(error_code, error_msg, location)
        self.add_to_instances(errors[self.shader_key_lower]["instances"], location, error_data)

        if self.context["entry_point"] not in errors[self.shader_key_lower]["entries"]:
            errors[self.shader_key_lower]["entries"].append(self.context["entry_point"])

        return errors


def process_single_warning(
    line: str,
    result: dict,
    baseline_warnings: dict,
    suppress_warnings: list[str],
    all_warnings: dict,
    new_warnings_dict: dict,
    suppressed_warnings_count: int,
) -> tuple[dict, dict, int]:
    """Process a single warning line from compilation output."""
    handler = WarningHandler(result)
    return handler.process(
        line, baseline_warnings, suppress_warnings, all_warnings, new_warnings_dict, suppressed_warnings_count
    )


def process_single_error(line: str, result: dict, errors: dict) -> dict:
    """Process a single error line from compilation output."""
    handler = ErrorHandler(result)
    return handler.process(line, errors)


def _add_deduped_failure_errors(results: list[dict], errors: dict) -> None:
    """Name every variant of a failed deduplicated group in the error report.

    Members reuse the representative's compiler output, so a failure whose log
    has no parseable fxc error line would otherwise be invisible for the whole
    group. Only results carrying ``deduped_from`` are touched, leaving
    non-dedupe reports byte-for-byte unchanged.
    """
    failed_members = [r for r in results if r.get("deduped_from") and not r.get("success")]
    if not failed_members:
        return
    by_representative: dict[str, list[dict]] = {}
    for result in failed_members:
        by_representative.setdefault(result["deduped_from"], []).append(result)

    for representative_key, members in by_representative.items():
        representative = next(
            (r for r in results if not r.get("deduped_from") and f"{r['file']}:{r['entry']}" == representative_key),
            None,
        )
        variants = [representative, *members] if representative is not None else members
        for result in variants:
            shader_key = f"{os.path.basename(result['file'])}:{result['entry']}".lower()
            if shader_key in errors:
                continue
            handler = ErrorHandler(result)
            location = f"{normalize_path(result['file'])}:0"
            errors[shader_key] = {
                "instances": {
                    location: [handler.create_issue_data("DEDUPE", "deduplicated compilation failed", location)]
                },
                "entries": [result["entry"]],
                "type": result["type"],
            }


def process_warnings_and_errors(
    results: list[dict],
    baseline_warnings: dict,
    suppress_warnings: list[str],
    defines_lookup: dict,
    unoptimized_suppress_warnings: list[str] | None = None,
) -> tuple[list[dict], dict, dict, int]:
    """Process warnings and errors from shader compilation results.

    Args:
        results (list[dict]): List of compilation results.
        baseline_warnings (dict): Baseline warnings for comparison.
        suppress_warnings (list[str]): Warning codes to suppress.
        defines_lookup (dict): Lookup table for shader defines.
        unoptimized_suppress_warnings (list[str] | None): Extra codes suppressed only in
            results compiled with ``/Od``.

    Returns:
        tuple[list[dict], dict, dict, int]: New warnings, all warnings, errors, and suppressed warning count.
    """
    all_warnings = {}
    errors = {}
    new_warnings_dict = {}
    suppressed_warnings_count = 0
    suppress_warnings = [code.lower() for code in (suppress_warnings or [])]
    unoptimized_suppress = suppress_warnings + [code.lower() for code in (unoptimized_suppress_warnings or [])]

    for result in results:
        if not result.get("log"):
            continue
        unoptimized = result.get("optimization_level") == SKIP_OPTIMIZATION_LEVEL
        log_lines = result["log"].splitlines()
        for line in log_lines:
            all_warnings, new_warnings_dict, suppressed_warnings_count = process_single_warning(
                line,
                result,
                baseline_warnings,
                unoptimized_suppress if unoptimized else suppress_warnings,
                all_warnings,
                new_warnings_dict,
                suppressed_warnings_count,
            )
            errors = process_single_error(line, result, errors)

    _add_deduped_failure_errors(results, errors)

    return (
        list(new_warnings_dict.values()),
        all_warnings,
        errors,
        suppressed_warnings_count,
    )


def log_new_issues(
    new_warnings: list[dict], errors: dict, results: list[dict], output_dir: str, defines_lookup: dict
) -> None:
    """Log new warnings and errors to a unified file.

    Args:
        new_warnings (list[dict]): List of new warnings.
        errors (dict): Dictionary of compilation errors.
        results (list[dict]): Compilation results.
        output_dir (str): Directory to save the log file.
        defines_lookup (dict): Lookup table for shader defines.
    """

    issue_logger = logging.getLogger("new_issues")
    issue_logger.setLevel(logging.INFO)
    issue_handler = logging.FileHandler(os.path.join(output_dir, "new_issues.log"), mode="w", encoding="utf-8")
    issue_handler.setFormatter(logging.Formatter("%(message)s"))
    issue_logger.addHandler(issue_handler)
    issue_logger.propagate = False

    # Calculate totals
    total_warnings = sum(get_instance_count(w) for w in new_warnings)
    total_warning_entries = sum(
        sum(len(loc_data["entries"]) for loc_data in w["instances"].values()) for w in new_warnings
    )
    total_errors = sum(len(e) for e in errors.values())

    # Header with summary
    issue_logger.info("=" * 80)
    issue_logger.info("NEW SHADER COMPILATION ISSUES DETECTED")
    issue_logger.info("=" * 80)
    issue_logger.info(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    issue_logger.info(
        f"New warnings: {len(new_warnings)} types, {total_warnings} instances, {total_warning_entries} shader combinations"
    )
    issue_logger.info(f"Compilation errors: {total_errors} total errors")
    issue_logger.info("=" * 80)
    issue_logger.info("")

    # Log compilation errors first (they're more critical)
    if errors:
        issue_logger.info("COMPILATION ERRORS")
        issue_logger.info("=" * 60)
        issue_logger.info("")

        for shader_key, error_data in errors.items():
            shader_file = normalize_path(shader_key.split(":")[0])
            entry_point = ":".join(shader_key.split(":")[1:]) if ":" in shader_key else "unknown"
            shader_type = error_data.get("type", "unknown")

            issue_logger.info(f"ERROR in {shader_file} (entry: {entry_point}, type: {shader_type}):")
            issue_logger.info("-" * 40)

            # Group errors by location for better context
            for location, error_instances in error_data["instances"].items():
                issue_logger.info(f"  Location: {location}")
                for error in error_instances:
                    issue_logger.info(f"    Error Code: {error['code']}")
                    issue_logger.info(f"    Message: {error['message']}")
                    if error.get("context"):
                        issue_logger.info(
                            f"    Context: {error['context']['shader_type']} - {error['context']['entry_point']}"
                        )
                    issue_logger.info("")

            issue_logger.info("=" * 40)
            issue_logger.info("")

    # Log new warnings
    if new_warnings:
        issue_logger.info("NEW WARNINGS")
        issue_logger.info("=" * 60)
        issue_logger.info("")

        # Sort warnings by total entry count (impact) - highest first
        sorted_warnings = sorted(
            new_warnings,
            key=lambda w: sum(len(loc_data["entries"]) for loc_data in w["instances"].values()),
            reverse=True,
        )

        for i, warning in enumerate(sorted_warnings, 1):
            # Calculate total entries for this warning
            warning_entry_count = sum(len(loc_data["entries"]) for loc_data in warning["instances"].values())

            issue_logger.info(f"WARNING #{i}: {warning['code']} - {warning['message']}")
            issue_logger.info(f"Affected shader combinations: {warning_entry_count}")
            issue_logger.info("-" * 60)

            # Show each location where this warning occurs
            for location, location_data in warning["instances"].items():
                entry_count = len(location_data["entries"])
                issue_logger.info(f"Location: {location} ({entry_count} combinations)")

                # Show the actual compilation output for this location
                for result in results:
                    shader_key = f"{normalize_path(os.path.basename(result['file']))}:{result['entry']}"
                    if shader_key in location_data["entries"]:
                        if result.get("log"):
                            log_lines = result["log"].splitlines()
                            warning_lines = [
                                line for line in log_lines if warning["code"] in line and location.split(":")[0] in line
                            ]
                            if warning_lines:
                                warning_line_index = log_lines.index(warning_lines[0])
                                context_start = max(0, warning_line_index - 2)
                                context_end = min(len(log_lines), warning_line_index + 3)
                                context = log_lines[context_start:context_end]
                                issue_logger.info("  Compiler output context:")
                                for ctx_line in context:
                                    issue_logger.info(f"    {ctx_line}")
                        break

                issue_logger.info("")

            issue_logger.info("=" * 60)
            issue_logger.info("")

    # Summary section
    issue_logger.info("SUMMARY")
    issue_logger.info("=" * 60)
    if total_errors > 0:
        issue_logger.info(f"ACTION REQUIRED: Fix {total_errors} compilation errors before proceeding.")
    if total_warnings > 0:
        issue_logger.info(
            f"RECOMMENDED: Address {total_warnings} new warnings across {total_warning_entries} shader combinations."
        )
    if total_errors == 0 and total_warnings == 0:
        issue_logger.info("No new issues detected - compilation is clean!")
    issue_logger.info("=" * 80)

    issue_handler.close()
    issue_logger.removeHandler(issue_handler)


def parse_args_for_defaults() -> dict[str, object]:
    """Parse command-line arguments to extract default values.

    Returns:
        dict[str, any]: Dictionary of default argument values.
    """
    arg_dict = {}
    args = [arg for arg in sys.argv[1:] if arg != "--ignore-gooey"]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in [
            "--fxc",
            "--shader-dir",
            "--output-dir",
            "--config",
            "--suppress-warnings",
            "--optimization-level",
            "--timing-report",
            "--dedupe-verify",
        ]:
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                arg_dict[arg.lstrip("-")] = args[i + 1]
                i += 2
            else:
                i += 1
        elif arg in ["--jobs", "--max-warnings"]:
            if i + 1 < len(args):
                try:
                    arg_dict[arg.lstrip("-")] = int(args[i + 1])
                    i += 2
                except ValueError:
                    i += 2
            else:
                i += 1
        elif arg in [
            "-d",
            "--debug",
            "-g",
            "--gui",
            "--strip-debug-defines",
            "--force-partial-precision",
            "--dedupe",
        ]:
            arg_dict[arg.lstrip("-")] = True
            i += 1
        else:
            i += 1
    return arg_dict


def count_fxc_processes() -> int:
    """Count the number of running fxc.exe processes.

    Returns:
        int: Number of fxc.exe processes.
    """
    if not HAS_PSUTIL:
        return 0
    count = 0
    for proc in psutil.process_iter(["name"]):
        try:
            if proc.info["name"].lower() == "fxc.exe":
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return count


def _ci_job_ceiling(cpu_count: int) -> int:
    """CI job ceiling: dedicated runners don't need cores reserved for other work."""
    return min(max(cpu_count - 1, 2), 4)


def get_system_adaptive_jobs(
    cpu_count: int, physical_cores: int | None, is_ci: bool, avg_cpu: float
) -> tuple[int, str]:
    """Determine the optimal number of parallel jobs based on system resources.

    Args:
        cpu_count (int): Total CPU cores.
        physical_cores (int | None): Physical CPU cores.
        is_ci (bool): Whether running in a CI environment.
        avg_cpu (float): Average CPU usage.

    Returns:
        tuple[int, str]: Number of jobs and reason for selection.
    """
    if is_ci:
        # In CI environments, be more aggressive with job allocation since runners are dedicated
        jobs = _ci_job_ceiling(cpu_count)
        reason = "auto-detected for CI environment (aggressive)"
        if HAS_PSUTIL:
            try:
                cpu_usage = psutil.cpu_percent(interval=0.5)
                mem_usage = psutil.virtual_memory().percent
                if cpu_usage > 90 or mem_usage > 95:
                    jobs = min(max(cpu_count // 2, 2), 4)
                    reason = (
                        f"auto-detected for CI, high CPU ({cpu_usage:.1f}%) or memory ({mem_usage:.1f}%) - conservative"
                    )
                # For low load, keep the aggressive setting
            except Exception as e:
                logging.debug(f"Failed to check system usage in CI: {e}")
        return jobs, reason

    max_jobs = min(physical_cores or 24, cpu_count - 2) if physical_cores else min(cpu_count - 2, 24)
    if HAS_PSUTIL:
        try:
            cpu_usage = psutil.cpu_percent(interval=0.5)
            mem_usage = psutil.virtual_memory().percent
            if cpu_usage < 70 and mem_usage < 90:
                jobs = max_jobs
                reason = f"auto-detected, low CPU ({cpu_usage:.1f}%), low memory ({mem_usage:.1f}%)"
            elif cpu_usage < 90 and mem_usage < 95:
                jobs = max(int(max_jobs * 0.85), 6)
                reason = f"auto-detected, moderate CPU ({cpu_usage:.1f}%), moderate memory ({mem_usage:.1f}%)"
            else:
                jobs = max(int(max_jobs * 0.6), 6)
                reason = f"auto-detected, high CPU ({cpu_usage:.1f}%) or memory ({mem_usage:.1f}%)"
            job_levels = [6, 8, 12, 16, 20, 24]
            jobs = min(job_levels, key=lambda x: abs(x - jobs))
        except Exception as e:
            logging.debug(f"Failed to check system usage: {e}")
            jobs = max_jobs
            reason = "auto-detected, system usage check failed"
    else:
        jobs = max_jobs
        reason = "auto-detected, no psutil available"

    return jobs, reason


def parse_arguments(default_jobs: int) -> argparse.Namespace:
    """Parse command-line arguments for the shader compiler.

    Args:
        default_jobs (int): Default number of parallel jobs.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    defaults = parse_args_for_defaults()
    is_gui_mode = HAS_GOOEY and ("--gui" in sys.argv or "-g" in sys.argv)
    parser_class = GooeyParser if is_gui_mode else argparse.ArgumentParser
    parser = parser_class(description="Compile shaders using fxc.exe.")
    parser.add_argument(
        "--fxc",
        default=defaults.get("fxc"),
        help="Path to fxc.exe (optional if it's in PATH)",
    )
    parser.add_argument(
        "--shader-dir",
        default=defaults.get("shader-dir", "build/aio/Shaders"),
        help="Directory containing shader files",
    )
    parser.add_argument(
        "--output-dir",
        default=defaults.get("output-dir", "build/ShaderCache"),
        help="Output directory for compiled shaders",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Shader defines YAML file",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=defaults.get("jobs", default_jobs),
        help="Number of parallel jobs (default: dynamic, based on system usage)",
    )
    parser.add_argument(
        "--max-warnings",
        type=int,
        default=defaults.get("max-warnings", 0),
        help="Warning control: positive=max new warnings, negative=must eliminate N baseline warnings, 0=no new warnings",
    )
    parser.add_argument(
        "--suppress-warnings",
        default=defaults.get("suppress-warnings", ""),
        help="Comma-separated list of warning codes to suppress (e.g., X1519,X3206)",
    )
    parser.add_argument(
        "--strip-debug-defines",
        action="store_true",
        default=defaults.get("strip-debug-defines", False),
        help="Strip debug defines for release shaders",
    )
    parser.add_argument(
        "--optimization-level",
        default=defaults.get(
            "optimization-level",
            "3" if defaults.get("strip-debug-defines", False) else "1",
        ),
        choices=["0", "1", "2", "3"],
        help="Optimization level (0=none, 1=default, 2=aggressive, 3=max)",
    )
    parser.add_argument(
        "--skip-optimization",
        default=defaults.get("skip-optimization", ""),
        help="Comma-separated FILE:TYPE pairs compiled with /Od instead of --optimization-level "
        "(e.g., Lighting.hlsl:PSHADER,Effect.hlsl:PSHADER)",
    )
    parser.add_argument(
        "--skip-optimization-suppress-warnings",
        default=defaults.get("skip-optimization-suppress-warnings", ""),
        help="Comma-separated warning codes suppressed only for --skip-optimization shaders (e.g., X4000)",
    )
    parser.add_argument(
        "--force-partial-precision",
        action="store_true",
        default=defaults.get("force-partial-precision", False),
        help="Force partial precision (16-bit floats) for performance",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        default=defaults.get("debug", False),
        help="Enable debug output",
    )
    parser.add_argument(
        "--debug-defines",
        default=defaults.get(
            "debug-defines", "DEBUG,_DEBUG,D3D_DEBUG_INFO,D3DCOMPILE_DEBUG,D3DCOMPILE_SKIP_OPTIMIZATION"
        ),
        help="Comma-separated list of defines to treat as debug (default: common debug defines)",
    )
    parser.add_argument(
        "--extra-includes",
        default=defaults.get("extra-includes", ""),
        help="Comma-separated list of additional include directories for fxc.exe",
    )
    parser.add_argument(
        "--changed-files",
        default=defaults.get("changed-files", ""),
        help=(
            "Incremental validation: comma-separated list of changed shader files "
            "(relative to --shader-dir), or @path to read newline-separated paths "
            "from a file. Only entry-point shaders that transitively #include a "
            "changed file are compiled. Any changed path not found in the shader "
            "tree triggers a safe fallback to full validation."
        ),
    )
    parser.add_argument(
        "--emit-cache-manifest",
        default=defaults.get("emit-cache-manifest", ""),
        help=(
            "Path to write a content-digest Manifest.json for --output-dir, "
            "matching the runtime's manifest-first disk-cache validity check "
            "(see hlslkit.shader_digest). Windows-only. Empty (default) skips it."
        ),
    )
    parser.add_argument(
        "--manifest-global-defines",
        default=defaults.get("manifest-global-defines", ""),
        help=(
            "Global preprocessor state to fold into --emit-cache-manifest's "
            "digests, matching the runtime's GetGlobalDefinesDigest for the "
            "install this cache targets, e.g. 'VR;' for a VR runtime. Default "
            "'' matches a default SE install (no Developer Mode, no custom "
            "Shader Defines)."
        ),
    )
    parser.add_argument(
        "--timing-report",
        default=defaults.get("timing-report", ""),
        help=(
            "Path to write a JSON per-shader compile-time report (one entry per "
            "file+entry variant, sorted by duration descending), for finding "
            "compile-time hot spots across a full run. Empty (default) skips it "
            "and adds no overhead beyond a perf_counter() wrap per fxc.exe call."
        ),
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        default=defaults.get("dedupe", False),
        help=(
            "Compile one representative per group of variants whose preprocessed "
            "text is identical (after stripping #line directives), then reuse its "
            "blob and diagnostics for the other members. Off by default."
        ),
    )
    parser.add_argument(
        "--dedupe-verify",
        type=float,
        default=defaults.get("dedupe-verify", 2.0),
        help=(
            "With --dedupe, fully recompile this percentage of deduplicated "
            "variants and compare their blob bytes and compiler log against the "
            "representative's. 0 disables the check (default: 2.0)."
        ),
    )
    if not is_gui_mode:
        parser.add_argument("-g", "--gui", action="store_true", help="Run with GUI")
    args = parser.parse_args()

    # Validate jobs argument
    if args.jobs <= 0:
        parser.error("--jobs must be a positive integer")

    if not 0 <= args.dedupe_verify <= 100:
        parser.error("--dedupe-verify must be between 0 and 100")
    args.dedupe_verify_failed = False

    # Pre-compute debug defines set to avoid repeated parsing
    if args.debug_defines and args.debug_defines.strip():
        args.debug_defines_set = {d.strip().upper() for d in args.debug_defines.split(",") if d.strip()} or None
    else:
        args.debug_defines_set = None

    args.changed_files_list = parse_changed_files(args.changed_files)

    try:
        args.skip_optimization_set = parse_skip_optimization(args.skip_optimization)
    except ValueError as error:
        parser.error(f"--skip-optimization: expected FILE:TYPE with TYPE in {sorted(_SHADER_MODELS)}, got {error}")

    return args


def parse_changed_files(value: str) -> list[str]:
    """Parse the ``--changed-files`` argument into a list of paths.

    Accepts a comma-separated list, or ``@path`` to read newline-separated
    paths from a file (handy for long CI change sets that exceed shell limits).
    Returns an empty list when no value is given (full validation).
    """
    if not value or not value.strip():
        return []
    value = value.strip()
    if value.startswith("@"):
        list_path = value[1:]
        try:
            with open(list_path, encoding="utf-8") as f:
                entries = f.read().splitlines()
        except OSError:
            logging.exception("--changed-files: could not read list file '%s'", list_path)
            return []
    else:
        entries = value.split(",")
    return [e.strip() for e in entries if e.strip()]


def setup_environment(args: argparse.Namespace) -> tuple[int, int | None, bool]:
    """Set up the environment for shader compilation.

    Args:
        args (argparse.Namespace): Command-line arguments.

    Returns:
        tuple[int, int | None, bool]: CPU count, physical cores, and CI environment flag.
    """
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )
    signal.signal(signal.SIGINT, handle_termination)
    signal.signal(signal.SIGTERM, handle_termination)
    is_ci = os.getenv("GITHUB_ACTIONS") == "true"
    cpu_count = os.cpu_count() or 4
    physical_cores = (
        psutil.cpu_count(logical=False) if HAS_PSUTIL and psutil.cpu_count(logical=False) is not None else None
    )
    return cpu_count, physical_cores, is_ci


def adjust_target_jobs(
    target_jobs: int,
    cpu_count: int,
    physical_cores: int | None,
    is_ci: bool,
    cpu_usages: deque,
    completed_tasks: int,
) -> tuple[int, str]:
    """Adjust the number of parallel jobs based on system resource usage.

    Args:
        target_jobs (int): Current number of jobs.
        cpu_count (int): Total CPU cores.
        physical_cores (int | None): Physical CPU cores.
        is_ci (bool): Whether running in a CI environment.
        cpu_usages (deque): Recent CPU usage measurements.
        completed_tasks (int): Number of completed tasks.

    Returns:
        tuple[int, str]: Adjusted number of jobs and reason.
    """
    if completed_tasks < 20:
        # Must match get_system_adaptive_jobs's CI ceiling, not the local-dev formula.
        if is_ci:
            max_jobs = _ci_job_ceiling(cpu_count)
        else:
            max_jobs = min(physical_cores or 24, cpu_count - 2) if physical_cores else min(cpu_count - 2, 24)
        return max_jobs, "initial max jobs for first 20 tasks"

    try:
        cpu_usage = psutil.cpu_percent(interval=0.5)
        mem_usage = psutil.virtual_memory().percent
        cpu_usages.append(cpu_usage)
        avg_cpu = sum(cpu_usages) / len(cpu_usages) if cpu_usages else cpu_usage
        new_jobs, reason = get_system_adaptive_jobs(cpu_count, physical_cores, is_ci, avg_cpu)
        if abs(new_jobs - target_jobs) > 2:
            fxc_count = count_fxc_processes()
            logging.info(
                f"Adjusting active jobs to {new_jobs} ({reason}, avg CPU {avg_cpu:.1f}%, memory {mem_usage:.1f}%, fxc_processes={fxc_count})"
            )
            return new_jobs, reason
    except Exception as e:
        logging.debug(f"Failed to check system usage: {e}")
    return target_jobs, "no adjustment"


def filter_tasks_by_changed_files(
    config_tasks: list[tuple], changed_files: list[str], shader_dir: str
) -> tuple[list[tuple], bool]:
    """Narrow config tasks to those affected by a set of changed files.

    Builds the ``#include`` dependency graph for ``shader_dir`` and keeps only
    the compilation tasks whose entry-point file transitively includes (or is)
    a changed file.

    Safety contract: if any changed path cannot be located in the shader tree,
    this returns the **full** task list unchanged so validation is never
    silently narrowed on an unexpected input (renamed/moved files, a path the
    caller failed to translate, etc.).

    Args:
        config_tasks: Tasks from :func:`parse_shader_configs`; ``task[0]`` is the
            entry-point file path relative to the shader root.
        changed_files: Changed shader files, relative to ``shader_dir``.
        shader_dir: Root directory of the assembled shader sources.

    Returns:
        ``(tasks, incremental_noop)``. ``incremental_noop`` is True only when the
        changed files resolved cleanly but affect zero entry-point shaders
        (a legitimate "nothing to do", distinct from an error).
    """
    graph = build_include_graph(shader_dir)
    entry_files = {normalize_rel(task[0]) for task in config_tasks}

    normalized_changed = []
    for changed in changed_files:
        norm = normalize_rel(changed.replace("\\", "/"))
        if norm not in graph:
            logging.warning(
                f"Incremental validation: changed file '{changed}' not found in shader tree "
                f"'{shader_dir}'; falling back to FULL validation for safety."
            )
            return config_tasks, False
        normalized_changed.append(norm)

    affected_entries = select_affected_entrypoints(graph, normalized_changed, entry_files)
    if not affected_entries:
        return [], True

    filtered = [task for task in config_tasks if normalize_rel(task[0]) in affected_entries]
    logging.info(
        f"Incremental validation: {len(affected_entries)}/{len(entry_files)} entry-point shaders "
        f"affected by {len(normalized_changed)} changed file(s) -> "
        f"{len(filtered)}/{len(config_tasks)} variants selected."
    )
    return filtered, False


def initialize_compilation(
    args: argparse.Namespace, cpu_count: int, physical_cores: int | None, is_ci: bool
) -> tuple[int, int, str, list[tuple]]:
    """Initialize compilation settings and tasks.

    Args:
        args (argparse.Namespace): Command-line arguments.
        cpu_count (int): Total CPU cores.
        physical_cores (int | None): Physical CPU cores.
        is_ci (bool): Whether running in a CI environment.

    Returns:
        tuple[int, int, str, list[tuple]]: Max workers, target jobs, jobs reason, and tasks.
    """
    max_workers = min(physical_cores or 24, cpu_count - 2) if physical_cores else min(cpu_count - 2, 24)
    default_jobs = 4
    if args.jobs and args.jobs != default_jobs:
        target_jobs = args.jobs
        jobs_reason = "user-specified"
    else:
        target_jobs, jobs_reason = get_system_adaptive_jobs(cpu_count, physical_cores, is_ci, avg_cpu=0.0)

    # max_workers is the ThreadPoolExecutor's real size; must not undercut target_jobs.
    max_workers = max(max_workers, target_jobs)

    if not args.fxc:
        args.fxc = shutil.which("fxc.exe")
        if not args.fxc:
            logging.error("fxc.exe not found in PATH. Please specify with --fxc.")
            return max_workers, target_jobs, jobs_reason, []

    if not os.path.exists(args.shader_dir):
        logging.error(f"Shader directory or file not found: {args.shader_dir}")
        return max_workers, target_jobs, jobs_reason, []
    if not os.path.exists(args.config):
        logging.error(f"Configuration file not found: {args.config}")
        return max_workers, target_jobs, jobs_reason, []

    tasks = []
    config_tasks = parse_shader_configs(args.config)

    # Incremental validation: narrow config_tasks to entry-point shaders that
    # transitively include a changed file. Only meaningful in directory mode
    # (single-file mode already targets one shader).
    changed_files = getattr(args, "changed_files_list", None)
    if changed_files and not os.path.isfile(args.shader_dir):
        config_tasks, incremental_noop = filter_tasks_by_changed_files(config_tasks, changed_files, args.shader_dir)
        if incremental_noop:
            logging.info(
                "Incremental validation: no entry-point shaders are affected by the changed files; nothing to compile."
            )
            return max_workers, target_jobs, jobs_reason, []

    # If shader_dir is a file, only compile that file (with all its variants from config)
    if os.path.isfile(args.shader_dir):
        shader_file_path = os.path.abspath(args.shader_dir)
        shader_file_name = os.path.basename(shader_file_path)
        found = False
        for file_name, shader_type, entry_name, defines in config_tasks:
            if os.path.basename(file_name) == shader_file_name:
                found = True
                tasks.append((shader_file_path, shader_type, entry_name, defines))
        if not found:
            logging.error(f"Shader file {shader_file_name} not found in config {args.config}")
            return max_workers, target_jobs, jobs_reason, []
    else:
        # Directory mode (existing logic)
        for file_name, shader_type, entry_name, defines in config_tasks:
            shader_file = os.path.join(args.shader_dir, file_name)
            if not os.path.exists(shader_file):
                logging.error(f"Shader file not found: {file_name}")
                continue
            tasks.append((shader_file, shader_type, entry_name, defines))

    if not tasks:
        logging.error("No valid shader compilation tasks found")
        return max_workers, target_jobs, jobs_reason, []

    os.makedirs(args.output_dir, exist_ok=True)
    return max_workers, target_jobs, jobs_reason, tasks


def manage_jobs(
    target_jobs: int,
    cpu_count: int,
    physical_cores: int | None,
    is_ci: bool,
    cpu_usages: deque,
    completed_tasks: int,
    last_check: float,
    check_interval: float,
    jobs_reason: str,
) -> tuple[int, str, float]:
    """Adjust the number of parallel jobs based on system resources.

    Args:
        target_jobs (int): Current number of jobs.
        cpu_count (int): Total CPU cores.
        physical_cores (int | None): Physical CPU cores.
        is_ci (bool): Whether running in a CI environment.
        cpu_usages (deque): Recent CPU usage measurements.
        completed_tasks (int): Number of completed tasks.
        last_check (float): Time of last job adjustment.
        check_interval (float): Interval between adjustments.
        jobs_reason (str): Reason for current job count.

    Returns:
        tuple[int, str, float]: Adjusted jobs, reason, and last check time.
    """
    current_time = time.time()
    if HAS_PSUTIL and jobs_reason != "user-specified" and current_time - last_check >= check_interval:
        new_jobs, reason = adjust_target_jobs(
            target_jobs,
            cpu_count,
            physical_cores,
            is_ci,
            cpu_usages,
            completed_tasks,
        )
        if new_jobs != target_jobs:
            logging.info(f"Adjusted jobs to {new_jobs} ({reason})")
            return new_jobs, reason, current_time
    return target_jobs, jobs_reason, last_check


def _compile_task_args(task: tuple, args: argparse.Namespace, shader_dir: str, output_dir: str) -> tuple:
    """Build compile_shader's positional arguments for one compile task."""
    extra_includes = [s for s in (args.extra_includes.split(",") if args.extra_includes else []) if s.strip()]
    return (
        args.fxc,
        task[0],
        task[1],
        task[2],
        task[3],
        output_dir,
        shader_dir,
        args.debug,
        args.strip_debug_defines,
        task_optimization_level(task, args),
        args.force_partial_precision,
        args.debug_defines_set,
        extra_includes,
    )


def submit_tasks(
    executor: concurrent.futures.ThreadPoolExecutor,
    task_iterator: object,  # Iterator cannot be typed precisely without collections.abc
    active_tasks: int,
    target_jobs: int,
    args: argparse.Namespace,
    futures: dict,
    shader_dir: str,
) -> tuple[int, object]:
    """Submit compilation tasks to the executor.

    Args:
        executor (concurrent.futures.ThreadPoolExecutor): Thread pool executor.
        task_iterator (any): Iterator over tasks.
        active_tasks (int): Number of active tasks.
        target_jobs (int): Target number of jobs.
        args (argparse.Namespace): Command-line arguments.
        futures (dict): Mapping of futures to tasks.
        shader_dir (str): Directory containing shader files.

    Returns:
        tuple[int, any]: Updated active tasks and task iterator.
    """
    while active_tasks < target_jobs and task_iterator:
        try:
            task = next(task_iterator)
            future = executor.submit(
                compile_shader, *_compile_task_args(task, args, shader_dir, os.path.abspath(args.output_dir))
            )
            futures[future] = task
            active_tasks += 1
            logging.debug(f"Submitted task: active_tasks={active_tasks}, futures={len(futures)}")
        except StopIteration:
            task_iterator = None
            break
    return active_tasks, task_iterator


def process_completed_futures(
    completed_futures: list,
    futures: dict,
    results: list[dict],
    completion_times: deque,
    pbar: tqdm,
    target_jobs: int,
    jobs_reason: str,
    window_seconds: float,
) -> tuple[int, int]:
    """Process completed compilation tasks.

    Args:
        completed_futures (list): List of completed futures.
        futures (dict): Mapping of futures to tasks.
        results (list[dict]): List of compilation results.
        completion_times (deque): Recent completion times.
        pbar (tqdm): Progress bar.
        target_jobs (int): Target number of jobs.
        jobs_reason (str): Reason for current job count.
        window_seconds (float): Time window for rate calculation.

    Returns:
        tuple[int, int]: Updated active tasks and completed tasks count.
    """
    active_tasks = 0
    completed_tasks = 0
    for future in completed_futures:
        task = futures.pop(future)
        active_tasks -= 1
        completed_tasks += 1
        try:
            result = future.result()
            if result:
                results.append(result)
        except Exception:
            logging.exception(f"Error compiling {task[0]}:{task[2]}")

        current_time = time.time()
        completion_times.append((current_time, 1))
        while completion_times and current_time - completion_times[0][0] > window_seconds:
            completion_times.popleft()

        total_in_window = sum(count for _, count in completion_times)
        if len(completion_times) > 1:
            window_duration = current_time - completion_times[0][0]
            rate = total_in_window / window_duration if window_duration > 0 else 0
            postfix = {"rate": f"{rate:.2f} shaders/s"}
            if jobs_reason != "user-specified":
                postfix["jobs"] = target_jobs
            pbar.set_postfix(postfix)

        pbar.update(1)
        logging.debug(
            f"Completed task: active_tasks={active_tasks}, futures={len(futures)}, fxc_processes={count_fxc_processes()}"
        )
    return active_tasks, completed_tasks


def _prepare_dedupe_groups(args: argparse.Namespace, tasks: list[tuple], max_workers: int) -> list[list[int]]:
    """Preprocess every task and group variants whose preprocessed text matches.

    Args:
        args: Command-line arguments carrying the compile settings.
        tasks: (file, type, entry, defines) tasks from initialize_compilation.
        max_workers: Worker-pool size to reuse for preprocessing.

    Returns:
        list[list[int]]: Task indices grouped by key; each group's first index
        is its representative and the only one compiled.
    """
    from hlslkit import dedupe

    extra_includes = [s for s in (args.extra_includes.split(",") if args.extra_includes else []) if s.strip()]

    def preprocess(task: tuple) -> str | None:
        return dedupe.preprocess_variant(
            args.fxc,
            task[0],
            task[2],
            task[3],
            args.shader_dir,
            strip_debug_defines=args.strip_debug_defines,
            debug_defines=args.debug_defines_set,
            extra_includes=extra_includes,
        )

    groups, failures = dedupe.group_variants(
        tasks,
        preprocess,
        optimization_level=lambda task: task_optimization_level(task, args),
        force_partial_precision=args.force_partial_precision,
        max_workers=max_workers,
    )
    logging.info(f"Dedupe: {len(tasks)} variants, {len(groups)} unique compiles, {failures} preprocessing failures")
    return groups


def run_compilation(args: argparse.Namespace, cpu_count: int, physical_cores: int | None, is_ci: bool) -> list[dict]:
    """Run parallel shader compilation.

    Args:
        args (argparse.Namespace): Command-line arguments.
        cpu_count (int): Total CPU cores.
        physical_cores (int | None): Physical CPU cores.
        is_ci (bool): Whether running in a CI environment.

    Returns:
        list[dict]: List of compilation results.
    """
    max_workers, target_jobs, jobs_reason, tasks = initialize_compilation(args, cpu_count, physical_cores, is_ci)
    if not tasks:
        return []

    dedupe_groups: list[list[int]] | None = None
    compile_tasks = tasks
    if getattr(args, "dedupe", False):
        dedupe_groups = _prepare_dedupe_groups(args, tasks, max_workers)
        compile_tasks = [tasks[group[0]] for group in dedupe_groups]

    logging.info(
        f"Starting compilation of {len(compile_tasks)} shader variants with {max_workers} max workers, {target_jobs} active jobs ({jobs_reason})"
    )

    results = []
    completion_times = deque()
    window_seconds = 10
    active_tasks = 0
    futures = {}
    task_iterator = iter(compile_tasks)
    last_check = time.time()
    check_interval = 10
    cpu_usages = deque(maxlen=10)
    completed_tasks = 0

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor,
        tqdm(total=len(compile_tasks), desc="Compiling shaders", unit="shader") as pbar,
    ):
        try:
            while futures or task_iterator:
                if stop_event.is_set():
                    break

                target_jobs, jobs_reason, last_check = manage_jobs(
                    target_jobs,
                    cpu_count,
                    physical_cores,
                    is_ci,
                    cpu_usages,
                    completed_tasks,
                    last_check,
                    check_interval,
                    jobs_reason,
                )

                active_tasks, task_iterator = submit_tasks(
                    executor, task_iterator, active_tasks, target_jobs, args, futures, args.shader_dir
                )

                completed_futures = [f for f in futures if f.done()]
                active_tasks, new_completed = process_completed_futures(
                    completed_futures,
                    futures,
                    results,
                    completion_times,
                    pbar,
                    target_jobs,
                    jobs_reason,
                    window_seconds,
                )
                completed_tasks += new_completed

                if futures and active_tasks >= target_jobs:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            # Preserve results already gathered from completed futures so
            # --timing-report and warning analysis still cover them.
            logging.warning("Keyboard interrupt received")
            handle_termination()

    if dedupe_groups is not None:
        from hlslkit import dedupe

        results = dedupe.expand_results(tasks, dedupe_groups, results, os.path.abspath(args.output_dir))
        mismatches = dedupe.verify_deduped_members(
            tasks, dedupe_groups, results, args, getattr(args, "dedupe_verify", 2.0)
        )
        for mismatch in mismatches:
            logging.error(mismatch)
        if mismatches:
            args.dedupe_verify_failed = True

    return results


def get_file_issue_summary(baseline_warnings: dict, new_warnings: list[dict]) -> dict:
    """Generate a summary of issue changes per file, only counting truly new issues. Handles both dict and list formats for 'instances'."""
    file_summary = {}

    # Build a set of (file_path, location, entry) for baseline
    baseline_set = set()
    for warning_data in baseline_warnings.values():
        instances = warning_data.get("instances", {})
        if isinstance(instances, dict):
            for _location, loc_data in instances.items():
                file_path = _location.split(":")[0]
                for _entry in loc_data.get("entries", []):
                    baseline_set.add((file_path, _location, _entry))
        elif isinstance(instances, list):
            for _location in instances:
                file_path = _location.split(":")[0]
                baseline_set.add((file_path, _location, None))

    # Build a set of (file_path, location, entry) for new_warnings
    new_set = set()
    for warning in new_warnings:
        instances = warning.get("instances", {})
        if isinstance(instances, dict):
            for _location, loc_data in instances.items():
                file_path = _location.split(":")[0]
                for _entry in loc_data.get("entries", []):
                    new_set.add((file_path, _location, _entry))
        elif isinstance(instances, list):
            for _location in instances:
                file_path = _location.split(":")[0]
                # Use entries from warning['entries'] if available, else None
                entries = warning.get("entries", [None])
                for _entry in entries:
                    new_set.add((file_path, _location, _entry))

    # Only count as new if not in baseline
    truly_new = new_set - baseline_set

    # Count baseline and new per file
    for file_path, _location, _entry in baseline_set:
        if file_path not in file_summary:
            file_summary[file_path] = {"baseline": 0, "new": 0, "total": 0}
        file_summary[file_path]["baseline"] += 1
        file_summary[file_path]["total"] += 1
    for file_path, _location, _entry in new_set:
        if file_path not in file_summary:
            file_summary[file_path] = {"baseline": 0, "new": 0, "total": 0}
        file_summary[file_path]["total"] += 1
    for file_path, _location, _entry in truly_new:
        if file_path not in file_summary:
            file_summary[file_path] = {"baseline": 0, "new": 0, "total": 0}
        file_summary[file_path]["new"] += 1

    # Only report files with truly new issues
    return {k: v for k, v in file_summary.items() if v["new"] > 0}


def analyze_and_report_results(
    results: list[dict],
    config_file: str,
    output_dir: str,
    suppress_warnings: list[str],
    max_warnings: int,
    unoptimized_suppress_warnings: list[str] | None = None,
) -> tuple[int, int, int]:
    """Analyze compilation results and report warnings and errors.

    Args:
        results (list[dict]): Compilation results.
        config_file (str): Path to the YAML configuration file.
        output_dir (str): Output directory for logs.
        suppress_warnings (list[str]): Warning codes to suppress.
        max_warnings (int): Maximum allowed new warnings.
        unoptimized_suppress_warnings (list[str] | None): Extra codes suppressed only in
            results compiled with ``/Od``.

    Returns:
        tuple[int, int, int]: Exit code, total new warnings, and error count.
    """
    baseline_warnings = load_baseline_warnings(config_file)
    defines_lookup = build_defines_lookup(config_file)
    new_warnings, _all_warnings, errors, suppressed_warnings_count = process_warnings_and_errors(
        results, baseline_warnings, suppress_warnings, defines_lookup, unoptimized_suppress_warnings
    )
    log_new_issues(new_warnings, errors, results, output_dir, defines_lookup)

    total_new_warnings = sum(get_instance_count(w) for w in new_warnings)
    logging.info(
        f"Compilation complete: {total_new_warnings} new warnings, {suppressed_warnings_count} suppressed warnings, {len(errors)} errors"
    )

    # Generate and log file-level summary
    file_summary = get_file_issue_summary(baseline_warnings, new_warnings)
    if file_summary:
        logging.warning("\n*** FILE-LEVEL ISSUE SUMMARY:")
        for file_path, stats in sorted(file_summary.items(), key=lambda x: x[1]["new"], reverse=True):
            logging.warning(
                f"  {file_path}: {stats['new']} new issues (baseline: {stats['baseline']}, total: {stats['total']})"
            )
        logging.warning("")

    if new_warnings:
        unique_warnings = sorted(new_warnings, key=lambda x: get_instance_count(x), reverse=True)
        max_to_show = min(10, len(unique_warnings))
        logging.warning(f"*** NEW WARNINGS DETECTED ({len(unique_warnings)} unique, {total_new_warnings} total):")
        for i, warning in enumerate(unique_warnings[:max_to_show], 1):
            count = get_instance_count(warning)
            affected_variants = len(warning["entries"])
            percentage = (count / total_new_warnings * 100) if total_new_warnings > 0 else 0

            logging.warning(f"\n{i}. {warning['code']}: {warning['message']}")
            logging.warning(
                f"   Impact: {count} occurrences across {affected_variants} shader variants ({percentage:.1f}%)"
            )
            locations_shown = 0
            max_locations = 3

            if isinstance(warning["instances"], dict):
                for location, location_data in warning["instances"].items():
                    if locations_shown >= max_locations:
                        remaining_locations = len(warning["instances"]) - locations_shown
                        logging.warning(
                            f"   Location: ...and {remaining_locations} more locations (see new_issues.log)"
                        )
                        break

                    file_part = location.split(":")[0] if ":" in location else location
                    line_part = ":".join(location.split(":")[1:]) if ":" in location else "unknown"

                    entries_list = list(location_data["entries"])[:2]
                    entries_str = ", ".join(entries_list)
                    if len(location_data["entries"]) > 2:
                        entries_str += f" (+{len(location_data['entries']) - 2} more)"

                    logging.warning(f"   Location: {file_part}:{line_part} (entries: {entries_str})")
                    locations_shown += 1
            else:
                for location in warning["instances"][:max_locations]:
                    file_part = location.split(":")[0] if ":" in location else location
                    line_part = ":".join(location.split(":")[1:]) if ":" in location else "unknown"
                    logging.warning(f"   Location: {file_part}:{line_part}")
                    locations_shown += 1

                if len(warning["instances"]) > max_locations:
                    remaining_locations = len(warning["instances"]) - max_locations
                    logging.warning(f"   Location: ...and {remaining_locations} more locations (see new_issues.log)")

        if len(unique_warnings) > max_to_show:
            remaining_count = sum(get_instance_count(w) for w in unique_warnings[max_to_show:])
            logging.warning(
                f"\n...and {len(unique_warnings) - max_to_show} more unique warnings ({remaining_count} occurrences)"
            )
            logging.warning("See 'new_issues.log' for complete details and compilation context")

    error_count = sum(len(e) for e in errors.values())
    if errors:
        logging.error(f"*** COMPILATION ERRORS DETECTED ({error_count} total errors):")

        for shader_key, error_data in errors.items():
            shader_file = normalize_path(shader_key.split(":")[0])
            entry_point = ":".join(shader_key.split(":")[1:]) if ":" in shader_key else "unknown"
            shader_type = error_data.get("type", "unknown")

            logging.error(f"\nFile: {shader_file} (entry: {entry_point}, type: {shader_type}):")
            for error_list in error_data["instances"].values():
                for error in error_list:
                    logging.error(f"   ERROR {error['code']}: {error['message']}")
                    if error.get("location"):
                        logging.error(f"      Location: {error['location']}")
                    if error.get("context"):
                        logging.error(
                            f"      Context: {error['context']['shader_type']} - {error['context']['entry_point']}"
                        )

        logging.error("\nACTION REQUIRED: Fix all compilation errors above before proceeding.")
        logging.error("Check the full compilation log for additional context and details.")
        return 1, total_new_warnings, error_count  # Enhanced warning threshold logic to support negative values
    if max_warnings < 0:
        # Negative max_warnings means user must eliminate existing warnings
        baseline_warning_count = sum(len(warning_data["instances"]) for warning_data in baseline_warnings.values())
        current_total_warnings = baseline_warning_count + total_new_warnings
        required_reduction = abs(max_warnings)
        # If required reduction exceeds baseline, target is 0 warnings (eliminate all)
        target_warning_count = max(0, baseline_warning_count - required_reduction)

        if current_total_warnings > target_warning_count:
            eliminated_warnings = baseline_warning_count - (current_total_warnings - total_new_warnings)
            if target_warning_count == 0:
                logging.error(
                    f"*** MUST ELIMINATE ALL WARNINGS: Required reduction {required_reduction} exceeds "
                    f"baseline count {baseline_warning_count}. Current total: {current_total_warnings}, "
                    f"target: {target_warning_count} warnings."
                )
                logging.error("ACTION REQUIRED: Eliminate ALL remaining warnings to pass this check.")
            else:
                needed_elimination = required_reduction - eliminated_warnings
                logging.error(
                    f"*** INSUFFICIENT WARNING REDUCTION: Need to eliminate {required_reduction} warnings, "
                    f"but only eliminated {eliminated_warnings}. Need {needed_elimination} more eliminations."
                )
                logging.error(f"ACTION REQUIRED: Eliminate {needed_elimination} more warnings to pass this check.")

            # Provide actionable guidance
            if new_warnings:
                logging.error(
                    f"TIP: Focus on eliminating existing warnings rather than adding {total_new_warnings} new ones."
                )
                logging.error("Check 'new_issues.log' for detailed locations and suggested fixes.")
            else:
                logging.error("TIP: Eliminate more existing baseline warnings to meet the reduction requirement.")

            logging.info(
                f"SUMMARY: Baseline: {baseline_warning_count} | New: {total_new_warnings} | "
                f"Target: ≤{target_warning_count} | Current: {current_total_warnings}"
            )
            # Show top existing warnings to help user prioritize elimination efforts
            if baseline_warnings:
                logging.error("\n*** TOP EXISTING WARNINGS TO ELIMINATE (by impact):")

                # Calculate entry counts for baseline warnings and sort by impact
                baseline_with_counts = []
                for _warning_key, warning_data in baseline_warnings.items():
                    total_entries = sum(
                        len(location_data.get("entries", [])) for location_data in warning_data["instances"].values()
                    )
                    baseline_with_counts.append({
                        "code": warning_data.get("code", "Unknown"),
                        "message": warning_data.get("message", "Unknown message"),
                        "total_entries": total_entries,
                        "instance_count": len(warning_data["instances"]),
                        "locations": list(warning_data["instances"].keys())[:3],  # Show first 3 locations
                    })

                # Sort by total entries (impact) descending
                top_existing = sorted(baseline_with_counts, key=lambda x: x["total_entries"], reverse=True)[:5]

                # Calculate total entries across all baseline warnings for percentage calculation
                total_baseline_entries = sum(w["total_entries"] for w in baseline_with_counts)

                for i, warning in enumerate(top_existing, 1):
                    impact_percentage = (
                        (warning["total_entries"] / total_baseline_entries * 100) if total_baseline_entries > 0 else 0
                    )
                    logging.error(f"\n{i}. {warning['code']}: {warning['message']}")
                    logging.error(
                        f"   Impact: {warning['total_entries']} shader combinations across {warning['instance_count']} locations ({impact_percentage:.1f}% of baseline)"
                    )
                    logging.error(f"   Sample locations: {', '.join(warning['locations'])}")

                logging.error(
                    f"\nEliminating these top {len(top_existing)} warning types would reduce {sum(w['total_entries'] for w in top_existing)} shader combinations."
                )
                logging.error("Focus on the highest impact warnings first for maximum progress toward the target.")

            return 1, total_new_warnings, error_count

        else:
            eliminated_warnings = baseline_warning_count - (current_total_warnings - total_new_warnings)
            if target_warning_count == 0:
                logging.info(
                    f"All warnings eliminated: required reduction {required_reduction} exceeded "
                    f"baseline count {baseline_warning_count}. Achieved zero warnings goal."
                )

            else:
                logging.info(
                    f"Warning reduction goal met: eliminated {eliminated_warnings} warnings "
                    f"(required: {required_reduction}), {total_new_warnings} new warnings"
                )
    elif total_new_warnings > max_warnings:
        # Positive max_warnings means limit on new warnings (original behavior)
        excess_warnings = total_new_warnings - max_warnings
        logging.error(f"*** TOO MANY NEW WARNINGS: {total_new_warnings} new warnings exceed limit of {max_warnings}")
        logging.error(f"ACTION REQUIRED: Eliminate {excess_warnings} new warnings to pass this check.")

        if new_warnings:
            logging.error("Check 'new_issues.log' for detailed locations and suggested fixes.")
            # Show the most common warnings first for prioritization
            unique_warnings = sorted(new_warnings, key=lambda x: len(x["instances"]), reverse=True)
            logging.error(f"TIP: Focus on the top {min(3, len(unique_warnings))} most frequent warning types:")
            for i, warning in enumerate(unique_warnings[:3], 1):
                count = len(warning["instances"])
                logging.error(f"   {i}. {warning['code']}: {warning['message']} ({count} occurrences)")

        return 1, total_new_warnings, error_count

    return 0, total_new_warnings, error_count


def get_instance_count(warning: dict) -> int:
    """Get the count of instances, handling both list and dict formats."""
    instances = warning.get("instances", [])
    if isinstance(instances, dict):
        return len(instances)
    else:
        return len(instances)


def _maybe_write_cache_manifest(args: argparse.Namespace) -> None:
    """Write the content-digest manifest for this run's --output-dir, if
    --emit-cache-manifest was passed. Never raises: a manifest failure
    should not fail an otherwise-successful compile, just skip the manifest
    (the runtime falls back to its mtime check for every blob, same as
    before this capability existed)."""
    if not args.emit_cache_manifest:
        return
    from hlslkit.shader_digest import write_manifest

    shader_root = Path(args.shader_dir)
    if shader_root.is_file():
        shader_root = shader_root.parent
    try:
        count = write_manifest(
            Path(args.output_dir), shader_root, args.manifest_global_defines, Path(args.emit_cache_manifest)
        )
        logging.info(f"Wrote {count} entries to cache manifest {args.emit_cache_manifest}")
    except Exception:
        logging.exception("Failed to write cache manifest")


def _maybe_write_timing_report(results: list[dict], timing_report_path: str) -> None:
    """Write a per-shader compile-time report to ``timing_report_path``, if set.

    One entry per file+entry variant (the entry name already encodes the
    permutation/defines id, see ``parse_shader_configs``), sorted by
    ``duration_seconds`` descending so the slowest compiles sort first.
    Never raises: a report failure should not fail an otherwise-successful
    compile, just skip the report.
    """
    if not timing_report_path:
        return
    try:
        report = sorted(
            (
                {
                    "file": os.path.basename(normalize_path(result["file"])),
                    "entry": result["entry"],
                    "type": result["type"],
                    "duration_seconds": result.get("duration_seconds", 0.0),
                }
                for result in results
            ),
            key=lambda entry: entry["duration_seconds"],
            reverse=True,
        )
        with open(timing_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logging.info(f"Wrote {len(report)} entries to timing report {timing_report_path}")
    except Exception:
        logging.exception("Failed to write timing report")


def _report(args: argparse.Namespace, results: list[dict]) -> tuple[int, int, int]:
    """Run analyze_and_report_results with the command line's warning settings."""

    def codes(value: str) -> list[str]:
        return [code.strip() for code in value.split(",") if code.strip()]

    return analyze_and_report_results(
        results,
        args.config,
        args.output_dir,
        codes(args.suppress_warnings),
        args.max_warnings,
        codes(getattr(args, "skip_optimization_suppress_warnings", "")),
    )


def main() -> int:
    """Main entry point for the shader compilation script.

    Returns:
        int: Exit code (0 for success, 1 for errors or excessive warnings).
    """
    default_jobs = 4
    args = parse_arguments(default_jobs)
    cpu_count, physical_cores, is_ci = setup_environment(args)
    results = run_compilation(args, cpu_count, physical_cores, is_ci)

    if stop_event.is_set() and results:
        exit_code, _total_new_warnings, _error_count = _report(args, results)
        _maybe_write_timing_report(results, args.timing_report)
        logging.warning("Compilation was interrupted")
        if getattr(args, "dedupe_verify_failed", False):
            exit_code = 1
        return exit_code

    exit_code, _total_new_warnings, _error_count = _report(args, results)
    _maybe_write_cache_manifest(args)
    _maybe_write_timing_report(results, args.timing_report)
    if getattr(args, "dedupe_verify_failed", False):
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    if HAS_GOOEY and ("--gui" in sys.argv or "-g" in sys.argv):

        @Gooey(
            progress_regex=r"(\d+)/(\d+)",
            progress_expr="x[0] / x[1] * 100",
            program_name="Shader Compiler",
            default_size=(800, 600),
        )
        def gooey_main():
            return main()

        sys.exit(gooey_main())
    else:
        sys.exit(main())
