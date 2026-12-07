# Remove machine-specific paths

[中文文档](path_portability_zh.md)

Use command-line options, relative paths or environment variables in public code
and example configurations. Avoid references to a developer's desktop, downloads
folder or neighboring repositories.

Calling `Path.resolve()` at runtime is useful for logging, cache identity and
provenance checks. The problem is a private path embedded in source code or a
public configuration, rather than an absolute path computed at runtime.

## 1. Find candidate paths

Run these commands from the repository root. By default, `rg` respects Git ignore
rules, so ignored models, data and runtime files are excluded:

```powershell
# Windows drive paths, such as C:\example or D:/example.
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' --glob '*.md' '(?i)\b[A-Z]:[\\/]'

# Windows user directories, Linux /home and macOS /Users.
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' --glob '*.md' '(?i)(?:[A-Z]:[\\/]Users[\\/][^\\/\s"<>]+|/(?:home|Users)/[^/\s"<>]+)'

# Review dependencies on neighboring repositories and the working directory.
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' 'Desktop|Downloads|\.\./|Path\.cwd\(|os\.getcwd\('
```

These searches identify candidates, not automatic replacements. Test fixtures,
documentation examples and paths computed at runtime may be valid.

Do not replace paths throughout the codebase with a single regular expression.
Some paths identify camera calibrations, cache fingerprints or source records;
changing them incorrectly can make the pipeline read a different dataset.
Review each use, replace its configuration source and run the relevant checks.

## 2. Accept paths with argparse and pathlib

The following is a complete, standalone example. In this example, relative
command-line paths are resolved against the **working directory at startup**;
relative paths in JSON are resolved against the **configuration file's parent
directory**. Command-line options take precedence over JSON values.

```python
import argparse
import json
from pathlib import Path


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", dest="input_path")
    parser.add_argument("--output", dest="output_path")
    args = parser.parse_args()

    launch_dir = Path.cwd()
    config = {}
    config_dir = launch_dir
    if args.config is not None:
        config_path = resolve_path(str(args.config), launch_dir)
        if not config_path.is_file():
            parser.error(f"Configuration file not found: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            parser.error("Configuration must be a JSON object")
        config_dir = config_path.parent

    input_value = args.input_path or config.get("input")
    output_value = args.output_path or config.get("output", "outputs")
    if not isinstance(input_value, str) or not input_value.strip():
        parser.error("Specify an input with --input or the JSON input field")
    if not isinstance(output_value, str) or not output_value.strip():
        parser.error("Output must be a non-empty path string")

    input_base = launch_dir if args.input_path is not None else config_dir
    output_base = launch_dir if args.output_path is not None else config_dir
    input_path = resolve_path(input_value, input_base)
    output_path = resolve_path(output_value, output_base)
    if not input_path.exists():
        parser.error(f"Input not found: {input_path}")
    if output_path == input_path:
        parser.error("Output directory must differ from the input path")
    output_path.mkdir(parents=True, exist_ok=True)
    # Pass these paths to the processor instead of defining machine-specific paths there.


if __name__ == "__main__":
    main()
```

Follow the actual path conventions documented by the project you are modifying;
do not silently change an existing base directory during a refactor. In this
project, ordinary command-line and run-configuration paths are based on the
repository root. In the explicit-parameter calibration workflow, relative MANO
paths are based on the guide's parent directory; the optional photo adapter
currently resolves asset paths from the working directory. See the
[calibration guide](calibration.md). Update documentation and checks together
if you change these conventions.

## 3. Check ignored and tracked files

`.gitignore` prevents untracked files from being added automatically. It does
not remove files that are already staged or committed. After changing ignore
rules, inspect the Git index as well as the working directory:

```bash
git ls-files
git check-ignore -v --no-index data/example.mp4
git diff --cached --stat
```

To stop tracking a reviewed data file while keeping the local copy:

```bash
git rm --cached -- path/to/private-video.mp4
git status --short
```

Replace the example with a specific file you have checked. Avoid removing the
entire repository from the index. `git rm --cached` does not erase previous
commits; private data or secrets in history require separate history and
credential handling.

Selected documentation media can be kept with explicit ignore exceptions.
Original recordings should remain excluded.
