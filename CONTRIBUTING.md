# Contributing to OpenISAC

## Install the development tools

From the checkout root, with Git, GNU Make, Python 3.10+ (with venv and pip), Node.js and npm available:

```sh
make format-install
make format-check
```

Pull requests run the full format check in the Source style workflow.
The install target creates a project-local Python environment from
`requirements-dev.txt` and installs the locked Node tools under `tools/format`.
Runtime and Docker deployments use their existing dependencies. Set
`FORMAT_ENV=/path/to/venv` on each make invocation to use another environment.

Use `make format` to apply the style and `make format-check` to check it.
Use `make format-check BASE=HEAD` for staged and unstaged edits, or choose
the merge base of your branch to include committed changes. Stage new paths
before checking them. Both commands inspect Git-tracked working-tree content.
The full check covers C/C++, Python, MATLAB, CMake,
shell, web source and YAML. YAML is linted in place to preserve configuration
comments and scalar values. Edit reported YAML issues manually. Historical
measurements, generated documentation, dependency locks and the upstream
W1700K ABI header retain their source formatting. Review Dockerfile, Makefile
and systemd syntax with their respective build or deployment tools.

## Code and review

- C++ uses PascalCase types, snake_case functions, and _snake_case private
  members. Use kCamelCase or UPPER_CASE for constants. Python uses PascalCase
  types, snake_case functions and UPPER_CASE constants. Follow framework
  callback signatures and existing external names. Document public C++ APIs
  with Doxygen. Check new Python and host C++ identifiers with
  `make naming-check BASE=HEAD BUILD_DIR=build`. Configure CMake with
  `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` for the C++ check. Supply the merge
  base to check committed changes.
- Submit mechanical formatting, deletions, renames and structural refactors as
  separate changes. Record repository-wide formatting commits in
  `.git-blame-ignore-revs`. Configure Git with
  `git config blame.ignoreRevsFile .git-blame-ignore-revs`.
- Confirm unused code against optional targets, command-line scripts, YAML
  keys, dynamic registrations, imports and Docker entry points. For clone
  review, use `tools/format/node_modules/.bin/jscpd src include scripts tools --ignore '**/node_modules/**' --min-lines 35 --max-lines 15000 --max-size 1mb`.
  Check ownership, outputs, error behavior and backend requirements before
  extracting common logic.
- Keep DSP operations independent of radio I/O and thread orchestration.
  Preserve buffer ownership, alignment, allocation frequency and blocking
  behavior on real-time paths.

## Validate the affected paths

Configure a build with the project's runtime dependencies, then run:

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s scripts
PYTHONPATH=scripts python3 -m unittest discover -s scripts/sensing_viewer/tests
python3 -m unittest discover -s tests/docker
```

Run standalone smoke tests in `scripts/test_*.py` for the subsystem you
changed. For viewer or configuration changes exercise the affected entry
points. For website changes run `npm ci` and `npm run build` under `site/`.
For real-time changes compare representative inputs, latency, throughput and
dropped frames under matched conditions. Report software tests and USRP measurements separately in the change description.
