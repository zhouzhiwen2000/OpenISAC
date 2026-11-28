FORMAT_ENV ?= .venv-format
FORMAT_RUN = PATH="$(abspath $(FORMAT_ENV))/bin:$$PATH" python3 tools/format/source.py
.PHONY: format-install format format-check

format-install:
	python3 -m venv "$(FORMAT_ENV)"
	"$(FORMAT_ENV)/bin/python" -m pip install -r requirements-dev.txt
	npm ci --prefix tools/format --no-audit --no-fund

format:
	$(FORMAT_RUN) write $(if $(BASE),--base "$(BASE)")

format-check:
	$(FORMAT_RUN) check $(if $(BASE),--base "$(BASE)")

BUILD_DIR ?= build
.PHONY: naming-check
naming-check:
	PATH="$(abspath $(FORMAT_ENV))/bin:$$PATH" python3 tools/format/naming.py --base "$(or $(BASE),HEAD)" --build-dir "$(BUILD_DIR)"
