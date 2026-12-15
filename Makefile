.PHONY: setup fortran test test-all upload
# S3 file the server downloads
KEY ?= code.tgz
SHELL := bash
.SHELLFLAGS := -o pipefail -c # a failing step in a pipe fails the target

setup: ## first-time setup (needs uv and gfortran; macOS: brew install gcc)
	git submodule update --init
	$(MAKE) fortran
	uv sync

fortran: ## compile Axelrod's original strategies
	$(MAKE) -C third_party/TourExec

test: ## fast tests, no AWS calls
	SKIP_BEDROCK=1 uv run pytest -q -m "not slow"

test-all: ## adds one live Bedrock call and a full tournament
	uv run pytest -q

upload: ## send the code (incl. uncommitted changes and the Fortran source) to S3; GPU server: make upload KEY=code-gpu.tgz
	{ git ls-files -co --exclude-standard | grep -vx third_party/TourExec; \
	  git -C third_party/TourExec ls-files | sed 's|^|third_party/TourExec/|'; } \
	| COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf - --no-recursion -T - \
	| aws s3 cp - s3://game-theory-agents-$$(aws sts get-caller-identity --query Account --output text)/$(KEY)
