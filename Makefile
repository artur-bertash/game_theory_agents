.PHONY: setup fortran test test-all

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
