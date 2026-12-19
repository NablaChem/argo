# make build: the release binary, at target/release/argo (nothing is installed).
# make test: the test suite (correctness).
# make speed: the speed suite (tests/speed.rs), comparing the working tree with BASE.
#   BASE                  git revision of the baseline (default HEAD), e.g. BASE=origin/main
#   ARGO_SPEED_TOLERANCE  allowed slow-down as a fraction (default 0.05)
# Baseline binaries are built once per commit and kept in target/speed/.

BASE ?= HEAD
SPEED := $(CURDIR)/target/speed

.PHONY: build test speed

build:
	cargo build --release

test:
	cargo test --release

speed:
	@set -e; \
	sha=$$(git rev-parse --verify "$(BASE)^{commit}"); \
	bin="$(SPEED)/argo-$$sha"; \
	if [ ! -x "$$bin" ]; then \
		echo "building baseline $(BASE) ($$sha)"; \
		src="$(SPEED)/src-$$sha"; rm -rf "$$src"; mkdir -p "$$src"; \
		git archive "$$sha" | tar -x -C "$$src"; \
		(cd "$$src" && cargo build --release --target-dir "$(SPEED)/build"); \
		cp "$(SPEED)/build/release/argo" "$$bin"; rm -rf "$$src"; \
	fi; \
	ARGO_SPEED_BASELINE="$$bin" cargo test --release --test speed -- --test-threads=1 --nocapture
