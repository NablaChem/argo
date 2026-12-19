# make build: the release binary, at target/release/argo (nothing is installed).
# make test: the test suite (correctness).
# make speed: the speed suite (tests/speed.rs), comparing the working tree with BASE.
#   BASE                  git revision of the baseline (default HEAD), e.g. BASE=origin/main
#   ARGO_SPEED_TOLERANCE  allowed slow-down as a fraction (default 0.05)
# make scf: the SCF convergence sets (tests/convergence.rs), only if the SCF changed since BASE.
#   FORCE=1               run them whatever changed
#   ARGO_SCF_ONLY=text    only cases with that text in their name;  ARGO_SCF_JOBS=n  cases at a time
# Baseline binaries are built once per commit and kept in target/speed/.

BASE ?= HEAD
SPEED := $(CURDIR)/target/speed

# What "the SCF changed" means: the SCF loop, its guesses, DIIS, the stability and second-order steps,
# the basis sets, and the convergence sets and their runner.
SCF_FILES := src/hf/mod.rs src/hf/diis.rs src/hf/second_order.rs src/hf/open_shell.rs \
	src/hf/guess_core.rs src/hf/guess_sad.rs src/hf/orthogonalize.rs src/hf/scf_df_refined.rs \
	src/hf/linalg.rs data/basis tests/convergence tests/convergence.rs

.PHONY: build test speed scf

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

scf:
	@set -e; \
	changed=$$( (git diff --name-only "$(BASE)" -- $(SCF_FILES); git ls-files --others --exclude-standard -- $(SCF_FILES)) | sort -u ); \
	if [ -z "$$changed" ] && [ -z "$(FORCE)" ]; then \
		echo "scf: nothing of the SCF changed since $(BASE); skipped (FORCE=1 runs it anyway)"; exit 0; \
	fi; \
	echo "scf: changed since $(BASE):"; echo "$$changed" | sed 's/^/  /' | head -10; \
	cargo test --release --test convergence -- --test-threads=1 --nocapture
