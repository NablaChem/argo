# make build: the release binary, at target/release/argo (nothing is installed).
# make fmt: format the code with rustfmt; run it before every commit.
# make test: check the formatting, then the fast tests (correctness; seconds): run it all the time.
# make test-full: every test, the slow ones included, on the release build (about 26 minutes).
# make test-perf: is this code slower than before? Times it against the release build of another commit,
#   run by run in turn on this machine (tests/perf.rs), and fails if a run got slower.
#   BASE=<commit>          the other commit (default: HEAD with uncommitted changes, else HEAD~1)
#   TOPIC, ACCURACY, CORES, ONLY, MEMORY as below (default: a selection of cases, chemical, cores 1,8)
# make perf: the performance cases of tests/perf/ (tests/perf.rs): every case at every accuracy level
#   on 1, 8 and 64 cores, timed, checked, and written to each case's timings.jsonl; then the report.
#   TOPIC=acenes,peptides  ACCURACY=chemical  CORES=1,8  ONLY=text   narrow the run (comma lists)
#   MEMORY=32GB            memory cap (4 GB per core up to this)
#   MAX_MIN=15             skip runs argo estimates to take longer (minutes)
# make perf-report: the report from the timings.jsonl files, without running anything (same filters).

.PHONY: build fmt test test-full test-perf perf perf-report

build:
	cargo build --release

fmt:
	cargo fmt

test:
	cargo fmt --check
	cargo test --profile quick

test-full:
	cargo fmt --check
	cargo test --release --features slow-tests

PERF_ENV = ARGO_PERF_TOPIC="$(TOPIC)" ARGO_PERF_ACCURACY="$(ACCURACY)" ARGO_PERF_CORES="$(CORES)" \
	ARGO_PERF_ONLY="$(ONLY)" ARGO_PERF_MEMORY="$(or $(MEMORY),32GB)" \
	ARGO_PERF_MAX_S="$(shell echo $$(( $(or $(MAX_MIN),15) * 60 )))"

test-perf:
	$(PERF_ENV) ARGO_PERF_BASE="$(or $(BASE),auto)" cargo test --release --test perf

perf:
	$(PERF_ENV) cargo test --release --test perf

perf-report:
	$(PERF_ENV) ARGO_PERF_REPORT=1 cargo test --release --test perf
