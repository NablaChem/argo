# make build: the release binary, at target/release/argo (nothing is installed).
# make fmt: format the code with rustfmt; run it before every commit.
# make test: check the formatting, then the test suite (correctness).
# make perf: the performance cases of tests/perf/ (tests/perf.rs): every case at every accuracy level
#   on 1, 8 and 64 cores, timed, checked, and written to each case's timings.jsonl; then the report.
#   TOPIC=acenes,peptides  ACCURACY=chemical  CORES=1,8  ONLY=text   narrow the run (comma lists)
#   MEMORY=32GB            memory cap (4 GB per core up to this)
#   MAX_MIN=15             skip runs argo estimates to take longer (minutes)
# make perf-report: the report from the timings.jsonl files, without running anything (same filters).

.PHONY: build fmt test perf perf-report

build:
	cargo build --release

fmt:
	cargo fmt

test:
	cargo fmt --check
	cargo test --release

PERF_ENV = ARGO_PERF_TOPIC="$(TOPIC)" ARGO_PERF_ACCURACY="$(ACCURACY)" ARGO_PERF_CORES="$(CORES)" \
	ARGO_PERF_ONLY="$(ONLY)" ARGO_PERF_MEMORY="$(or $(MEMORY),32GB)" \
	ARGO_PERF_MAX_S="$(shell echo $$(( $(or $(MAX_MIN),15) * 60 )))"

perf:
	$(PERF_ENV) cargo test --release --test perf

perf-report:
	$(PERF_ENV) ARGO_PERF_REPORT=1 cargo test --release --test perf
