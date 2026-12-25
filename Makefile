# make build: the release binary, at target/release/argo (nothing is installed).
# make fmt: format the code with rustfmt; run it before every commit.
# make docs: the manual, docs/index.md, from the program itself; run it after changes of the input or output.
#   mkdocs.yml shows it with `mkdocs serve`.
# make test: check the formatting, then the fast tests (correctness; seconds): run it all the time.
# make test-full: every test, the slow ones included, on the release build (about 35 minutes).
# make test-perf: is this code slower than before? Times it against the release build of another commit,
#   run by run in turn on this machine (tests/perf.rs), and fails if a run got slower.
#   BASE=<commit>          the other commit (default: HEAD with uncommitted changes, else HEAD~1)
#   TOPIC, ACCURACY, CORES, ONLY, MEMORY as below (default: a selection of cases, chemical, cores 1,8)
# make test-geoopt: Hartree-Fock geometry optimizations of whole sets of molecules (tests/geoopt.rs; hours).
#   Run it after changes of the geometry optimizer, the SCF restarts or the gradients. Goes on where it stopped.
#   SET=small,baker,birkholz   ONLY=text   CORES=8   MEMORY=32GB   narrow the run
# make perf: the performance cases of tests/perf/ (tests/perf.rs): every case at every accuracy level
#   on 1, 8 and 64 cores, timed, checked, and written to each case's timings.jsonl; then the report.
#   TOPIC=acenes,peptides  ACCURACY=chemical  CORES=1,8  ONLY=text   narrow the run (comma lists)
#   MEMORY=32GB            memory cap (4 GB per core up to this)
#   MAX_MIN=15             skip runs argo estimates to take longer (minutes)
# make perf-report: the report from the timings.jsonl files, without running anything (same filters).

.PHONY: build fmt docs test test-full test-perf test-geoopt perf perf-report

build:
	cargo build --release

fmt:
	cargo fmt

docs:
	cargo run --quiet --profile quick --bin argo -- docs > docs/index.md.new
	mv docs/index.md.new docs/index.md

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

test-geoopt:
	ARGO_GEOOPT_SET="$(SET)" ARGO_GEOOPT_ONLY="$(ONLY)" ARGO_GEOOPT_CORES="$(CORES)" ARGO_GEOOPT_MEMORY="$(MEMORY)" \
		cargo test --release --test geoopt -- --ignored --exact sets_stay_within_their_limits --nocapture

perf:
	$(PERF_ENV) cargo test --release --test perf

perf-report:
	$(PERF_ENV) ARGO_PERF_REPORT=1 cargo test --release --test perf
