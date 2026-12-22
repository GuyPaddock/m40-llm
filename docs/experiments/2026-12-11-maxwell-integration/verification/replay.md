# Verification evidence replay

The original workspace retains the per-run manifests, exact commands,
source patches and raw timing records under `integration-1211/f`.
Review the source deposit against the committed experiment before
repeating a run. Use the benchmark lock shared with the other studies
and retain a separate Cargo target for each cuBLAS configuration.

| Evidence directory | Contents |
|---|---|
| `serial-01`, `rollback-01` | Serial controls and transactional edge cases in both CUDA builds |
| `gate-up-four-02`, `down-four-01` | Exact guarded operator checks and Maxwell cubin resources |
| `direct-01`, `direct-02` | Failed device admission and successful Qwen rollback and correction checks |
| `target-parity-01` | Three target schedules and ordinary reference in each cuBLAS mode |
| `operator-02` | Five rounds of 1, 2, 3, 4, 8 and 16 rows from layers 0, 17 and 35 |
| `target-screen-01` | Timed whole-target comparison and separate rejection observations |

Use the replay scripts from this directory, passing the workspace
evidence path explicitly.

```sh
python3 replay-parity.py "$RAW/f/target-parity-01"
python3 replay-operator.py "$RAW/f/operator-02/1.jsonl"
python3 replay-operator.py "$RAW/f/operator-02/0.jsonl"
python3 replay-target.py screen "$RAW/f/target-screen-01/1.jsonl"
```

The parity replay checks each saved Qwen output ID, logit row digest and
live dense length across the ordinary reference and all three schedules.
It checks the Phase E whole-logit and FP16 KV hashes and compares all
logit row digests across cuBLAS builds. The original test additionally
checks dispatch counts and bounded allocation before timing.

The operator replay checks all requested layer, row and control cells.
It keeps the native and SGEMM arithmetic under separate diagnostics.
The timed target replay requires every paired observation and all 60
rejection and correction cases. Its wall-time gate uses paired
bootstrap resampling of request-level mean transaction latencies.

For a machine rerun, build with `M40LLM_ENABLE_NVCC=1`,
`RUSTFLAGS=-Dwarnings` and `--locked --release --features
cuda,server,verification`. Use the `verification_qualification` test
binary at `f86221ce807e01719c194597ada78e29345a44d2` for parity and
whole-target timing. The saved timing executable matches the cuBLAS-on
parity binary byte for byte. The operator matrix uses the library test
binary at `6e24a09ae0b57030bee75f3baa9b0fa649f48841`. Run the named
ignored tests explicitly and retain the independent owner scan.

For the twelve real tasks, replay the two cuBLAS runs and check
which cases reached a direct transaction.

```sh
python3 replay-tasks.py "$RAW/f/task-01"
```

The evidence archive copies the raw records and their build and
device manifests without copying model weights or executables.
After verifying `evidence.sha256`, extract the archive into a fresh
directory and pass its cohort directories to the same replay tools.
