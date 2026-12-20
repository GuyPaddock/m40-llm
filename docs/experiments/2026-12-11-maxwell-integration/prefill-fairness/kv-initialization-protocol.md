# KV storage readiness before the first decode

The final integration matrix stopped at
`4958e8ca1f766ce87084a87bb85198702c287182`. The completed scheduler
request had the expected first-row K and V values. The independent
sequential reference contained all zeros at position zero and matched
all other positions. The same executable passed a fresh-process
isolated check ten times with each setting of the batch flags.

Test whether default-stream fills can erase the first append after an
unfixed cache constructor returns. Use the same immediate first
append and attention fixture in a detached checkout of pinned `main`
`fc67a2f705208a8e0515852b39ab11763c081657` and the cumulative branch.
Allocate and verify the inputs first. Avoid allocations, resets and
readbacks between cache creation and the first decode submission.
Measure the first attention result and valid K/V and sequence state.
Run the agreed dense width-64/128 and supported compressed layouts.

Port the KV initialization portion of
`cca45db1aeed6abc9a2c6e67084d16162fd0670e` if the missing ordering
dependency is confirmed. Retain the existing fill bytes, optional
backings and representative sentinels. Check the first-append fixture
and scheduler parity in both cuBLAS modes. Treat failures as
correctness results and retain the initial interrupted matrix.
Re-run the cumulative matrix with the repaired source before serving
performance qualification. Measure startup in that existing harness.
