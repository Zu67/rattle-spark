# Phase 3 VM measurements (this cloud VM, no Rattle)

**Not a `rattle verdict`.** `--skip-rattle-on-vm` / LLVM proxy + C file I/O only.
Reproduced 2026-12-21. See `docs/phase3_bottleneck_analysis.md`.

Phase 3 verified-executable breakdown
Times are never lumped. Verified claims require a live rattle verdict.

query                          rows  C fileio ms   proxy E ms   PIE worker  PIE oneshot   verify s
------------------------------------------------------------------------------------------------
int32_ansi_add              100,000        1.868        2.244      pending      pending    pending
int32_ansi_mul_add          100,000        1.942        2.779      pending      pending    pending
g1_case_gt100               100,000        1.713        2.347      pending      pending    pending
g1_five_col_compound        100,000        2.437        3.296      pending      pending    pending

proxy E = rustc -O3 of generated Variant E (NOT a verdict). PIE columns are empty/pending unless rattle verdict ran on this machine.
