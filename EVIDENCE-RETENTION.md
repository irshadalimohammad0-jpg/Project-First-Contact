# Evidence retention policy

GitHub Actions artifacts request 90-day retention (public-repository maximum; effective duration is subject to repository policy). Existing artifacts are unchanged. No change to acquisition cadence or scientific algorithms.

All eight report-producing workflows call a reusable preservation job on the default branch, even when their source job fails. A missing report or backup failure makes preservation fail visibly in Actions. The backup job validates and archives only allowlisted, size-bounded JSON report files and SHA-256 checksums on the separate `evidence-archive` branch. Model binaries and raw telescope recordings remain outside this Git archive. Report provenance includes source commit, run and attempt, source result and original run URL. Archived report flags distinguish diagnostics, synthetic experiments, historical observations and live reception. A successful backup is not a scientific pass.

The archive branch contains no workflow definitions. The backup job uses the run's limited GitHub token, non-force pushes and retry/rebase, with `[skip ci]` to avoid recursive push CI. Pull-request/untrusted branches cannot invoke a write-enabled backup job. The repository is public: do not put secrets or private data in scientific report files. The credential pattern check is a secondary guard, not a complete secret scanner.

Historical reports were recovered from printed job JSON, not from the original ZIP. See `evidence-archive/historical-recovery-index.json`.

Verify a record by entering its folder and running `sha256sum -c SHA256SUMS`. Do not delete the evidence branch. Replicate critical scientific evidence outside GitHub separately.

First scheduled execution must verify: backup job success, actual artifact expiry, exact archived JSON checksums, and source-health status independent of backup status.
