# Project First Contact evidence archive

This branch is intentionally separate from the engineering branch. It contains small JSON reports and provenance/checksums, not raw radio data or model binaries. Git commits are not subject to Actions artifact retention; keep the branch and external backups safe.

Historical recovery: 36 complete printed JSON reports recovered from GitHub Actions job logs. The original ZIP files were not recovered. Timestamp prefixes were stripped and SHA-256 hashes refer to the recovered report text, not the expired ZIP.

For each run: `reports/<workflow>/<run-id>-<attempt>/`. Verify with `sha256sum -c SHA256SUMS` within that folder. Future workflows preserve exact report bytes. Check the original mode, observation count, and identity flags; archive access is not live reception, synthetic tests are not astronomical observations, and Voyager is human-made.

The repository is public. Do not commit secrets or private observations. No raw telescope recordings, models, or arbitrary job logs belong here.
