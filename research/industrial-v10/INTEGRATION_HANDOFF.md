# Industrial V10 integration handoff

This branch is the isolated integration target for the user-supplied `autogen-industrial-v10.zip`.

## Source identity

- Archive SHA-256: `fe0eb6cf9bb1534c13805eab688ebe8a298b5cc4ca8341d62aa8856ad970fbbd`
- Declared source branch: `feature/mechanism-graph`
- Declared source commit: `5a00f2b4a536c9790a6bdb5a6e580fc70734d96c`
- Preview package: `phm-design 0.8.0+industrial.10`
- Mainline base declared by the archive: `368bb7c9db0936feb07730e86bb4a8efcc00c7bf`
- Mainline patch: `patches/autogen-industrial-v10.patch` (1,899,052 bytes; SHA-256 `bdd1d9062feb16572e2df1885f84888d058b70dc3c84899da01d96a64cc8d613`)
- Patch inventory: 215 file diffs (204 additions, 11 modifications, 0 deletions); the archive's mainline patch is the selected integration route.
- V9-to-V10 patch: `patches/autogen-industrial-v9-to-v10.patch` (194,360 bytes; SHA-256 `15afb0c7fd76f80881911316c13af4a3bf515891bd1b1a23b768d2343675c3da`)

## Supplied verification claims

The archive's `verification.json` reports 2,693 full-suite passes, 284 mechanism-glob tests, identical public-source/installed runs and replay, and no production approval. These counts describe the supplied package. Use the CI logs for the specific branch under test.

## Integration boundary

- Preserve the published `0.8.0` Stable release and its artifacts.
- V10 is research/development preview only; `production_approved=false`.
- Statistical association is not causal evidence; hypotheses and observations do not become verified physical relations.
- No diagnostic model training or diagnostic-performance measurement is included in V10.
- GitHub lookup of the archive-declared source commit `5a00f2b4a536c9790a6bdb5a6e580fc70734d96c` returned `No commit found for SHA`; source-branch provenance is therefore not independently established in this repository.

## Source integration

Commit `88eb766f99ccb7b59237219887fc2f6f53bf2e2a` applies the complete 215-file mainline patch to `d120141`. Its tree is `3e9ca5274043a2db5f0fefa67d062eb971c50f06`, including the pre-existing handoff and PowerShell helper. Applying the same patch to the original mainline base, without those two branch files, reproduces the supplied tree `bdda9d0645c4a80c122ce4b877c9f688dbc46f41`.

Use the source on this branch directly. The patch helper is only for reconstructing an earlier checkout that lacks V10. Do not reapply the patch here. The local preview wheel version is distinct from the repository package metadata. Keep the existing release tag and artifacts frozen.

For the replay procedure and limitations see [the V10 guide](../../source_product/docs/MECHANISM_CN.md).
