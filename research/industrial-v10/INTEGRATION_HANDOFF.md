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

The archive's `verification.json` reports 2,693 full-suite passes, 284 mechanism-glob tests, identical public-source/installed runs and replay, and no production approval. These are source-package supplied results; they have not been rerun on GitHub Actions in this repository.

## Integration boundary

- Preserve the published `0.8.0` Stable release and its artifacts.
- V10 is research/development preview only; `production_approved=false`.
- Statistical association is not causal evidence; hypotheses and observations do not become verified physical relations.
- No diagnostic model training or diagnostic-performance measurement is included in V10.
- GitHub lookup of the archive-declared source commit `5a00f2b4a536c9790a6bdb5a6e580fc70734d96c` returned `No commit found for SHA`; source-branch provenance is therefore not independently established in this repository.
- The complete source patch still must be applied and reviewed against the declared mainline base before this branch can be described as containing V10 implementation.

## Current transport limitation

The source archive is attached to the originating ChatGPT conversation, but this GitHub write path accepts repository text/blob/tree objects rather than that attachment as a file reference. The Git runtime in the current execution environment cannot resolve `github.com`. Therefore this commit records immutable source identity and integration requirements; it does **not** claim that the 215-file V10 patch has been pushed or applied.


## Local integration path

Because the current GitHub connector cannot transfer the conversation ZIP as a Git blob, a guarded PowerShell helper is provided at `scripts/apply_industrial_v10.ps1`. From a clean local clone of `clonetimer/autogen`, run:

```powershell
./scripts/apply_industrial_v10.ps1 -PatchPath "C:\path\to\autogen-v10-work\patches\autogen-industrial-v10.patch" -Push
```

The helper verifies the exact main SHA and patch SHA-256, checks the patch before applying, runs the full V10 pytest suite using uv, and only then commits and optionally pushes the existing integration branch. It stops without committing/pushing if any precondition or test fails. It does not merge or publish a release.
