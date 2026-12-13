[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PatchPath,
    [switch]$Push
)

$ErrorActionPreference = "Stop"
$ExpectedMain = "368bb7c9db0936feb07730e86bb4a8efcc00c7bf"
$ExpectedPatchSha256 = "bdd1d9062feb16572e2df1885f84888d058b70dc3c84899da01d96a64cc8d613"
$Branch = "feature/industrial-v10-mechanism-graph"

function Invoke-Git {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$GitArgs)
    & git @GitArgs
    if ($LASTEXITCODE -ne 0) {
        throw "git $($GitArgs -join ' ') failed with exit code $LASTEXITCODE"
    }
}

$repoRoot = (& git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $repoRoot) {
    throw "Run this script from inside a local clonetimer/autogen Git working tree."
}
$repoRoot = $repoRoot.Trim()
Push-Location $repoRoot
try {
    $origin = (& git remote get-url origin).Trim()
    if ($origin -notmatch 'github\.com[:/]clonetimer/autogen(?:\.git)?$') {
        throw "Unexpected origin remote: $origin"
    }

    $dirty = (& git status --porcelain)
    if ($dirty) {
        throw "Working tree is not clean. Commit or stash local changes before running."
    }

    Invoke-Git fetch origin
    $remoteMain = (& git rev-parse origin/main).Trim()
    if ($remoteMain -ne $ExpectedMain) {
        throw "main moved. Expected $ExpectedMain but origin/main is $remoteMain. Stop and review/rebase the patch."
    }

    $localBranch = (& git branch --show-current).Trim()
    if ($localBranch -ne $Branch) {
        $localExists = (& git branch --list $Branch).Trim()
        if ($localExists) {
            Invoke-Git switch $Branch
        } else {
            $remoteExists = (& git branch -r --list "origin/$Branch").Trim()
            if ($remoteExists) {
                Invoke-Git switch --track -c $Branch "origin/$Branch"
            } else {
                Invoke-Git switch -c $Branch origin/main
            }
        }
    }

    if ((& git status --porcelain)) {
        throw "Target branch has local modifications. Stop rather than overwrite them."
    }

    $resolvedPatch = (Resolve-Path -LiteralPath $PatchPath).Path
    $actualPatchSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $resolvedPatch).Hash.ToLowerInvariant()
    if ($actualPatchSha -ne $ExpectedPatchSha256) {
        throw "Patch SHA-256 mismatch. Expected $ExpectedPatchSha256 but got $actualPatchSha."
    }

    Write-Host "Checking V10 patch against $((git rev-parse HEAD).Trim()) ..."
    Invoke-Git apply --check $resolvedPatch
    Invoke-Git apply --3way $resolvedPatch
    Invoke-Git diff --check

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv is required. Install uv, then rerun this script."
    }

    Write-Host "Installing the V10 project's pinned development dependencies ..."
    & uv sync --project source_product --extra dev
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed." }

    Write-Host "Running the complete PHM test suite ..."
    & uv run --project source_product python -m pytest -q source_product/tests/phm_design
    if ($LASTEXITCODE -ne 0) { throw "V10 test suite failed. No commit or push was performed." }

    Invoke-Git add -A
    Invoke-Git diff --cached --check
    Invoke-Git commit -m "feat: integrate industrial mechanism graph V10"

    if ($Push) {
        Invoke-Git push -u origin $Branch
        Write-Host "Pushed $Branch. Existing PR #64 will update automatically."
    } else {
        Write-Host "Local V10 integration and tests passed. Re-run with -Push to publish the branch."
    }
}
finally {
    Pop-Location
}
