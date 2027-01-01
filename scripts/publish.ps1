<#
.SYNOPSIS
  Build the chorus-tts image and push it to a container registry.

.EXAMPLE
  ./scripts/publish.ps1                                # lean image: push :<git-sha> and :latest
  ./scripts/publish.ps1 -Version 1.0.0                 # also tags :1.0.0
  ./scripts/publish.ps1 -NoPush                        # build and tag only
  ./scripts/publish.ps1 -Full                          # bake every add-on in, tags get a -full suffix
  ./scripts/publish.ps1 -Image docker.io/<user>/chorus-tts # Docker Hub instead of GHCR

  Log in first (GHCR):
    gh auth refresh -h github.com -s write:packages
    gh auth token | docker login ghcr.io -u <github-login> --password-stdin
#>
param(
  [string]$Image = "ghcr.io/mynewwish/chorus-tts",
  [string]$Version = "",
  [string]$ExtraEngines = "",          # empty = lean image (add-ons install from /ui); see -Full
  [switch]$Full,                       # bake every add-on in; tags :full, :<ver>-full, :<sha>-full
  [switch]$NoLatest,
  [switch]$NoPush
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$sha = (git rev-parse --short HEAD).Trim()
if (git status --porcelain --untracked-files=no) { $sha = "$sha-dirty"; Write-Warning "Working tree has uncommitted changes" }
$suffix = ""; $alias = "latest"
if ($Full) { $suffix = "-full"; $alias = "full"; if (-not $ExtraEngines) { $ExtraEngines = "core chatterbox indextts cosyvoice f5 piper breezyvoice stableaudio qwen3asr whisper onnxasr" } }
$tags = @("$sha$suffix")
if ($Version) { $tags += "$Version$suffix" }
if (-not $NoLatest) { $tags += $alias }
$tagArgs = $tags | ForEach-Object { "-t"; "${Image}:$_" }

Write-Host "Building $Image with tags: $($tags -join ', ')" -ForegroundColor Cyan
docker build . @tagArgs `
  --build-arg "EXTRA_ENGINES=$ExtraEngines" `
  --build-arg "VERSION=$(if ($Version) { $Version } else { $sha })" `
  --build-arg "REVISION=$(git rev-parse HEAD)"
if ($LASTEXITCODE) { throw "docker build failed" }

if ($NoPush) { Write-Host "Built (not pushed)." -ForegroundColor Green; return }
foreach ($t in $tags) {
  Write-Host "Pushing ${Image}:$t" -ForegroundColor Cyan
  docker push "${Image}:$t"
  if ($LASTEXITCODE) { throw "docker push failed for ${Image}:$t (are you logged in? see the help at the top)" }
}
Write-Host "Published: $($tags | ForEach-Object { "${Image}:$_" } | Out-String)" -ForegroundColor Green
