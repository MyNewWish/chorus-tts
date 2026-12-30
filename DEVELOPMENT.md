# Developing chorus-tts

This page covers building the image, the local dev loop and publishing releases. To *use* chorus-tts, see the [README](README.md). For the architecture, the code invariants and how to add an engine, see [AGENTS.md](AGENTS.md).

## Build from source

You need the same things as a user (an NVIDIA GPU, Docker with GPU support), plus a clone of this repo. The `docker-compose.build.yml` overlay builds the image locally instead of pulling it:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

To bake the Qwen3 and Kokoro weights into the image (a bigger image, but no download on first start), add `--build-arg PRELOAD_WEIGHTS=1`.

## Dev loop

Build once, then iterate without rebuilding. The `docker-compose.dev.yml` overlay mounts `app/`, `workers/` and `scripts/` over the image and serves on port 8000:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml -f docker-compose.dev.yml up -d --build
```

To skip typing the `-f` flags, put `COMPOSE_FILE=docker-compose.yml;docker-compose.build.yml;docker-compose.dev.yml` in your `.env` (use `:` instead of `;` on Linux/macOS). Plain `docker compose ...` commands then use all three files.

* After editing `app/`, run `docker compose restart`; no rebuild is needed.
* A worker picks up `workers/` edits the next time it starts.
* Add-on envs installed from `/ui` live in the data volume, so they survive rebuilds. After editing a recipe in `scripts/engines/`, rebuild that env with `curl -X POST localhost:8000/admin/engines/<name>/install`; the weights are kept.
* Rebuild only when you change the `Dockerfile` or `requirements.txt`.

For the smoke tests and what counts as done, see [AGENTS.md → Verification](AGENTS.md#verification).

## Image variants

| Tag | Contents |
|---|---|
| `:latest`, `:<version>` | Qwen3, Kokoro and Edge built in; add-ons installed at runtime from `/ui` (default) |
| `:full`, `:<version>-full` | every add-on baked in, about 45 GB uncompressed; for offline or air-gapped hosts |

## Publish with GitHub Actions

`.github/workflows/publish.yml` builds both variants and pushes them to `ghcr.io/mynewwish/chorus-tts`, using the built-in `GITHUB_TOKEN` (no personal token needed).

* **Release:** push a version tag. It publishes `:1.0.0` and `:latest`, plus `:1.0.0-full` and `:full`:

  ```bash
  git tag v1.0.0 && git push origin v1.0.0
  ```
* **Manual:** Actions → *Publish image* → *Run workflow*, then pick `both`, `lean` or `full`.
* **Runners:**
  * **Lean** (`:latest`) builds on GitHub-hosted `ubuntu-latest`, after the workflow frees preinstalled tooling.
  * **Full** is about 45 GB uncompressed: one 6–8 GB Python environment per worker engine. Building it needs about 60 GB of free disk, which free hosted runners don't have. It builds only when the repository variable `FULL_RUNNER` names a runner that has the space: a self-hosted Linux runner (WSL Ubuntu next to Docker works) or a larger-runner label. Without that variable, full is skipped with a warning. You can also publish full from your machine with the scripts below.
* **Cost:** none for this public repo. Standard GitHub-hosted runners and GHCR storage are free for public repositories. The full build takes roughly 30–60 minutes on your own runner.

## Publish from your machine

1. **Log in to the registry** (once). GHCR needs a token with `write:packages`:

   ```bash
   gh auth refresh -h github.com -s write:packages
   gh auth token | docker login ghcr.io -u <github-login> --password-stdin
   ```

2. **Build and push.** The scripts tag the image `:<git-sha>`, `:latest` and, if `VERSION` is set, `:<version>`:

   ```powershell
   ./scripts/publish.ps1 -Version 1.0.0        # Windows / PowerShell
   ```
   ```bash
   VERSION=1.0.0 scripts/publish.sh            # Linux / macOS
   ```

   Options:
   * `-NoPush` / `NO_PUSH=1` builds and tags without pushing.
   * `-Full` / `FULL=1` bakes every add-on in and tags `:full`, `:<version>-full`, `:<sha>-full`.
   * `-ExtraEngines "chatterbox piper"` / `EXTRA_ENGINES=...` bakes only those add-ons in (names: `chatterbox indextts cosyvoice f5 piper breezyvoice`).
   * `-Image docker.io/<user>/chorus-tts` / `IMAGE=...` uses another registry.

3. **Check it** on any GPU host with `docker compose pull && docker compose up -d`.

### GHCR package visibility

The `org.opencontainers.image.source` label links the GHCR package to this repo. A newly created GHCR package can start out private even when the repo is public. After the first publish, open the package (repo page → *Packages* → *chorus-tts* → *Package settings*) and set *Change visibility* to **Public**. You only need to do this once.
