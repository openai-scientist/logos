# Runner with sandboxd

`docker-compose.runner.yml` runs a runner next to the data and `sandboxd`, the service that starts
one sandbox container per analysis bundle.

- The runner has no docker socket. It reads the data folder read-only, keeps its dataset list in
  the `runner-home` volume, and sends each bundle to `sandboxd` with the shared `SANDBOX_KEY`.
- `sandboxd` holds the socket and nothing else. It sits only on an `internal: true` network,
  publishes no port, and serves one route, `POST /run`, behind the key and a 256 MiB body cap.
  The body is the input tar, streamed into the container's stdin. The image, the runtime, the
  memory and the container flags are its own settings; a request cannot change them.
- **The container's memory must hold the table.** The harness reads the frame in memory, not
  from disk, so `SANDBOXD_MEMORY` (default `1g`, no swap) must cover the asked columns of the
  exploration rows several times over, plus what the bundle builds from them. A bundle that runs
  out of memory ends as a failed run, not as a finding.
- sandboxd runs up to `SANDBOXD_SLOTS` bundles at once (default 4). A run past that waits for a
  slot, up to `SANDBOXD_QUEUE_SECONDS` (default 300), then gets 429. The runner asks again with a
  growing pause, three tries in all, then reports `sandbox_unavailable`, never an analysis
  failure. Each running container holds `SANDBOXD_MEMORY`, so slots x memory must fit the host.
- The runner computes `RUNNER_CONCURRENCY` jobs at once (default 4). `RUNNER_MODE=cloud` with
  `RUNNER_SERVICE_KEY` (the Platform's `RUNNER_SERVICE_KEY`) serves the jobs of Platform-stored
  files instead of a registered local file, reading each file from the Platform for its job.
- Each bundle runs with no network, a read-only root, user 65534, no capabilities, no new
  privileges, capped memory (no swap), processes, open files and `/tmp`, and a wall-clock limit.
  No host folder is mounted: the inputs go in on stdin and the result comes back on stdout.
- The split, the disclosure rules and the output firewall stay in the runner; the firewall is the
  last check before a result leaves.

## Remaining risk

- **A compromise of sandboxd is root on the host.** Whoever controls the docker socket controls
  the host. Its surface is one authenticated route that passes bytes through and never parses
  the data, but it is not zero.
- **Rootless Docker on the host narrows it:** the socket then gives the rights of one user, not
  root.
- **Run each bundle under gVisor.** Install `runsc` on the host and set `SANDBOXD_RUNTIME=runsc`;
  a kernel exploit from a bundle then meets gVisor's kernel, not the host's.
- Pull images by the commit SHA tag the deploy workflow pushed (`IMAGE_TAG`), never `latest`.
