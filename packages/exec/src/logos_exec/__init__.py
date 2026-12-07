"""The execution core: code runs on data only in isolated containers.

- ``sandbox``: one container per analysis bundle (the runner's ``DockerSandbox``).
- ``kernel``: the persistent kernel that runs inside the kernel container, one per study.
- ``host``: ``KernelHost``, the one process that holds the docker socket and starts, feeds and
  stops kernels; every value code emits passes ``logos_agent.CellDisclosure`` there.
- ``client``: ``KernelClient``, how everything else reaches ``KernelHost``.

It knows nothing of outcomes or the seal: the caller chooses the tables it loads."""

from .client import KernelClient
from .host import DockerKernel, KernelHost, Run, serve

__all__ = ["DockerKernel", "KernelClient", "KernelHost", "Run", "serve"]
