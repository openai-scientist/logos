import threading
from types import SimpleNamespace

import pytest
from kernels import launcher

from logos_exec import KernelClient, KernelHost, serve

KEY = "test-kernel-host-key"


@pytest.fixture
def make_host():
    """A factory: ``make_host(launcher, **settings)`` is a ``KernelClient`` and its host, served
    over HTTP on a free local port; every host is closed at the end."""
    made = []

    def make(kernel_launcher, **settings) -> tuple[KernelClient, KernelHost]:
        host = KernelHost(kernel_launcher, **settings)
        server = serve(host, KEY, ("127.0.0.1", 0))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        made.append((server, host))
        url = f"http://127.0.0.1:{server.server_address[1]}"
        return KernelClient(url, KEY), host

    yield make
    for server, host in made:
        server.shutdown()
        server.server_close()
        host.close()


@pytest.fixture(params=["local", "docker"])
def kernel(request, make_host) -> SimpleNamespace:
    """A client of a fresh host (``client``, ``host``, ``kind``), once over the test-only local
    kernel and once over docker."""
    client, host = make_host(launcher(request.param))
    return SimpleNamespace(client=client, host=host, kind=request.param)
