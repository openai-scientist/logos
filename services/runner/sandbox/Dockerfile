# The sandbox image: the harness and the libraries an analysis bundle may use, nothing else.
# The versions equal the ones in uv.lock; change them together.
# Build from the repository root: docker build -f services/runner/sandbox/Dockerfile -t logos-sandbox .
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
RUN pip install --no-cache-dir numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 statsmodels==0.15.0 \
    pyarrow==26.0.0 \
    && pip uninstall -y pip setuptools wheel
COPY services/runner/sandbox/harness.py /opt/harness.py
USER 65534:65534
# Run with `docker run -i`: the inputs come as a tar on stdin, the result leaves on stdout.
ENTRYPOINT ["python", "/opt/harness.py"]
