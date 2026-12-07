# The kernel image: the sandbox image's libraries (same base digest, same pins as
# services/runner/sandbox/Dockerfile; change them together) and the persistent kernel, nothing else.
# Every math library runs on one thread and the hash seed is fixed, so a run gives the same hash on
# every replay. Build from the repository root: task exec:image
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN pip install --no-cache-dir numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 statsmodels==0.15.0 \
    pyarrow==26.0.0 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0 \
    && pip uninstall -y pip setuptools wheel
COPY packages/exec/src/logos_exec/kernel.py /opt/kernel.py
USER 65534:65534
# Run with `docker run -i`: requests come one JSON per line on stdin, replies leave on stdout.
ENTRYPOINT ["python", "/opt/kernel.py"]
