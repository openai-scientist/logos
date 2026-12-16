# The data agent's sandbox image, for the SDK's SandboxAgent (Docker backend, network off).
# The kernel image's libraries (same base digest, same pins as packages/exec/image/Dockerfile;
# change them together) plus ruptures (BSD-2-Clause) and cleanlab (Apache-2.0), so the agent's own
# code can look for change points and wrong labels, and altair (BSD-3-Clause; its dependencies
# jinja2 and markupsafe BSD-3-Clause, jsonschema, referencing, rpds-py, attrs and narwhals MIT,
# packaging Apache-2.0 OR BSD-2-Clause, typing-extensions PSF-2.0) so it can write Vega-Lite specs,
# and the mining the agent writes itself: mlxtend (BSD-3-Clause; FP-growth and association rules;
# it needs matplotlib, Matplotlib License), kmodes (MIT; k-prototypes on mixed columns) and gower
# (MIT; Gower distance). HDBSCAN and permutation importance come with scikit-learn. /workspace belongs to the non-root user, because
# the SDK writes the tables there. Build from the repository root:
#   docker build -f services/management/src/management/workspace/data/sandbox_image/Dockerfile -t logos-data-sandbox:latest .
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN pip install --no-cache-dir numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 statsmodels==0.15.0 \
    pyarrow==26.0.0 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0 \
    ruptures==1.1.10 cleanlab==2.9.0     altair==6.4.0 jinja2==3.1.6 markupsafe==3.0.4 jsonschema==4.26.0     jsonschema-specifications==2025.9.1 referencing==0.37.0 rpds-py==2026.9.1 attrs==26.1.0     narwhals==2.30.0 packaging==26.4 typing-extensions==4.16.0 \
    mlxtend==0.25.0 matplotlib==3.11.2 kmodes==0.12.2 gower==0.1.2 \
    && pip uninstall -y pip setuptools wheel \
    && mkdir /workspace && chown 65534:65534 /workspace
USER 65534:65534
WORKDIR /workspace
