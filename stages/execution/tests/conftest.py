import os

# The tables of the tests are small: more threads only wait for each other. Set before any test
# imports the numeric libraries, which read it once.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
