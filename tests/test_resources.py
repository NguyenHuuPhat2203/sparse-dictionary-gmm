import subprocess
import sys

import pytest

_CAPPED_ALLOCATION = """
import numpy as np
from sparse_dictionary_gmm.resources import limit_ram, peak_ram_mb
limit_ram(1)
np.ones(2**24)  # 128 MiB fits under the cap
try:
    np.ones(2**28)  # 2 GiB does not
except MemoryError:
    print("capped", peak_ram_mb())
"""


@pytest.mark.skipif(sys.platform != "win32", reason="the job-object RAM cap is Windows-only")
def test_ram_cap_rejects_allocations_above_the_limit():
    out = subprocess.run([sys.executable, "-c", _CAPPED_ALLOCATION], capture_output=True, text=True, timeout=120)
    status, peak_mb = out.stdout.split()
    assert status == "capped", out.stderr
    assert 128 < float(peak_mb) < 1024
