"""
Moved to `cachalot.storage.quant_affine` in 0.95.0, because the server's DSpark draft (`CACHALOT_DSPARK_DEPTH`) packs its
experts with `quantize_2bit` at load. This alias keeps `from quant_affine import ...` working for the benchmarks and tests:
the module object is the one in `src`, private names included.
"""

import sys

from cachalot.storage import quant_affine as _impl

sys.modules[__name__] = _impl
