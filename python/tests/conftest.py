"""The tests also run with old versions of `anndata`, which has no text of pandas 3."""

import anndata as ad
import pandas as pd
from packaging.version import Version

if Version(ad.__version__) < Version("0.12") and Version(pd.__version__) >= Version(
    "3"
):
    pd.set_option("future.infer_string", False)
