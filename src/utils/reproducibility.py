"""
可重現性工具
Reproducibility Utilities
"""
import os
import random

import numpy as np


def set_global_seed(seed: int = 42):
    """設定全域隨機種子，提升實驗可重現性。"""
    if not isinstance(seed, int):
        raise ValueError(f"seed 必須是整數，收到: {type(seed)}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
