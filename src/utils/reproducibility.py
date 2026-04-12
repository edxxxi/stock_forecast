"""
可重現性工具
Reproducibility Utilities
"""
import os
import random
import numpy as np
import tensorflow as tf


def set_global_seed(seed: int = 42):
    """
    設定全域隨機種子，提升訓練可重現性

    Args:
        seed: 隨機種子
    """
    if not isinstance(seed, int):
        raise ValueError(f"seed 必須是整數，收到: {type(seed)}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    if hasattr(tf.config, "experimental") and hasattr(tf.config.experimental, "enable_op_determinism"):
        tf.config.experimental.enable_op_determinism()
