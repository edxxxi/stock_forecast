"""
日誌管理工具
Logging Utility
"""
import os
import logging
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    log_dir: str = "logs"
) -> logging.Logger:
    """
    設置日誌記錄器
    
    Args:
        name: 日誌記錄器名稱
        log_file: 日誌文件名，如果為 None 則自動生成
        level: 日誌級別
        log_dir: 日誌目錄
        
    Returns:
        配置好的日誌記錄器
    """
    # 創建日誌目錄
    os.makedirs(log_dir, exist_ok=True)
    
    # 生成日誌文件名
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"{name}_{timestamp}.log"
    
    log_path = os.path.join(log_dir, log_file)
    
    # 創建日誌記錄器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重複添加 handler
    if logger.handlers:
        return logger
    
    # 創建文件處理器
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(level)
    
    # 創建控制台處理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # 創建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加處理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


class LoggerMixin:
    """日誌混合類，可被其他類繼承以快速獲得日誌功能"""
    
    @property
    def logger(self) -> logging.Logger:
        """獲取日誌記錄器"""
        if not hasattr(self, '_logger'):
            self._logger = setup_logger(self.__class__.__name__)
        return self._logger


if __name__ == "__main__":
    # 測試日誌記錄器
    logger = setup_logger("test")
    logger.info("這是一條測試訊息")
    logger.warning("這是一條警告訊息")
    logger.error("這是一條錯誤訊息")
