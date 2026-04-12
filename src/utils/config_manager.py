"""
配置管理工具
Configuration Management Utility
"""
import os
import yaml
from typing import Dict, Any


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: str = None):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路徑，默認為 config/config.yaml
        """
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            config_path = os.path.join(base_dir, 'config', 'config.yaml')
        
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """載入配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"配置文件格式錯誤: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        獲取配置值
        
        Args:
            key: 配置鍵，支援點號分隔的嵌套鍵，如 'model.lstm.units'
            default: 默認值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """
        獲取模型配置
        
        Args:
            model_name: 模型名稱 (lstm, gru, transformer)
            
        Returns:
            模型配置字典
        """
        return self.get(f'model.{model_name}', {})
    
    def get_data_config(self) -> Dict[str, Any]:
        """獲取資料配置"""
        return self.get('data', {})
    
    def get_technical_indicators_config(self) -> Dict[str, Any]:
        """獲取技術指標配置"""
        return self.get('technical_indicators', {})
    
    def get_paths(self) -> Dict[str, str]:
        """獲取路徑配置"""
        return self.get('paths', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        """獲取訓練配置"""
        return self.get('training', {})
    
    def get_streamlit_config(self) -> Dict[str, Any]:
        """獲取 Streamlit 配置"""
        return self.get('streamlit', {})


# 創建全局配置實例
_config_manager = None


def get_config_manager() -> ConfigManager:
    """獲取全局配置管理器實例"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_config(key: str, default: Any = None) -> Any:
    """快捷方法：獲取配置值"""
    return get_config_manager().get(key, default)


if __name__ == "__main__":
    # 測試配置管理器
    config = ConfigManager()
    print("LSTM 配置:", config.get_model_config('lstm'))
    print("資料配置:", config.get_data_config())
    print("技術指標配置:", config.get_technical_indicators_config())
