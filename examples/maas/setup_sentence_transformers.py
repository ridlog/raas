#!/usr/bin/env python3
"""
手动下载和配置sentence-transformers模型
"""

import os
import sys
import requests
import json
from pathlib import Path
import subprocess

def setup_model_manually():
    """手动设置sentence-transformers模型"""
    
    print("=== Sentence-Transformers 模型手动配置工具 ===")
    
    # 方案1: 设置国内镜像
    print("\n方案1: 配置Hugging Face镜像...")
    
    # 设置环境变量
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.expanduser('~/.cache/huggingface')
    
    print("已设置环境变量:")
    print(f"  HF_ENDPOINT = {os.environ.get('HF_ENDPOINT')}")
    print(f"  HUGGINGFACE_HUB_CACHE = {os.environ.get('HUGGINGFACE_HUB_CACHE')}")
    
    # 方案2: 尝试通过pip安装特定版本
    print("\n方案2: 检查sentence-transformers安装...")
    
    try:
        import sentence_transformers
        print(f"✅ sentence-transformers 已安装，版本: {sentence_transformers.__version__}")
    except ImportError:
        print("❌ sentence-transformers 未安装，尝试安装...")
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', 'sentence-transformers'], 
                          check=True, capture_output=True, text=True)
            print("✅ sentence-transformers 安装成功")
        except subprocess.CalledProcessError as e:
            print(f"❌ 安装失败: {e}")
    
    # 方案3: 测试模型下载
    print("\n方案3: 尝试下载模型...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # 创建模型目录
        model_dir = os.path.expanduser('~/.cache/huggingface/sentence_transformers/sentence-transformers_all-MiniLM-L6-v2')
        os.makedirs(model_dir, exist_ok=True)
        
        print(f"模型缓存目录: {model_dir}")
        
        # 尝试加载模型
        print("正在下载模型...")
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # 测试编码
        test_sentence = "This is a test sentence."
        embedding = model.encode(test_sentence)
        
        print(f"✅ 模型下载和测试成功!")
        print(f"  测试句子: {test_sentence}")
        print(f"  嵌入维度: {embedding.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ 模型下载失败: {e}")
        
        # 方案4: 手动下载配置文件
        print("\n方案4: 尝试手动配置...")
        return setup_offline_alternative()

def setup_offline_alternative():
    """设置离线替代方案"""
    
    print("配置离线替代实现...")
    
    # 创建基本的模型配置
    model_dir = os.path.expanduser('~/.cache/huggingface/sentence_transformers/offline_backup')
    os.makedirs(model_dir, exist_ok=True)
    
    # 创建基本配置文件
    config = {
        "model_type": "bert",
        "max_seq_length": 512,
        "do_lower_case": True,
        "embedding_dimension": 384,
        "offline_mode": True
    }
    
    config_path = os.path.join(model_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ 离线配置已保存到: {config_path}")
    
    # 测试离线实现
    try:
        # 模拟测试我们的controller_grpo实现
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
        
        # 导入测试
        print("测试controller_grpo模块...")
        from maas.ext.maas.models.controller_grpo import SentenceEncoder
        
        encoder = SentenceEncoder()
        test_embedding = encoder("Test sentence for offline encoding")
        
        print(f"✅ 离线编码器测试成功!")
        print(f"  嵌入维度: {test_embedding.shape}")
        print(f"  嵌入类型: {type(test_embedding)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 离线实现测试失败: {e}")
        return False

def main():
    """主函数"""
    print("开始配置sentence-transformers模型...")
    
    success = setup_model_manually()
    
    if success:
        print("\n🎉 模型配置成功!")
        print("\n接下来您可以:")
        print("1. 重新运行 GRPO 训练命令")
        print("2. 如果还有问题，重启Python环境")
    else:
        print("\n❌ 自动配置失败")
        print("\n手动解决方案:")
        print("1. 检查网络连接")
        print("2. 尝试使用VPN")
        print("3. 或者使用我们的离线fallback实现（已自动启用）")
    
    print(f"\n环境变量设置:")
    print(f"  HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '未设置')}")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())