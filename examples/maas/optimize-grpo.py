#!/usr/bin/env python3
"""
GRPO Enhanced MaAS Optimizer Entry Point

This script provides a command-line interface for running GRPO-enhanced 
MaAS optimization on various datasets with configurable parameters.

Usage:
    python optimize-grpo.py --dataset GSM8K --sample 4 --enable_grpo
    python optimize-grpo.py --dataset MATH --grpo_config grpo_math_config.yaml
    python optimize-grpo.py --dataset HumanEval --is_test --load_controller
"""

import argparse
import yaml
import os
import sys
from typing import Dict, Any, Optional

# 导入MaAS配置
try:
    from maas.configs.models_config import ModelsConfig
except ImportError:
    print("Warning: Cannot import MaAS configs, using default configuration")
    class ModelsConfig:
        @staticmethod
        def default():
            return {}
        def get(self, name):
            return {}

# 导入GRPO优化器
try:
    from maas.ext.maas.scripts.optimizer_grpo import OptimizerGRPO
    from maas.ext.maas.benchmark.benchmark_grpo import GRPOConfig
    grpo_available = True
except ImportError:
    try:
        import sys
        # 添加MaAS-main到路径
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
        from maas.ext.maas.scripts.optimizer_grpo import OptimizerGRPO
        from maas.ext.maas.benchmark.benchmark_grpo import GRPOConfig
        grpo_available = True
    except ImportError:
        try:
            # 尝试相对路径
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'maas', 'ext', 'maas', 'scripts'))
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'maas', 'ext', 'maas', 'benchmark'))
            from optimizer_grpo import OptimizerGRPO
            from benchmark_grpo import GRPOConfig
            grpo_available = True
        except ImportError:
            print("Error: Cannot import GRPO optimizer. Please ensure all GRPO components are properly installed.")
            print("Looking for files in:")
            print(f"  - {os.path.join(os.path.dirname(__file__), '..', '..', 'maas', 'ext', 'maas', 'scripts', 'optimizer_grpo.py')}")
            print(f"  - {os.path.join(os.path.dirname(__file__), '..', '..', 'maas', 'ext', 'maas', 'benchmark', 'benchmark_grpo.py')}")
            grpo_available = False

# 导入实验配置
try:
    from maas.ext.maas.benchmark.experiment_configs import EXPERIMENT_CONFIGS
except ImportError:
    # 提供基本实验配置
    EXPERIMENT_CONFIGS = {
        "GSM8K": type('Config', (), {
            'dataset': 'GSM8K',
            'question_type': 'math',
            'operators': ['Generate', 'Review', 'Revise', 'Verify']
        }),
        "MATH": type('Config', (), {
            'dataset': 'MATH', 
            'question_type': 'math',
            'operators': ['Generate', 'Review', 'Revise', 'Verify', 'Analyze']
        }),
        "HumanEval": type('Config', (), {
            'dataset': 'HumanEval',
            'question_type': 'code', 
            'operators': ['Generate', 'Debug', 'Test', 'Optimize']
        })
    }

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="GRPO Enhanced MaAS Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 基本GRPO训练（使用默认参数）
  python optimize-grpo.py --dataset GSM8K --sample 4

  # 使用自定义GRPO配置文件
  python optimize-grpo.py --dataset MATH --grpo_config configs/grpo_math.yaml

  # 测试模式（会自动加载训练好的控制器权重）
  python optimize-grpo.py --dataset HumanEval --is_test

  # 调整GRPO关键参数
  python optimize-grpo.py --dataset MATH --max_sampling_rounds 8 --noise_scale 0.03

  # 仅验证配置不运行训练
  python optimize-grpo.py --dataset GSM8K --validate_config
        """
    )
    
    # 基础参数
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(EXPERIMENT_CONFIGS.keys()),
        required=True,
        help="Dataset type (GSM8K, MATH, HumanEval)"
    )
    
    parser.add_argument(
        "--sample", 
        type=int, 
        default=4, 
        help="Sample count per training iteration"
    )
    
    parser.add_argument(
        "--optimized_path",
        type=str,
        default="maas/ext/maas/scripts/optimized_grpo",
        help="Path to save optimized results"
    )
    
    parser.add_argument(
        "--round", 
        type=int, 
        default=1, 
        help="Training round number"
    )
    
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=4, 
        help="Training batch size"
    )
    
    # 模型配置
    parser.add_argument(
        "--opt_model_name",
        type=str,
        default="gpt-4o-mini",
        help="Model for optimization tasks"
    )
    
    parser.add_argument(
        "--exec_model_name",
        type=str,
        default="gpt-4o-mini", 
        help="Model for execution tasks"
    )
    
    parser.add_argument(
        "--lr", 
        type=float, 
        default=0.01, 
        help="Learning rate"
    )
    
    # 运行模式
    parser.add_argument(
        "--is_test",
        action="store_true",
        help="Run in test mode instead of training"
    )
    
    parser.add_argument(
        "--is_textgrad", 
        action="store_true", 
        help="Enable textgrad optimization"
    )
    
    # GRPO相关参数（简化版）
    grpo_group = parser.add_argument_group('GRPO Configuration')
    
    grpo_group.add_argument(
        "--grpo_config",
        type=str,
        help="Path to GRPO configuration YAML file (optional, uses dataset defaults if not provided)"
    )
    
    grpo_group.add_argument(
        "--max_sampling_rounds",
        type=int,
        default=6,
        help="Maximum number of sampling rounds per problem (default: 6)"
    )
    
    grpo_group.add_argument(
        "--success_threshold",
        type=int,
        default=2, 
        help="Number of consecutive successes required to stop sampling (default: 2)"
    )
    
    grpo_group.add_argument(
        "--noise_scale",
        type=float,
        default=0.05,
        help="Architecture noise scale for diversity (default: 0.05)"
    )
    
    grpo_group.add_argument(
        "--cost_weight",
        type=float,
        default=3.0,
        help="Weight for cost in utility calculation (default: 3.0)"
    )
    
    # 高级选项
    advanced_group = parser.add_argument_group('Advanced Options')
    
    advanced_group.add_argument(
        "--save_detailed_logs",
        action="store_true",
        help="Save detailed training logs and statistics"
    )
    
    advanced_group.add_argument(
        "--validate_config",
        action="store_true",
        help="Only validate configuration without running optimization"
    )

    return parser.parse_args()

def load_grpo_config(config_path: str) -> Dict[str, Any]:
    """从YAML文件加载GRPO配置"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config.get('grpo', {})
    except Exception as e:
        print(f"Error loading GRPO config from {config_path}: {e}")
        return {}

def detect_grpo_availability() -> bool:
    """检测GRPO组件是否可用"""
    try:
        # 检查核心GRPO组件是否存在
        from maas.ext.maas.models.utils_grpo import GRPOConfig, GRPOSamplingStrategy
        from maas.ext.maas.models.controller_grpo import ArchitectureDiversityController
        from maas.ext.maas.scripts.optimizer_grpo import OptimizerGRPO
        return True
    except ImportError:
        return False

def create_grpo_config(args) -> GRPOConfig:
    """基于命令行参数创建GRPO配置"""
    
    # 基础配置
    config_dict = {
        'enable_grpo': True,  # 默认启用GRPO
        'max_sampling_rounds': args.max_sampling_rounds,
        'success_threshold': args.success_threshold,
        'architecture_noise_scale': args.noise_scale,
        'cost_weight': args.cost_weight,
        'normalization_strategy': 'group_mean'  # 固定使用group_mean策略
    }
    
    # 如果提供了配置文件，合并配置
    if args.grpo_config:
        file_config = load_grpo_config(args.grpo_config)
        config_dict.update(file_config)
    
    # 数据集特定的默认配置调整
    dataset_defaults = {
        "GSM8K": {
            'max_sampling_rounds': 6,
            'architecture_noise_scale': 0.05,
            'cost_weight': 3.0
        },
        "MATH": {
            'max_sampling_rounds': 8,
            'architecture_noise_scale': 0.03,  
            'cost_weight': 2.0
        },
        "HumanEval": {
            'max_sampling_rounds': 4,
            'architecture_noise_scale': 0.08,
            'cost_weight': 4.0
        }
    }
    
    if args.dataset in dataset_defaults:
        defaults = dataset_defaults[args.dataset]
        for key, value in defaults.items():
            # 只有当参数使用默认值时才应用数据集特定默认值
            if key == 'max_sampling_rounds' and args.max_sampling_rounds == 6:
                config_dict[key] = value
            elif key == 'architecture_noise_scale' and args.noise_scale == 0.05:
                config_dict[key] = value
            elif key == 'cost_weight' and args.cost_weight == 3.0:
                config_dict[key] = value
    
    return GRPOConfig(**config_dict)

def validate_configuration(args, grpo_config: GRPOConfig) -> bool:
    """验证配置有效性"""
    issues = []
    
    # 验证基础参数
    if args.sample <= 0:
        issues.append("Sample count must be positive")
    
    if args.batch_size <= 0:
        issues.append("Batch size must be positive")
    
    if args.lr <= 0:
        issues.append("Learning rate must be positive")
    
    # 验证GRPO配置
    if grpo_config.max_sampling_rounds <= 0:
        issues.append("Max sampling rounds must be positive")
    
    if grpo_config.success_threshold > grpo_config.max_sampling_rounds:
        issues.append("Success threshold cannot exceed max sampling rounds")
    
    if grpo_config.architecture_noise_scale < 0:
        issues.append("Architecture noise scale cannot be negative")
    
    if grpo_config.cost_weight < 0:
        issues.append("Cost weight cannot be negative")
    
    # 验证路径
    if not os.path.exists(os.path.dirname(args.optimized_path)):
        try:
            os.makedirs(os.path.dirname(args.optimized_path), exist_ok=True)
        except Exception as e:
            issues.append(f"Cannot create output directory: {e}")
    
    # 报告问题
    if issues:
        print("Configuration validation failed:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    print("Configuration validation passed ✓")
    return True

def print_standard_maas_summary(args):
    """打印标准MaAS配置摘要"""
    print("\n" + "="*60)
    print("标准 MaAS 优化配置")
    print("="*60)
    
    print(f"数据集: {args.dataset}")
    print(f"模式: {'测试' if args.is_test else '训练'}")
    print(f"采样数量: {args.sample}")
    print(f"批大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print(f"输出路径: {args.optimized_path}")
    
    print("\n注意: GRPO组件不可用，使用标准MaAS REINFORCE算法")
    print("="*60 + "\n")

def print_configuration_summary(args, grpo_config: GRPOConfig):
    """打印配置摘要"""
    print("\n" + "="*60)
    print("GRPO Enhanced MaAS Optimization Configuration")
    print("="*60)
    
    print(f"Dataset: {args.dataset}")
    print(f"Mode: {'Test' if args.is_test else 'Training'}")
    print(f"Sample Count: {args.sample}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"Output Path: {args.optimized_path}")
    
    print("\nGRPO Configuration:")
    print(f"  Enabled: {grpo_config.enable_grpo}")
    if grpo_config.enable_grpo:
        print(f"  Max Sampling Rounds: {grpo_config.max_sampling_rounds}")
        print(f"  Success Threshold: {grpo_config.success_threshold}")
        print(f"  Architecture Noise Scale: {grpo_config.architecture_noise_scale}")
        print(f"  Cost Weight: {grpo_config.cost_weight}")
        print(f"  Normalization Strategy: {grpo_config.normalization_strategy}")
    
    print("="*60 + "\n")

def save_run_config(args, grpo_config: GRPOConfig):
    """保存运行配置以便复现"""
    config_to_save = {
        'run_args': vars(args),
        'grpo_config': {
            'enable_grpo': grpo_config.enable_grpo,
            'max_sampling_rounds': grpo_config.max_sampling_rounds,
            'success_threshold': grpo_config.success_threshold,
            'architecture_noise_scale': grpo_config.architecture_noise_scale,
            'cost_weight': grpo_config.cost_weight,
            'normalization_strategy': grpo_config.normalization_strategy
        }
    }
    
    try:
        config_dir = os.path.join(args.optimized_path, args.dataset, "configs")
        os.makedirs(config_dir, exist_ok=True)
        
        config_file = os.path.join(config_dir, f"run_config_round_{args.round}.yaml")
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config_to_save, f, default_flow_style=False, indent=2)
        
        print(f"Configuration saved to: {config_file}")
        
    except Exception as e:
        print(f"Warning: Failed to save configuration: {e}")

def main():
    """主函数"""
    args = parse_args()
    
    # 检测GRPO可用性
    grpo_available = detect_grpo_availability()
    if not grpo_available:
        print("警告: GRPO组件不可用，将使用标准MaAS算法")
        print("如需使用GRPO功能，请确保GRPO组件正确安装")
    
    # 创建GRPO配置（即使GRPO不可用也创建，用于参数传递）
    grpo_config = create_grpo_config(args) if grpo_available else None
    
    # 验证配置
    if grpo_config and not validate_configuration(args, grpo_config):
        sys.exit(1)
    
    if args.validate_config:
        print("配置验证完成。")
        if grpo_available:
            print("GRPO组件可用，配置有效。")
        else:
            print("GRPO组件不可用，将使用标准MaAS。")
        return
    
    # 打印配置摘要
    if grpo_available:
        print_configuration_summary(args, grpo_config)
    else:
        print_standard_maas_summary(args)
    
    # 保存配置
    if grpo_available:
        save_run_config(args, grpo_config)
    
    # 获取实验配置
    if args.dataset not in EXPERIMENT_CONFIGS:
        print(f"Error: Unsupported dataset {args.dataset}")
        sys.exit(1)
    
    config = EXPERIMENT_CONFIGS[args.dataset]
    
    # 获取模型配置
    try:
        models_config = ModelsConfig.default()
        opt_llm_config = models_config.get(args.opt_model_name)
        exec_llm_config = models_config.get(args.exec_model_name)
        
        if opt_llm_config is None:
            print(f"Warning: Optimization model '{args.opt_model_name}' not found, using default")
            opt_llm_config = {}
        
        if exec_llm_config is None:
            print(f"Warning: Execution model '{args.exec_model_name}' not found, using default")
            exec_llm_config = {}
            
    except Exception as e:
        print(f"Warning: Error loading model configs: {e}")
        opt_llm_config = {}
        exec_llm_config = {}
    
    # 创建优化器（GRPO或标准MaAS）
    try:
        if grpo_available and grpo_config:
            # 使用GRPO增强优化器
            optimizer = OptimizerGRPO(
                dataset=config.dataset,
                question_type=config.question_type,
                opt_llm_config=opt_llm_config,
                exec_llm_config=exec_llm_config,
                operators=config.operators,
                optimized_path=args.optimized_path,
                sample=args.sample,
                round=args.round,
                batch_size=args.batch_size,
                lr=args.lr,
                is_textgrad=args.is_textgrad,
                grpo_config=grpo_config
            )
            print("GRPO增强优化器创建成功 ✓")
        else:
            # 回退到标准MaAS优化器
            try:
                from maas.ext.maas.scripts.optimizer import Optimizer
                optimizer = Optimizer(
                    dataset=config.dataset,
                    question_type=config.question_type,
                    opt_llm_config=opt_llm_config,
                    exec_llm_config=exec_llm_config,
                    operators=config.operators,
                    optimized_path=args.optimized_path,
                    sample=args.sample,
                    round=args.round,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    is_textgrad=args.is_textgrad
                )
                print("标准MaAS优化器创建成功 ✓")
            except ImportError:
                print("错误: 无法导入标准MaAS优化器")
                sys.exit(1)
        
    except Exception as e:
        print(f"创建优化器时出错: {e}")
        sys.exit(1)
    
    # 运行优化
    try:
        if args.is_test:
            print(f"开始{'GRPO增强' if grpo_available else '标准MaAS'}测试评估...")
            score = optimizer.optimize("Test")
            print(f"测试完成，最终分数: {score}")
        else:
            print(f"开始{'GRPO增强' if grpo_available else '标准MaAS'}训练优化...")
            optimizer.optimize("Graph")
            print("训练优化完成")
            
            # 如果使用GRPO，打印额外统计信息
            if grpo_available and args.save_detailed_logs and hasattr(optimizer, 'get_grpo_statistics'):
                grpo_stats = optimizer.get_grpo_statistics()
                print("\nGRPO训练统计信息:")
                print(f"  架构多样性: {grpo_stats.get('sampling_diversity', 0):.4f}")
                if 'controller_stats' in grpo_stats:
                    ctrl_stats = grpo_stats['controller_stats']
                    print(f"  独特架构数: {ctrl_stats.get('unique_architectures', 0)}")
                    print(f"  总采样数: {ctrl_stats.get('total_samples', 0)}")
        
    except KeyboardInterrupt:
        print("\n用户中断了优化过程")
        sys.exit(1)
    except Exception as e:
        print(f"优化过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()