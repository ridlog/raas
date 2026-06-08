from typing import Dict, Literal
import os

# 导入GRPO增强的benchmark类
try:
    from maas.ext.maas.benchmark.benchmark_grpo import GRPOBenchmark, GRPOConfig
    from maas.ext.maas.benchmark.gsm8k_grpo import GSM8KBenchmarkGRPO
    from maas.ext.maas.benchmark.humaneval_grpo import HumanEvalBenchmarkGRPO
    from maas.ext.maas.benchmark.math_grpo import MATHBenchmarkGRPO
except ImportError:
    # 尝试相对导入
    try:
        from .benchmark.benchmark_grpo import GRPOBenchmark, GRPOConfig
        from .benchmark.gsm8k_grpo import GSM8KBenchmarkGRPO
        from .benchmark.humaneval_grpo import HumanEvalBenchmarkGRPO
        from .benchmark.math_grpo import MATHBenchmarkGRPO
    except ImportError:
        # 如果都失败，导入原始类并创建GRPO包装器
        from maas.ext.maas.benchmark.benchmark import BaseBenchmark
        from maas.ext.maas.benchmark.gsm8k import GSM8KBenchmark
        from maas.ext.maas.benchmark.humaneval import HumanEvalBenchmark
        from maas.ext.maas.benchmark.math import MATHBenchmark
        
        # 创建简单的GRPO包装器
        class GRPOBenchmark(BaseBenchmark):
            def __init__(self, *args, grpo_config=None, **kwargs):
                super().__init__(*args, **kwargs)
                self.grpo_config = grpo_config or {}
        
        class GRPOConfig:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
        
        GSM8KBenchmarkGRPO = GSM8KBenchmark
        HumanEvalBenchmarkGRPO = HumanEvalBenchmark  
        MATHBenchmarkGRPO = MATHBenchmark

DatasetType = Literal["HumanEval", "GSM8K", "MATH"]

class EvaluatorGRPO:
    """GRPO增强的评估器"""
    
    def __init__(self, eval_path: str, batch_size: int, grpo_config: GRPOConfig = None):
        self.eval_path = eval_path
        self.batch_size = batch_size
        self.grpo_config = grpo_config or GRPOConfig(
            enable_grpo=True,
            max_sampling_rounds=6,
            success_threshold=2,
            architecture_noise_scale=0.05
        )
        
        # GRPO增强的数据集配置
        self.dataset_configs: Dict[DatasetType, type] = {
            "GSM8K": GSM8KBenchmarkGRPO,
            "MATH": MATHBenchmarkGRPO,
            "HumanEval": HumanEvalBenchmarkGRPO,
        }

    async def graph_evaluate(
        self, dataset: DatasetType, graph, params: dict, path: str, is_test: bool = False
    ):
        """执行GRPO增强的图评估"""
        if dataset not in self.dataset_configs:
            raise ValueError(f"Unsupported dataset: {dataset}")

        data_path = self._get_data_path(dataset, is_test)
        benchmark_class = self.dataset_configs[dataset]

        # 创建GRPO增强的benchmark实例
        benchmark = benchmark_class(
            name=dataset, 
            file_path=data_path, 
            log_path=path, 
            batch_size=self.batch_size,
            controller=params["controller"],
            operator_embeddings=params["operator_embeddings"],
            optimizer=params["optimizer"],
            grpo_config=self.grpo_config,  # 传入GRPO配置
        )
        
        # 传递成本追踪器
        if "cost_tracker" in params:
            benchmark.set_cost_tracker(params["cost_tracker"])
        
        # 传递权重保存回调（如果存在）
        if hasattr(self, 'save_weights_callback'):
            benchmark.save_weights_callback = self.save_weights_callback
        
        # 配置图工作流
        configured_graph = await self._configure_graph(dataset, graph, params)
        
        # 根据测试/训练模式选择评估样本
        if is_test:
            va_list = None 
        else:
            va_list = None
        
        # 执行GRPO评估
        result = await benchmark.run_evaluation(
            configured_graph, 
            va_list, 
            is_test, 
            params["sample"], 
            params["is_textgrad"]
        )
        
        # 如果是训练模式，输出GRPO统计信息
        if not is_test and hasattr(benchmark, 'get_grpo_training_report'):
            grpo_report = benchmark.get_grpo_training_report()
            print(f"\n{grpo_report}")
            
            # 保存GRPO报告
            report_path = os.path.join(path, f"grpo_training_report_{dataset.lower()}.txt")
            try:
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(grpo_report)
            except Exception as e:
                print(f"Warning: Failed to save GRPO report: {e}")
        
        return result

    async def _configure_graph(self, dataset, graph, params: dict):
        """配置图工作流（GRPO版本）"""
        controller = params.get("controller")
        operator_embeddings = params.get("operator_embeddings")
        llm_config = params.get("execute_llm_config")
        dataset_config = params.get("dataset")
        
        # 如果控制器支持GRPO，启用相关功能
        if hasattr(controller, 'set_grpo_mode'):
            controller.set_grpo_mode(self.grpo_config.enable_grpo)
        
        if hasattr(controller, 'update_noise_scale'):
            controller.update_noise_scale(self.grpo_config.architecture_noise_scale)
        
        configured_graph = graph(
            name=dataset,
            llm_config=llm_config,
            dataset=dataset_config,
            controller=controller,
            operator_embeddings=operator_embeddings,
        )
        return configured_graph

    def _get_data_path(self, dataset: DatasetType, test: bool) -> str:
        """获取数据路径"""
        base_path = f"maas/ext/maas/data/{dataset.lower()}"
        return f"{base_path}_test.jsonl" if test else f"{base_path}_train.jsonl"
    
    def update_grpo_config(self, **config_updates):
        """更新GRPO配置"""
        for key, value in config_updates.items():
            if hasattr(self.grpo_config, key):
                setattr(self.grpo_config, key, value)
    
    def get_grpo_config(self) -> dict:
        """获取当前GRPO配置"""
        return {
            'enable_grpo': getattr(self.grpo_config, 'enable_grpo', True),
            'max_sampling_rounds': getattr(self.grpo_config, 'max_sampling_rounds', 6),
            'success_threshold': getattr(self.grpo_config, 'success_threshold', 2),
            'architecture_noise_scale': getattr(self.grpo_config, 'architecture_noise_scale', 0.05),
            'normalization_strategy': getattr(self.grpo_config, 'normalization_strategy', 'group_mean'),
            'cost_weight': getattr(self.grpo_config, 'cost_weight', 3.0),
            'track_architecture_diversity': getattr(self.grpo_config, 'track_architecture_diversity', True)
        }
    
    def get_recommended_config(self, dataset: DatasetType) -> dict:
        """获取特定数据集的推荐GRPO配置"""
        recommendations = {
            "GSM8K": {
                'max_sampling_rounds': 6,
                'success_threshold': 2,
                'architecture_noise_scale': 0.05,
                'cost_weight': 3.0,
                'normalization_strategy': 'group_mean'
            },
            "MATH": {
                'max_sampling_rounds': 8,  # 数学问题更复杂，允许更多采样
                'success_threshold': 2,
                'architecture_noise_scale': 0.03,  # 较小噪声，保持稳定性
                'cost_weight': 2.0,  # 数学问题成本权重可以较小
                'normalization_strategy': 'group_median'  # 中位数更robust
            },
            "HumanEval": {
                'max_sampling_rounds': 4,  # 代码生成通常更快收敛
                'success_threshold': 2,
                'architecture_noise_scale': 0.08,  # 代码需要更多多样性
                'cost_weight': 4.0,  # 代码生成成本较高
                'normalization_strategy': 'group_mean'
            }
        }
        
        return recommendations.get(dataset, {
            'max_sampling_rounds': 6,
            'success_threshold': 2,
            'architecture_noise_scale': 0.05,
            'cost_weight': 3.0,
            'normalization_strategy': 'group_mean'
        })