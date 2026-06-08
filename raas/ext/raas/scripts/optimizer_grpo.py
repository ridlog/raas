import asyncio
import os
import time
import torch
from typing import List, Literal
from dataclasses import asdict

# 导入原始组件
from raas.ext.raas.scripts.evaluator import DatasetType
from raas.ext.raas.scripts.optimizer_utils.data_utils import DataUtils               
from raas.ext.raas.scripts.optimizer_utils.experience_utils import ExperienceUtils
from raas.ext.raas.scripts.optimizer_utils.evaluation_utils import EvaluationUtils
from raas.ext.raas.scripts.optimizer_utils.graph_utils import GraphUtils           
from raas.logs import logger

# 导入GRPO组件
try:
    from raas.ext.raas.models.utils_grpo import GRPOConfig, GRPOSamplingStrategy, GRPOAdvantageCalculator, GRPOTrainingMonitor
    from raas.ext.raas.models.controller_grpo import ArchitectureDiversityController
    from raas.ext.raas.scripts.evaluator_grpo import EvaluatorGRPO
except ImportError:
    # 如果无法导入GRPO组件，创建替代实现
    from dataclasses import dataclass
    
    @dataclass
    class GRPOConfig:
        enable_grpo: bool = True
        max_sampling_rounds: int = 6
        success_threshold: int = 2
        architecture_noise_scale: float = 0.05
        
    class GRPOSamplingStrategy:
        def __init__(self, config):
            self.config = config
    
    class GRPOAdvantageCalculator:
        def __init__(self, config):
            self.config = config
    
    class GRPOTrainingMonitor:
        def __init__(self, config):
            self.config = config
            
        def generate_training_report(self):
            return "GRPO components not available"
    
    class ArchitectureDiversityController:
        def __init__(self, *args, **kwargs):
            pass
    
    class EvaluatorGRPO:
        def __init__(self, *args, **kwargs):
            pass

try:
    from raas.ext.raas.models.utils import get_sentence_embedding
    from raas.ext.raas.models.controller import MultiLayerController
except ImportError:
    def get_sentence_embedding(sentence, device=None):
        import torch
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        hash_val = hash(sentence) % (2**31)
        torch.manual_seed(hash_val)
        return torch.randn(384, device=device)
    
    class MultiLayerController:
        def __init__(self, *args, **kwargs):
            pass

QuestionType = Literal["math", "code", "qa"]
OptimizerType = Literal["Graph", "Test"]

class OptimizerGRPO:
    """GRPO增强的优化器"""
    
    def __init__(
        self,
        dataset: DatasetType,
        question_type: QuestionType,
        opt_llm_config,
        exec_llm_config,
        operators: List,
        sample: int,
        optimized_path: str = None,
        round: int = 1,
        batch_size: int = 4,
        lr: float = 0.01,
        is_textgrad: bool = False,
        # GRPO特定参数
        grpo_config: GRPOConfig = None,
        enable_grpo: bool = True,
        max_sampling_rounds: int = 8,
        success_threshold: int = 2,
        architecture_noise_scale: float = 0.05,
    ) -> None:
        
        # 基础参数
        self.optimize_llm_config = opt_llm_config
        self.execute_llm_config = exec_llm_config
        self.dataset = dataset
        self.type = question_type
        self.graph = None
        self.operators = operators
        self.root_path = f"{optimized_path}/{self.dataset}" if optimized_path else f"raas/ext/raas/scripts/optimized_grpo/{self.dataset}"
        self.sample = sample
        self.top_scores = []
        self.round = round
        self.batch_size = batch_size
        self.lr = lr
        self.is_textgrad = is_textgrad
        
        # 设备配置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # GRPO配置
        if grpo_config is None:
            self.grpo_config = GRPOConfig(
                enable_grpo=enable_grpo,
                max_sampling_rounds=max_sampling_rounds,
                success_threshold=success_threshold,
                architecture_noise_scale=architecture_noise_scale
            )
        else:
            self.grpo_config = grpo_config
        
        # 初始化GRPO组件
        self.grpo_sampling_strategy = GRPOSamplingStrategy(self.grpo_config)
        self.grpo_advantage_calculator = GRPOAdvantageCalculator(self.grpo_config)
        self.grpo_training_monitor = GRPOTrainingMonitor(self.grpo_config)
        
        # 初始化控制器（GRPO增强版本）
        try:
            self.controller = ArchitectureDiversityController(
                device=self.device,
                grpo_config=asdict(self.grpo_config)
            ).to(self.device)
        except:
            # 如果GRPO控制器不可用，回退到标准控制器
            self.controller = MultiLayerController(device=self.device).to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(self.controller.parameters(), lr=self.lr)
        
        # 工具类（保持与原版兼容）
        self.graph_utils = GraphUtils(self.root_path)
        self.data_utils = DataUtils(self.root_path)
        self.experience_utils = ExperienceUtils(self.root_path)
        self.evaluation_utils = EvaluationUtils(self.root_path)
        
        # GRPO评估器
        try:
            self.grpo_evaluator = EvaluatorGRPO(
                eval_path=self.root_path,
                batch_size=self.batch_size,
                grpo_config=self.grpo_config
            )
        except:
            self.grpo_evaluator = None
        
        logger.info(f"Initialized GRPO Optimizer for {self.dataset} with config: {asdict(self.grpo_config)}")

    def optimize(self, mode: OptimizerType = "Graph"):
        """执行GRPO优化"""
        if mode == "Test":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                score = loop.run_until_complete(self.test())
                logger.info(f"GRPO Test completed with score: {score}")
                return score
            finally:
                loop.close()

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        retry_count = 0
        max_retries = 1
        round = 1
        
        logger.info(f"🏁 Starting GRPO optimization...")
        logger.info(f"📊 Configuration: dataset={self.dataset}, samples={self.sample}, batch_size={self.batch_size}")
        logger.info(f"🔧 Device: {self.device}, GRPO enabled: {self.grpo_config.enable_grpo if self.grpo_config else False}")
        logger.info(f"⚙️ GRPO params: max_rounds={self.grpo_config.max_sampling_rounds if self.grpo_config else 'N/A'}, "
                   f"cost_weight={self.grpo_config.cost_weight if self.grpo_config else 'N/A'}")
        
        # 显示优化器信息
        if hasattr(self.optimizer, 'param_groups') and self.optimizer.param_groups:
            lr = self.optimizer.param_groups[0].get('lr', 'unknown')
            optimizer_name = type(self.optimizer).__name__
            logger.info(f"🎯 Optimizer: {optimizer_name}, Learning Rate: {lr}")
        
        # 显示模型参数统计
        total_params = sum(p.numel() for p in self.controller.parameters() if p.requires_grad)
        logger.info(f"🧠 Model: {total_params:,} trainable parameters")
        
        start_time = time.time()

        while retry_count < max_retries:
            try:
                logger.info(f"🔄 Attempt {retry_count + 1}/{max_retries}: Starting graph optimization...")
                optimization_start = time.time()
                
                score = loop.run_until_complete(self._optimize_graph_grpo())
                
                optimization_time = time.time() - optimization_start
                
                if score is not None:
                    total_time = time.time() - start_time
                    logger.info(f"✅ GRPO optimization completed successfully!")
                    logger.info(f"📈 Final Score: {score:.4f}")
                    logger.info(f"⏱️ Optimization Time: {optimization_time:.2f}s, Total Time: {total_time:.2f}s")
                    
                    # 生成GRPO训练报告
                    grpo_report = self.grpo_training_monitor.generate_training_report()
                    logger.info(f"\n📋 GRPO Training Report:\n{grpo_report}")
                    
                    # 保存GRPO报告
                    self._save_grpo_report(grpo_report, round)
                    
                    # 保存GRPO控制器权重
                    directory = f"{self.root_path}/train/round_{round}"
                    self.save_grpo_controller(directory)
                    
                    break
                else:
                    retry_count += 1
                    logger.warning(f"⚠️ GRPO optimization failed (score=None), retry {retry_count}/{max_retries}")
                    
            except Exception as e:
                retry_count += 1
                optimization_time = time.time() - optimization_start if 'optimization_start' in locals() else 0
                logger.error(f"💥 GRPO optimization error (attempt {retry_count}/{max_retries}): {e}")
                logger.error(f"⏱️ Failed after {optimization_time:.2f}s")
                
                # 打印更详细的错误信息用于调试
                import traceback
                logger.debug(f"🐛 Full traceback:\n{traceback.format_exc()}")
                
            if retry_count >= max_retries:
                total_time = time.time() - start_time
                logger.error(f"❌ GRPO optimization failed after all retries ({total_time:.2f}s total)")
                return None

        logger.info(f"GRPO Score for round {round}: {score}")
        
        # 显示权重文件位置总结
        self.show_weight_files_summary()
        
        round += 1
        
        time.sleep(5)

    async def _optimize_graph_grpo(self):
        """GRPO增强的图优化"""
        logger.info(f"🎯 Initializing GRPO graph optimization...")
        
        graph_path = f"{self.root_path}/train"
        logger.info(f"📁 Loading data from: {graph_path}")
        data = self.data_utils.load_results(graph_path)
        logger.info(f"📊 Loaded {len(data) if data else 0} training samples")

        # 加载操作符描述和嵌入 - 确保设备一致性
        logger.info(f"🔧 Loading operator descriptions and embeddings...")
        operator_descriptions = self.graph_utils.load_operators_description_raas(self.operators) 
        logger.info(f"📝 Found {len(operator_descriptions)} operators: {[desc[:30]+'...' if len(desc) > 30 else desc for desc in operator_descriptions[:3]]}...")
        
        # 创建设备感知的嵌入
        embeddings_list = []
        for i, op_desc in enumerate(operator_descriptions):
            try:
                if hasattr(self, 'controller') and hasattr(self.controller, 'sentence_encoder'):
                    # 使用控制器的句子编码器确保设备一致性
                    embedding = self.controller.sentence_encoder.encode(op_desc)
                else:
                    # 使用全局函数的设备感知版本
                    embedding = get_sentence_embedding(op_desc, device=self.device)
                embeddings_list.append(embedding)
                if i < 3:  # 只打印前3个用于调试
                    logger.info(f"✓ Operator {i}: embedding shape {embedding.shape}, device {embedding.device}")
            except Exception as e:
                logger.warning(f"⚠ Failed to encode operator {i} '{op_desc[:50]}...': {e}")
                # 创建fallback嵌入
                fallback_embedding = torch.randn(384, device=self.device)
                embeddings_list.append(fallback_embedding)
        
        precomputed_operator_embeddings = torch.stack(embeddings_list).to(self.device)
        logger.info(f"🎯 Precomputed embeddings shape: {precomputed_operator_embeddings.shape}, device: {precomputed_operator_embeddings.device}")
        
        # 确保控制器和嵌入在同一设备
        logger.info(f"🚀 Moving controller to device: {self.device}")
        self.controller = self.controller.to(self.device)
        precomputed_operator_embeddings = precomputed_operator_embeddings.to(self.device)
        logger.info(f"✓ Controller device: {next(self.controller.parameters()).device if hasattr(self.controller, 'parameters') else 'N/A'}")
        logger.info(f"✓ Embeddings device: {precomputed_operator_embeddings.device}")
        
        directory = self.graph_utils.create_round_directory(graph_path, self.round)
        logger.info(f"📂 GRPO training directory: {directory}")

        # 加载图
        logger.info(f"🕸️ Loading computation graph...")
        self.graph = self.graph_utils.load_graph_raas(graph_path)
        logger.info(f"✓ Graph loaded successfully")

        # 创建权重保存回调函数
        def save_batch_weights(suffix: str):
            """批次权重保存回调函数"""
            batch_directory = f"{self.root_path}/train/batch_checkpoints"
            os.makedirs(batch_directory, exist_ok=True)
            
            # 保存控制器权重
            controller_path = os.path.join(batch_directory, f"{self.dataset}_controller_grpo_{suffix}_sample{self.sample}.pth")
            torch.save(self.controller.state_dict(), controller_path)
            
            # 保存优化器状态
            optimizer_path = os.path.join(batch_directory, f"{self.dataset}_optimizer_grpo_{suffix}_sample{self.sample}.pth")
            torch.save(self.optimizer.state_dict(), optimizer_path)
            
            logger.info(f"💾 Batch weights saved: {controller_path}")
            logger.info(f"🔧 Batch optimizer saved: {optimizer_path}")

        # 准备GRPO参数
        logger.info(f"⚙️ Preparing GRPO parameters...")
        params = {
            "operator_embeddings": precomputed_operator_embeddings,
            "controller": self.controller,
            "execute_llm_config": self.execute_llm_config, 
            "dataset": self.dataset, 
            "optimizer": self.optimizer,
            "sample": self.sample,
            "is_textgrad": self.is_textgrad,
            "grpo_config": self.grpo_config,  # 添加GRPO配置
            "cost_tracker": {"total_tokens": 0, "total_cost": 0.0}  # 添加成本追踪
        }
        logger.info(f"✓ Parameters prepared: {list(params.keys())}")

        # 为GRPO评估器设置权重保存回调
        if self.grpo_evaluator:
            self.grpo_evaluator.save_weights_callback = save_batch_weights

        # 执行GRPO评估
        if self.grpo_evaluator:
            logger.info(f"🎯 Starting GRPO evaluation with {self.sample} samples...")
            eval_start_time = time.time()
            
            avg_score = await self.grpo_evaluator.graph_evaluate(
                self.dataset, self.graph, params, directory, is_test=False
            )
            
            eval_time = time.time() - eval_start_time
            
            # 提取成本追踪信息
            total_tokens = params["cost_tracker"].get("total_tokens", 0)
            total_cost = params["cost_tracker"].get("total_cost", 0.0)
            avg_cost = total_cost / len(self.graph) if len(self.graph) > 0 else 0.0
            
            logger.info(f"📊 GRPO evaluation completed in {eval_time:.2f}s")
            logger.info(f"📈 Average score: {avg_score:.4f}")
            logger.info(f"💰 Training costs: Tokens={total_tokens}, TotalCost=${total_cost:.4f}, AvgCost=${avg_cost:.4f}")
        else:
            logger.error("❌ GRPO evaluator is required but not initialized. Please check GRPO configuration.")
            raise RuntimeError("GRPO evaluator is required but not initialized. Please check GRPO configuration.")

        # 更新GRPO训练监控
        if hasattr(self.controller, 'get_grpo_statistics'):
            grpo_stats = self.controller.get_grpo_statistics()
            diversity_score = grpo_stats.get('diversity_score', 0.0)
            
            # 模拟采样统计（实际应该从评估过程中获取）
            sampling_stats = {
                'total_samples': grpo_stats.get('total_samples', 0),
                'total_problems': self.batch_size,
                'unique_architectures': grpo_stats.get('unique_architectures', 0)
            }
            
            self.grpo_training_monitor.update_training_metrics(
                epoch=self.round,
                loss=0.0,  # 损失应该从训练过程中获取
                diversity_score=diversity_score,
                avg_score=avg_score,
                sampling_stats=sampling_stats
            )

        return avg_score

    async def test(self):
        """GRPO测试模式"""
        data = []
        graph_path = f"{self.root_path}/test"
        
        json_file_path = self.data_utils.get_results_file_path(graph_path)
        data = self.data_utils.load_results(graph_path)

        # 加载操作符描述和嵌入
        operator_descriptions = self.graph_utils.load_operators_description_raas(self.operators) 
        precomputed_operator_embeddings = torch.stack([
            get_sentence_embedding(op_desc) for op_desc in operator_descriptions
        ]).to(self.device)

        self.graph = self.graph_utils.load_graph_raas(graph_path)
        directory = self.graph_utils.create_round_directory(graph_path, self.round)

        # 加载训练好的控制器
        pth_path = f"{self.root_path}/train"
        pth_directory = self.graph_utils.create_round_directory(pth_path, self.round)
        controller_path = os.path.join(pth_directory, f"{self.dataset}_controller_grpo_sample{self.sample}.pth")
        
        if os.path.exists(controller_path):
            self.controller.load_state_dict(torch.load(controller_path, map_location=self.device))
            logger.info(f"Loaded GRPO controller from {controller_path}")
        else:
            # 尝试加载标准控制器
            standard_controller_path = os.path.join(pth_directory, f"{self.dataset}_controller_sample{self.sample}.pth")
            if os.path.exists(standard_controller_path):
                self.controller.load_state_dict(torch.load(standard_controller_path, map_location=self.device))
                logger.info(f"Loaded standard controller from {standard_controller_path}")
            else:
                logger.warning("No trained controller found, using random initialization")

        params = {
            "operator_embeddings": precomputed_operator_embeddings,
            "controller": self.controller,
            "execute_llm_config": self.execute_llm_config,  
            "dataset": self.dataset,                        
            "optimizer": self.optimizer,
            "sample": self.sample,
            "is_textgrad": False,
            "grpo_config": self.grpo_config
        }

        # 初始化成本追踪
        test_start_time = time.time()
        total_tokens = 0
        total_cost = 0.0
        
        # 执行GRPO测试评估
        if self.grpo_evaluator:
            # 传递成本追踪参数
            params["cost_tracker"] = {"total_tokens": 0, "total_cost": 0.0}
            
            score = await self.grpo_evaluator.graph_evaluate(
                self.dataset, self.graph, params, directory, is_test=True
            )
            
            # 提取成本信息
            if "cost_tracker" in params:
                total_tokens = params["cost_tracker"].get("total_tokens", 0)
                total_cost = params["cost_tracker"].get("total_cost", 0.0)
        else:
            raise RuntimeError("GRPO evaluator is required but not initialized. Please check GRPO configuration.")

        # 计算平均成本
        test_time = time.time() - test_start_time
        # 使用测试数据长度计算平均成本
        test_data_size = len(data) if data else 1
        avg_cost = total_cost / test_data_size
        
        logger.info(f"📊 Test Results: Score={score:.4f}, Tokens={total_tokens}, Cost=${total_cost:.4f}, AvgCost=${avg_cost:.4f}, Time={test_time:.2f}s")
        logger.info(f"📈 Test samples processed: {test_data_size}")

        # 保存测试结果（包含完整的成本信息）
        new_data = self.data_utils.create_result_data(self.round, score, avg_cost, total_cost, total_tokens)
        data.append(new_data)
        self.data_utils.save_results(json_file_path, data)

        return score

    def _save_grpo_report(self, report: str, round: int):
        """保存GRPO训练报告"""
        try:
            report_dir = os.path.join(self.root_path, "train", f"round_{round}")
            os.makedirs(report_dir, exist_ok=True)
            
            report_path = os.path.join(report_dir, "grpo_training_report.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report)
                
            logger.info(f"GRPO training report saved to {report_path}")
            
        except Exception as e:
            logger.warning(f"Failed to save GRPO report: {e}")

    def update_grpo_config(self, **config_updates):
        """更新GRPO配置"""
        for key, value in config_updates.items():
            if hasattr(self.grpo_config, key):
                setattr(self.grpo_config, key, value)
        
        # 更新控制器配置
        if hasattr(self.controller, 'update_noise_scale') and 'architecture_noise_scale' in config_updates:
            self.controller.update_noise_scale(config_updates['architecture_noise_scale'])
        
        if hasattr(self.controller, 'set_grpo_mode') and 'enable_grpo' in config_updates:
            self.controller.set_grpo_mode(config_updates['enable_grpo'])
        
        logger.info(f"Updated GRPO config: {config_updates}")

    def get_grpo_statistics(self) -> dict:
        """获取GRPO统计信息"""
        stats = {
            'grpo_config': asdict(self.grpo_config),
            'sampling_diversity': self.grpo_sampling_strategy.get_diversity_score(),
            'advantage_stats': self.grpo_advantage_calculator.get_calculation_statistics(),
        }
        
        # 添加控制器统计
        if hasattr(self.controller, 'get_grpo_statistics'):
            stats['controller_stats'] = self.controller.get_grpo_statistics()
        
        return stats

    def save_grpo_controller(self, directory: str):
        """保存GRPO控制器权重和相关信息"""
        try:
            # 确保目录存在
            os.makedirs(directory, exist_ok=True)
            
            # 保存控制器权重
            controller_path = os.path.join(directory, f"{self.dataset}_controller_grpo_sample{self.sample}.pth")
            torch.save(self.controller.state_dict(), controller_path)
            
            # 保存详细的权重统计信息
            weight_stats = {}
            total_params = 0
            for name, param in self.controller.named_parameters():
                if param.requires_grad:
                    weight_stats[name] = {
                        'shape': list(param.shape),
                        'mean': param.data.mean().item(),
                        'std': param.data.std().item(),
                        'min': param.data.min().item(),
                        'max': param.data.max().item(),
                        'norm': param.data.norm().item(),
                        'num_params': param.numel()
                    }
                    total_params += param.numel()
            
            weight_stats['total_parameters'] = total_params
            
            # 保存权重统计到JSON文件
            stats_path = os.path.join(directory, f"{self.dataset}_controller_grpo_stats.json")
            import json
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(weight_stats, f, indent=2, ensure_ascii=False)
            
            # 保存优化器状态
            optimizer_path = os.path.join(directory, f"{self.dataset}_optimizer_grpo_sample{self.sample}.pth")
            torch.save(self.optimizer.state_dict(), optimizer_path)
            
            logger.info(f"💾 GRPO controller weights saved to: {controller_path}")
            logger.info(f"📊 Weight statistics saved to: {stats_path}")
            logger.info(f"🔧 Optimizer state saved to: {optimizer_path}")
            logger.info(f"📈 Total trainable parameters: {total_params:,}")
            
            # 显示关键层的权重信息
            key_layers = ['action_network', 'operator_network', 'sentence_encoder']
            for layer_name in key_layers:
                layer_stats = {k: v for k, v in weight_stats.items() if layer_name in k}
                if layer_stats:
                    layer_params = sum(s['num_params'] for s in layer_stats.values())
                    avg_norm = sum(s['norm'] for s in layer_stats.values()) / len(layer_stats)
                    logger.info(f"  🎯 {layer_name}: {layer_params:,} params, avg_norm: {avg_norm:.6f}")
            
        except Exception as e:
            logger.error(f"❌ Failed to save GRPO controller: {e}")
            import traceback
            logger.debug(f"🐛 Save error traceback:\n{traceback.format_exc()}")
    
    def show_weight_files_summary(self):
        """显示权重文件位置总结"""
        logger.info(f"\n📁 Weight Files Summary:")
        logger.info(f"🗂️  Base Directory: {self.root_path}")
        
        # 查找所有保存的权重文件
        train_dir = f"{self.root_path}/train"
        if os.path.exists(train_dir):
            for root, dirs, files in os.walk(train_dir):
                weight_files = [f for f in files if f.endswith('.pth')]
                json_files = [f for f in files if f.endswith('.json') and 'stats' in f]
                
                if weight_files or json_files:
                    rel_path = os.path.relpath(root, self.root_path)
                    logger.info(f"  📂 {rel_path}:")
                    
                    for weight_file in weight_files:
                        file_path = os.path.join(root, weight_file)
                        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                        logger.info(f"    💾 {weight_file} ({file_size:.2f} MB)")
                    
                    for json_file in json_files:
                        logger.info(f"    📊 {json_file}")
        
        logger.info(f"📍 Latest weights will be saved in: {self.root_path}/train/round_1/")

    def load_grpo_controller(self, directory: str):
        """加载GRPO控制器"""
        try:
            controller_path = os.path.join(directory, f"{self.dataset}_controller_grpo_sample{self.sample}.pth")
            if os.path.exists(controller_path):
                self.controller.load_state_dict(torch.load(controller_path, map_location=self.device))
                logger.info(f"GRPO controller loaded from {controller_path}")
                return True
            else:
                logger.warning(f"GRPO controller file not found: {controller_path}")
                return False
        except Exception as e:
            logger.error(f"Failed to load GRPO controller: {e}")
            return False