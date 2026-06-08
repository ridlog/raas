import asyncio
import threading
import time
import torch
import re
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple, Literal

# 尝试导入可选依赖
try:
    from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed
except ImportError:
    # 如果tenacity不可用，创建简单的重试装饰器
    def retry(*args, **kwargs):
        def decorator(func):
            async def wrapper(*func_args, **func_kwargs):
                for attempt in range(20):
                    try:
                        return await func(*func_args, **func_kwargs)
                    except Exception as e:
                        if attempt == 19:  # 最后一次尝试
                            raise e
                        await asyncio.sleep(1)
            return wrapper
        return decorator
    
    def retry_if_exception_type(exception_type):
        return lambda: True
    
    def stop_after_attempt(max_attempts):
        return max_attempts
    
    def wait_fixed(seconds):
        return seconds

try:
    from raas.ext.raas.benchmark.benchmark_grpo import GRPOBenchmark, GRPOConfig
except ImportError:
    # 如果无法导入，尝试相对导入
    try:
        from .benchmark_grpo import GRPOBenchmark, GRPOConfig
    except ImportError:
        # 最后尝试从benchmark-grpo导入
        try:
            import sys
            import os
            from importlib.util import spec_from_file_location, module_from_spec
            current_dir = os.path.dirname(__file__)
            benchmark_grpo_path = os.path.join(current_dir, 'benchmark-grpo.py')
            spec = spec_from_file_location("benchmark_grpo", benchmark_grpo_path)
            benchmark_grpo_module = module_from_spec(spec)
            spec.loader.exec_module(benchmark_grpo_module)
            GRPOBenchmark = benchmark_grpo_module.GRPOBenchmark
            GRPOConfig = benchmark_grpo_module.GRPOConfig
        except:
            # 创建临时基类
            from abc import ABC
            class GRPOBenchmark(ABC):
                def __init__(self, *args, **kwargs):
                    pass
            
            class GRPOConfig:
                def __init__(self):
                    self.enable_grpo = True
                    self.max_sampling_rounds = 6
                    self.success_threshold = 2
                    self.architecture_noise_scale = 0.05
                    self.cost_weight = 3.0

from raas.logs import logger
from raas.utils.sanitize import sanitize

class GSM8KBenchmarkGRPO(GRPOBenchmark):
    """GSM8K数据集的GRPO增强Benchmark"""
    
    def __init__(self, 
                name: str,
                file_path: str,
                log_path: str,
                batch_size: int,
                controller: torch.nn.Module,
                operator_embeddings: List[List[float]],
                optimizer: torch.optim.Optimizer,
                grpo_config: GRPOConfig = None):
        super().__init__(name, file_path, log_path, batch_size, controller, 
                        operator_embeddings, optimizer, grpo_config)
        
        # 重写采样策略的数学等价性检查
        self.sampling_strategy._math_equal = self._gsm8k_math_equal
        self.sampling_strategy._evaluate_correctness = self._gsm8k_evaluate_correctness

    async def _call_workflow(self, graph_workflow, problem: dict):
        """
        调用工作流程，处理GSM8K数据集特定的键映射
        
        Args:
            graph_workflow: 图工作流函数
            problem: 问题数据字典
            
        Returns:
            工作流执行结果
        """
        try:
            # GSM8K数据集键映射：'problem' -> 'question'（如果需要）
            question_text = problem.get('question', problem.get('problem', ''))
            if not question_text:
                logger.warning(f"Missing question/problem in GSM8K data: {list(problem.keys())}")
                question_text = str(problem)
            
            # 调用工作流
            result = await graph_workflow(question_text)
            return result
            
        except Exception as e:
            logger.error(f"GSM8K workflow call failed: {e}")
            # 返回错误结果
            return question_text, f"Workflow error: {e}", problem.get('answer', ''), 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

    def extract_number(self, text: str) -> Optional[float]:
        """从文本中提取最后一个数字"""
        matches = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?|\d+\.\d+", str(text))
        if matches:
            last_number = matches[-1].replace(",", "")
            try:
                return float(last_number)
            except ValueError:
                return None
        else:
            return None

    def calculate_score(self, expected_output: float, prediction: float) -> Tuple[float, float]:
        """计算GSM8K问题的分数"""
        if prediction is None:
            return 0.0, prediction
        return 1.0 if abs(expected_output - prediction) <= 1e-6 else 0.0, prediction

    def _gsm8k_math_equal(self, output: str, expected: str) -> bool:
        """GSM8K特定的数学等价性检查"""
        try:
            output_num = self.extract_number(output)
            expected_num = self.extract_number(expected)
            
            if output_num is None or expected_num is None:
                return False
                
            return abs(output_num - expected_num) <= 1e-6
        except:
            return False

    def _evaluate_correctness(self, output: str, expected: str) -> float:
        """评估输出正确性的抽象方法实现"""
        return self._gsm8k_evaluate_correctness(output, expected)

    def _gsm8k_evaluate_correctness(self, output: str, expected: str) -> float:
        """GSM8K特定的正确性评估"""
        return 1.0 if self._gsm8k_math_equal(output, expected) else 0.0

    @retry(stop=stop_after_attempt(20), wait=wait_fixed(1), retry=retry_if_exception_type(Exception), reraise=True)
    async def _generate_output(self, graph, input_text):
        """生成输出的重试装饰器版本"""
        return await asyncio.wait_for(graph(input_text), timeout=1500)

    async def evaluate_problem(self, problem: dict, graph: Callable):
        """评估单个GSM8K问题"""
        input_text = problem["question"]
        expected_output = self.extract_number(problem["answer"])
        
        # 添加详细的监控打印
        problem_preview = input_text[:80] + "..." if len(input_text) > 80 else input_text
        logger.info(f"🧮 Starting GSM8K problem evaluation: {problem_preview}")
        logger.info(f"🎯 Expected answer: {expected_output}")

        try:
            logger.info(f"🚀 Generating solution for GSM8K problem...")
            generation_start = time.time()
            
            output, cost, logprob = await self._generate_output(graph, input_text)
            
            generation_time = time.time() - generation_start
            logger.info(f"✅ Solution generated in {generation_time:.2f}s, cost: ${cost:.4f}")
            
            if not output:
                logger.warning(f"⚠️ Empty output received for GSM8K problem")
                raise ValueError("output is empty")            

            logger.info(f"📊 Extracting and evaluating numerical answer...")
            predicted_number = self.extract_number(output)
            logger.info(f"📝 Extracted answer: {predicted_number}")
            
            score, extracted_output = self.calculate_score(expected_output, predicted_number)
            
            if score == 1.0:
                logger.info(f"🎉 GSM8K problem solved correctly! Score: {score}")
            else:
                logger.info(f"❌ GSM8K problem failed. Score: {score}")
                logger.info(f"📝 Expected: {expected_output}, Got: {predicted_number}")

            if score == 0:
                self.log_mismatch(input_text, expected_output, output, extracted_output)

            logger.info(f"✨ GSM8K problem evaluation complete: score={score}, cost=${cost:.4f}")
            return input_text, output, expected_output, score, cost, logprob

        except Exception as e:
            logger.error(f"💥 GSM8K problem evaluation failed: {e}")
            logger.info(f"⏭️ Skipping this GSM8K sample")
            return input_text, str(e), expected_output, 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

    async def evaluate_problem_grpo(self, problem: dict, graph: Callable) -> dict:
        """GSM8K问题的GRPO评估（重写父类方法以适配GSM8K格式）"""
        if not self.grpo_config.enable_grpo:
            # 回退到标准评估
            result = await self.evaluate_problem(problem, graph)
            return {
                'problem_id': hash(problem.get('question', '')),
                'sample_idx': 0,
                'input': result[0],
                'output': result[1],
                'expected_answer': result[2],
                'score': result[3],
                'cost': result[4],
                'log_prob': result[5],
                'utility': result[3] - self.grpo_config.cost_weight * result[4],
                'architecture_signature': 'standard'
            }
        
        # 使用GRPO采样策略
        consecutive_success = 0
        samples = []
        problem_question = problem.get('question', '')
        
        for sample_idx in range(self.grpo_config.max_sampling_rounds):
            try:
                # 使用架构级噪声进行采样
                result = await self._sample_with_architecture_noise_gsm8k(
                    problem, graph, sample_idx
                )
                
                samples.append({
                    'problem_id': hash(problem_question),
                    'sample_idx': sample_idx,
                    'input': problem_question,
                    'output': result[0],
                    'expected_answer': result[2],
                    'score': result[3],
                    'cost': result[4],
                    'log_prob': result[5],
                    'utility': result[3] - self.grpo_config.cost_weight * result[4],
                    'architecture_signature': self._get_architecture_signature_gsm8k(result)
                })
                
                # 检查连续成功条件
                if result[3] == 1.0:
                    consecutive_success += 1
                    if consecutive_success >= self.grpo_config.success_threshold:
                        break
                else:
                    consecutive_success = 0
                    
            except Exception as e:
                logger.warning(f"GRPO sampling failed for sample {sample_idx}: {e}")
                # 添加失败样本
                samples.append({
                    'problem_id': hash(problem_question),
                    'sample_idx': sample_idx,
                    'input': problem_question,
                    'output': str(e),
                    'expected_answer': problem.get('answer', ''),
                    'score': 0.0,
                    'cost': 0.0,
                    'log_prob': torch.tensor(0.0, dtype=torch.float32, device=self.device),
                    'utility': 0.0,
                    'architecture_signature': 'error'
                })
        
        # 返回最佳样本
        if samples:
            best_sample = max(samples, key=lambda x: x['utility'])
            return best_sample
        else:
            # 如果所有采样都失败，返回默认值
            return {
                'problem_id': hash(problem_question),
                'sample_idx': 0,
                'input': problem_question,
                'output': 'ERROR: All GRPO samples failed',
                'expected_answer': problem.get('answer', ''),
                'score': 0.0,
                'cost': 0.0,
                'log_prob': torch.tensor(0.0, dtype=torch.float32, device=self.device),
                'utility': 0.0,
                'architecture_signature': 'failed'
            }

    async def _sample_with_architecture_noise_gsm8k(self, problem, graph, sample_idx):
        """GSM8K特定的架构级噪声采样"""
        try:
            # 保存原始forward方法
            original_forward = graph.controller.forward
            
            # 注入噪声到控制器
            def noisy_forward(query, operators_embedding, selection_operator_names, log_path=None):
                # 为每个操作符添加微弱噪声
                noisy_embedding = operators_embedding.clone()
                noise = torch.randn_like(noisy_embedding) * self.grpo_config.architecture_noise_scale
                noisy_embedding += noise
                
                # 调用原始forward，确保兼容性（不返回GRPO信息）
                return original_forward(query, noisy_embedding, selection_operator_names, log_path, 
                                      sample_idx=sample_idx, inject_noise=True, return_grpo_info=False)
            
            # 临时替换forward方法
            graph.controller.forward = noisy_forward
            
            # 执行采样
            output, cost, logprob = await self._generate_output(graph, problem['question'])
            
            if not output:
                raise ValueError("Empty output from noisy sampling")
            
            # 使用GSM8K特定的评估
            expected_number = self.extract_number(problem['answer'])
            predicted_number = self.extract_number(output)
            score, _ = self.calculate_score(expected_number, predicted_number)
            
            return (
                output,  # output
                problem['question'],  # input  
                problem.get('answer', ''),  # expected
                score,      # score
                cost,       # cost
                logprob     # log_prob
            )
        finally:
            # 恢复原始forward方法
            graph.controller.forward = original_forward

    def _get_architecture_signature_gsm8k(self, result) -> str:
        """获取GSM8K特定的架构签名"""
        # 基于log_prob、输出长度和数值特征生成签名
        output_features = {
            'length': len(str(result[0])) if result[0] else 0,
            'log_prob': float(result[5]) if hasattr(result[5], 'item') else float(result[5]),
            'has_calculation': 1 if any(op in str(result[0]) for op in ['+', '-', '*', '/']) else 0,
            'cost': float(result[4])
        }
        
        signature_data = f"{output_features}_{hash(str(result[0]))}"
        return hash(signature_data) % 100000  # 5位数字签名

    def get_result_columns(self) -> List[str]:
        """返回结果列名"""
        return ["question", "prediction", "expected_output", "score", "cost", "logprob"]

    def get_grpo_specific_metrics(self) -> Dict[str, Any]:
        """获取GSM8K特定的GRPO指标"""
        stats = self.training_stats
        
        # 计算数学问题特有的指标
        numerical_accuracy_samples = []
        step_complexity_scores = []
        
        # 这里可以添加更多GSM8K特定的分析
        # 例如：多步推理成功率、计算错误类型分析等
        
        return {
            'dataset_type': 'mathematical_reasoning',
            'avg_group_size': np.mean(stats['group_sizes']) if stats['group_sizes'] else 0,
            'architecture_diversity': np.mean(stats['architecture_diversity_scores']) if stats['architecture_diversity_scores'] else 0,
            'total_math_problems': stats['total_problems'],
            'sampling_efficiency': stats['total_samples'] / max(stats['total_problems'], 1),
            'convergence_rate': len([x for x in stats['convergence_history'] if x > 0.8]) / max(len(stats['convergence_history']), 1)
        }