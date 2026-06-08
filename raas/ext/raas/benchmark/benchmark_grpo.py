from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, List, Tuple, Dict
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import numpy as np
import asyncio
import json
import os
import pandas as pd
import torch
import time
from tqdm.asyncio import tqdm_asyncio
from raas.configs.models_config import ModelsConfig
from raas.provider.llm_provider_registry import create_llm_instance
from raas.logs import logger
from raas.utils.common import write_json_file

# 尝试导入可选依赖
try:
    from pydantic import BaseModel, Field
except ImportError:
    # 如果pydantic不可用，创建简单的替代类
    class BaseModel:
        pass
    def Field(default=None, description=""):
        return default

try:
    import aiofiles
except ImportError:
    # 如果aiofiles不可用，使用标准文件操作
    aiofiles = None

try:
    from raas.ext.raas.scripts.utils import extract_random_prompt, update_prompt_in_file
    from raas.ext.raas.scripts.textgrad.textual_gradient import TEXT_GRAD_PROMPT
except ImportError:
    # 提供默认值以防导入失败
    def extract_random_prompt(*args, **kwargs):
        return ""
    TEXT_GRAD_PROMPT = "{extracted_prompts}\n{current_prompt}"

@dataclass
class GRPOConfig:
    """GRPO配置类"""
    enable_grpo: bool = True
    max_sampling_rounds: int = 6
    success_threshold: int = 2
    architecture_noise_scale: float = 0.05
    normalization_strategy: str = 'group_mean'
    cost_weight: float = 3.0
    min_group_size: int = 2
    track_architecture_diversity: bool = True

class TextGrad(BaseModel):
    prompt: str = Field(default="", description="prompt")

class ProblemLevelSamplingStrategy:
    """问题级自适应采样策略"""
    
    def __init__(self, max_rounds=6, success_threshold=2, noise_scale=0.05):
        self.max_rounds = max_rounds
        self.success_threshold = success_threshold
        self.noise_scale = noise_scale
        self.cost_tracker = None  # 将在运行时设置
        
    async def adaptive_sample_problem(self, problem: dict, graph_workflow, benchmark) -> List[dict]:
        """对单个问题进行自适应采样"""
        consecutive_success = 0
        samples = []
        problem_question = problem.get('prompt', problem.get('question', ''))
        
        logger.info(f"🎲 Starting GRPO sampling for problem (max_rounds={self.max_rounds})")
        
        for sample_idx in range(self.max_rounds):
            logger.info(f"  🔄 Sample {sample_idx + 1}/{self.max_rounds} (consecutive_success={consecutive_success})")
            
            sample_start_time = time.time()
            # 使用架构级噪声进行采样
            result = await self._sample_with_architecture_noise(
                problem, graph_workflow, sample_idx, benchmark
            )
            sample_time = time.time() - sample_start_time
            
            # 确保数值类型正确
            try:
                score = float(result[3]) if result[3] is not None else 0.0
                cost = float(result[4]) if result[4] is not None else 0.0
                log_prob = result[5] if result[5] is not None else 0.0
            except (ValueError, TypeError) as e:
                logger.warning(f"    ⚠️ Failed to convert result values: score={result[3]}, cost={result[4]}, error={e}")
                score, cost, log_prob = 0.0, 0.0, 0.0
            
            logger.info(f"    ✅ Sample {sample_idx + 1} completed in {sample_time:.2f}s: score={score}, cost=${cost:.4f}")
            
            samples.append({
                'problem_id': hash(problem_question),
                'sample_idx': sample_idx,
                'input': problem_question,
                'output': result[0],
                'expected_answer': problem.get('answer', ''),
                'score': score,  # 准确率 (0 or 1)
                'cost': cost,   # API调用成本
                'log_prob': log_prob,  # 策略log概率
                'utility': score - 3 * cost,  # 综合效用
                'architecture_signature': self._get_architecture_signature(result)
            })
            
            # 更新成本追踪器
            if self.cost_tracker is not None:
                self.cost_tracker["total_cost"] += cost  # 累积成本
                # 估算token使用量（基于成本）
                estimated_tokens = max(1, int(cost * 50000))  # 假设$0.00002/token
                self.cost_tracker["total_tokens"] += estimated_tokens
                logger.info(f"    💰 Cost tracking: total_cost=${self.cost_tracker['total_cost']:.4f}, tokens={self.cost_tracker['total_tokens']}")
            
            # 检查连续成功条件
            if score == 1.0:  # score == 1.0 (完全正确)
                consecutive_success += 1
                logger.info(f"    🎯 Success! Consecutive successes: {consecutive_success}/{self.success_threshold}")
                if consecutive_success >= self.success_threshold:
                    logger.info(f"    🏆 Reached success threshold! Stopping early with {len(samples)} samples")
                    break
            else:
                consecutive_success = 0  # 失败重新计数
                logger.info(f"    💔 Failed. Resetting consecutive success counter")
        
        logger.info(f"🎲 GRPO sampling completed: {len(samples)} samples generated, {sum(s['score'] for s in samples)} successes")
        return samples
    
    async def _sample_with_architecture_noise(self, problem, graph_workflow, sample_idx, benchmark):
        """在架构级添加噪声进行采样"""
        try:
            # 保存原始forward方法
            original_forward = graph_workflow.controller.forward
            
            # 注入噪声到控制器
            def noisy_forward(query, operators_embedding, selection_operator_names, log_path=None):
                # 为每个操作符添加微弱噪声
                noisy_embedding = operators_embedding.clone()
                noise = torch.randn_like(noisy_embedding) * self.noise_scale
                noisy_embedding += noise
                
                # 调用原始forward，确保兼容性（不返回GRPO信息）
                if hasattr(original_forward, '__code__') and 'return_grpo_info' in original_forward.__code__.co_varnames:
                    return original_forward(query, noisy_embedding, selection_operator_names, log_path, 
                                          sample_idx=sample_idx, inject_noise=True, return_grpo_info=False)
                else:
                    # 兼容原始控制器
                    return original_forward(query, noisy_embedding, selection_operator_names, log_path)
            
            # 临时替换forward方法
            graph_workflow.controller.forward = noisy_forward
            
            # 执行采样（让子类决定如何调用工作流）
            result = await benchmark._call_workflow(graph_workflow, problem)
            
            # 评估结果
            score = benchmark._evaluate_correctness(result[0], problem.get('answer', ''))
            
            return (
                result[0],  # output
                problem.get('prompt', problem.get('question', '')),  # input  
                problem.get('answer', ''),  # expected
                score,      # score
                result[1],  # cost
                result[2]   # log_prob
            )
        finally:
            # 恢复原始forward方法
            graph_workflow.controller.forward = original_forward
    
    def _evaluate_correctness(self, output: str, expected: str) -> float:
        """评估输出正确性"""
        # 这里需要根据具体数据集实现评估逻辑
        # 例如对于数学问题，可能需要数值比较或符号匹配
        return 1.0 if self._math_equal(output, expected) else 0.0
    
    def _math_equal(self, output: str, expected: str) -> bool:
        """数学等价性检查（简化版本）"""
        # 简化实现，具体数据集子类需要重写
        return str(output).strip() == str(expected).strip()
    
    def _get_architecture_signature(self, result) -> str:
        """获取架构签名用于多样性跟踪"""
        # 基于log_prob和其他特征生成架构签名
        signature_data = f"{result[2]}_{hash(str(result))}"
        return hashlib.md5(signature_data.encode()).hexdigest()[:8]

class ProblemBasedGRPOCalculator:
    """问题级GRPO相对优势计算器"""
    
    def __init__(self, cost_weight: float = 3.0, normalization_strategy: str = 'group_mean', device=None):
        self.cost_weight = cost_weight
        self.normalization_strategy = normalization_strategy
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def calculate_relative_advantages(self, problem_groups: Dict[str, List[dict]]) -> Dict[str, List[float]]:
        """计算问题组内的相对优势"""
        advantages = {}
        
        for problem_id, samples in problem_groups.items():
            if len(samples) < 2:
                # 单个样本无法计算相对优势，使用绝对奖励
                advantages[problem_id] = [s['utility'] for s in samples]
                continue
            
            utilities = np.array([s['utility'] for s in samples])
            
            if self.normalization_strategy == 'group_mean':
                group_baseline = np.mean(utilities)
                relative_advantages = utilities - group_baseline
            elif self.normalization_strategy == 'group_median':
                group_baseline = np.median(utilities)
                relative_advantages = utilities - group_baseline
            else:  # 'min_max'
                min_util = np.min(utilities)
                max_util = np.max(utilities)
                if max_util > min_util:
                    relative_advantages = (utilities - min_util) / (max_util - min_util) - 0.5
                else:
                    relative_advantages = np.zeros_like(utilities)
            
            advantages[problem_id] = relative_advantages.tolist()
        
        return advantages
    
    def calculate_grpo_loss(self, problem_groups: Dict[str, List[dict]], 
                           advantages: Dict[str, List[float]]) -> torch.Tensor:
        """计算GRPO损失"""
        device = self.device
        
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        total_samples = 0
        
        for problem_id, samples in problem_groups.items():
            if problem_id not in advantages:
                continue
                
            advs = advantages[problem_id]
            for i, sample in enumerate(samples):
                if i < len(advs):
                    log_prob = sample['log_prob']
                    if isinstance(log_prob, (int, float)):
                        log_prob = torch.tensor(float(log_prob), device=device, requires_grad=True)
                    elif isinstance(log_prob, torch.Tensor):
                        log_prob = log_prob.to(device)
                        if not log_prob.requires_grad:
                            log_prob = log_prob.clone().requires_grad_(True)
                    
                    # GRPO损失：-log_prob * advantage
                    advantage_tensor = torch.tensor(advs[i], device=device)
                    sample_loss = -log_prob * advantage_tensor
                    total_loss = total_loss + sample_loss  # 避免in-place操作
                    total_samples += 1
        
        return total_loss / max(total_samples, 1)

class GRPOBenchmark(ABC):
    """GRPO增强的基础Benchmark类"""
    
    def __init__(
        self,
        name: str,
        file_path: str,
        log_path: str,
        batch_size: int,
        controller: torch.nn.Module,
        operator_embeddings,
        optimizer: torch.optim.Optimizer,
        grpo_config: GRPOConfig = None,
    ) -> None:
        self.name = name
        self.file_path = file_path
        self.log_path = log_path
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.controller = controller.to(self.device)
        self.operator_embeddings = operator_embeddings.to(self.device)
        self.optimizer = optimizer
        self.grpo_config = grpo_config or GRPOConfig()
        
        # 初始化GRPO组件
        self.sampling_strategy = ProblemLevelSamplingStrategy(
            max_rounds=self.grpo_config.max_sampling_rounds,
            success_threshold=self.grpo_config.success_threshold,
            noise_scale=self.grpo_config.architecture_noise_scale
        )
        self.grpo_calculator = ProblemBasedGRPOCalculator(
            cost_weight=self.grpo_config.cost_weight,
            normalization_strategy=self.grpo_config.normalization_strategy,
            device=self.device
        )
        
        # 统计信息
        self.training_stats = {
            'total_problems': 0,
            'total_samples': 0,
            'architecture_diversity_scores': [],
            'group_sizes': [],
            'convergence_history': []
        }
        
        # 成本追踪器（将在运行时设置）
        self.cost_tracker = None
        
        # 权重保存回调（将在运行时设置）
        self.save_weights_callback = None

    def set_cost_tracker(self, cost_tracker):
        """设置成本追踪器并传递给采样策略"""
        self.cost_tracker = cost_tracker
        self.sampling_strategy.cost_tracker = cost_tracker

    PASS = "PASS"
    FAIL = "FAIL"

    @abstractmethod
    async def _call_workflow(self, graph_workflow, problem: dict):
        """
        调用工作流程的抽象方法，由子类实现具体的参数传递
        
        Args:
            graph_workflow: 图工作流函数
            problem: 问题数据字典
            
        Returns:
            工作流执行结果
        """
        pass

    @abstractmethod
    def _evaluate_correctness(self, output: str, expected: str) -> float:
        """
        评估输出正确性的抽象方法，由子类实现
        
        Args:
            output: 模型输出
            expected: 期望输出
            
        Returns:
            正确性分数 (0.0 - 1.0)
        """
        pass

    async def load_data(self, specific_indices: List[int] = None) -> List[dict]:
        data = []
        
        # 使用标准文件操作替代aiofiles（如果不可用）
        if aiofiles:
            async with aiofiles.open(self.file_path, mode="r", encoding="utf-8") as file:
                async for line in file:
                    try:
                        data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        else:
            # 同步文件读取的异步包装
            with open(self.file_path, mode="r", encoding="utf-8") as file:
                for line in file:
                    try:
                        data.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue
        
        if specific_indices is not None:
            filtered_data = [data[i] for i in specific_indices if i < len(data)]
            return filtered_data
        return data

    def save_results_to_csv(self, results: List[Tuple[Any, ...]], columns: List[str]):
        df = pd.DataFrame(results, columns=columns)
        avg_score = df["score"].mean()
        if "cost" in df.columns:
            df = df.drop(columns=["cost"])
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"grpo_{avg_score:.5f}_{current_time}.csv"
        output_file = os.path.join(self.log_path, filename)
        df.to_csv(output_file, index=False)
        logger.info(f"GRPO results saved to {output_file}")
        return avg_score

    def log_mismatch(
        self,
        problem: str,
        expected_output: Any,
        prediction: str,
        extracted_output: Any,
        extract_answer_code: str = "None",
    ):
        log_data = {
            "question": problem,
            "right_answer": expected_output,
            "model_output": prediction,
            "extracted_output": extracted_output,
            "extract_answer_code": extract_answer_code,
        }
        log_file = Path(self.log_path) / "grpo_log.json"
        if log_file.exists():
            with log_file.open("r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        else:
            data = []
        data.append(log_data)
        write_json_file(log_file, data, encoding="utf-8", indent=4)

    @abstractmethod
    async def evaluate_problem(self, problem: dict, graph: Callable) -> Tuple[Any, ...]:
        pass

    @abstractmethod
    def calculate_score(self, expected_output: Any, prediction: Any) -> Tuple[float, Any]:
        pass

    @abstractmethod
    def get_result_columns(self) -> List[str]:
        pass

    def calculate_architecture_diversity(self, problem_groups: Dict[str, List[dict]]) -> float:
        """计算架构多样性分数"""
        if not self.grpo_config.track_architecture_diversity:
            return 0.0
        
        all_signatures = []
        for samples in problem_groups.values():
            signatures = [s.get('architecture_signature', '') for s in samples]
            all_signatures.extend(signatures)
        
        if not all_signatures:
            return 0.0
        
        unique_signatures = len(set(all_signatures))
        total_signatures = len(all_signatures)
        
        return unique_signatures / total_signatures if total_signatures > 0 else 0.0

    async def evaluate_all_problems_grpo(
        self, 
        data: List[dict], 
        graph: Callable, 
        max_concurrent_tasks: int = 30, 
        repetitions: int = 4,
        is_textgrad: bool = False
    ):
        """GRPO增强的问题评估"""
        semaphore = asyncio.Semaphore(max_concurrent_tasks)
        results = []
        previous_cost = 0.0
        textgrad = False           
        prev_rep_score = None   

        async def sem_evaluate_grpo(problem):
            async with semaphore:
                return await self.evaluate_problem_grpo(problem, graph)
        
        for rep in range(1, repetitions + 1):
            logger.info(f"🔄 Starting GRPO training repetition {rep}/{repetitions}")
            rep_start_time = time.time()
            rep_scores = []
            problem_groups = defaultdict(list)

            if textgrad and is_textgrad:
                extracted_prompts = extract_random_prompt(
                    f"raas/ext/raas/scripts/optimized/{self.name}/train", n_files=5
                )
                textgrad_prompt = TEXT_GRAD_PROMPT.format(
                    extracted_prompts=extracted_prompts, current_prompt=graph.raw_prompt
                )

            total_batches = (len(data) + self.batch_size - 1) // self.batch_size
            logger.info(f"📊 Processing {len(data)} problems in {total_batches} batches of size {self.batch_size}")
            
            for batch_start in range(0, len(data), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(data))
                batch_data = data[batch_start:batch_end]
                batch_num = batch_start // self.batch_size + 1
                
                logger.info(f"🔢 Processing GRPO batch {batch_num}/{total_batches} (problems {batch_start+1}-{batch_end})")
                batch_start_time = time.time()
                
                # 问题级采样
                batch_problem_groups = defaultdict(list)
                successful_samples = 0
                total_samples = 0
                
                for i, problem in enumerate(batch_data):
                    problem_start_time = time.time()
                    problem_desc = problem.get('prompt', problem.get('question', ''))[:50] + '...'
                    logger.info(f"  📝 Problem {i+1}/{len(batch_data)}: {problem_desc}")
                    
                    # 使用GRPO采样策略
                    if self.grpo_config.enable_grpo:
                        samples = await self.sampling_strategy.adaptive_sample_problem(problem, graph, self)
                        problem_id = str(hash(problem.get('prompt', problem.get('question', ''))))
                        batch_problem_groups[problem_id] = samples
                        
                        # 统计成功样本
                        successful_samples += sum(1 for s in samples if s.get('score', 0) > 0.5)
                        total_samples += len(samples)
                        
                        problem_time = time.time() - problem_start_time
                        avg_score = sum(s.get('score', 0) for s in samples) / len(samples)
                        logger.info(f"    ✅ Generated {len(samples)} samples, avg_score: {avg_score:.3f}, time: {problem_time:.1f}s")
                    else:
                        # 回退到标准采样
                        result = await self.evaluate_problem(problem, graph)
                        problem_id = str(hash(problem.get('prompt', problem.get('question', ''))))
                        batch_problem_groups[problem_id] = [result]
                        
                        score = result[3] if len(result) > 3 else 0
                        if score > 0.5:
                            successful_samples += 1
                        total_samples += 1
                        
                        problem_time = time.time() - problem_start_time
                        logger.info(f"    ✅ Standard evaluation, score: {score:.3f}, time: {problem_time:.1f}s")
                
                batch_time = time.time() - batch_start_time
                success_rate = successful_samples / total_samples if total_samples > 0 else 0
                logger.info(f"  📈 Batch {batch_num} completed: {successful_samples}/{total_samples} successful ({success_rate:.1%}), time: {batch_time:.1f}s")
                
                # 计算相对优势
                if self.grpo_config.enable_grpo:
                    logger.info(f"  🧮 Calculating relative advantages for {len(batch_problem_groups)} problem groups...")
                    advantages = self.grpo_calculator.calculate_relative_advantages(batch_problem_groups)
                    
                    # 计算GRPO损失
                    grpo_loss = self.grpo_calculator.calculate_grpo_loss(batch_problem_groups, advantages)
                    logger.info(f"  📊 GRPO Loss: {grpo_loss.item():.6f}")
                    
                    if grpo_loss.requires_grad:
                        # 记录参数更新前的状态
                        param_norms_before = {}
                        grad_norms = {}
                        for name, param in self.controller.named_parameters():
                            if param.requires_grad:
                                param_norms_before[name] = param.data.norm().item()
                        
                        logger.info(f"  🔄 Starting parameter update...")
                        self.optimizer.zero_grad()
                        grpo_loss.backward()
                        
                        # 记录梯度信息
                        total_grad_norm = 0.0
                        for name, param in self.controller.named_parameters():
                            if param.requires_grad and param.grad is not None:
                                grad_norm = param.grad.data.norm().item()
                                grad_norms[name] = grad_norm
                                total_grad_norm += grad_norm ** 2
                        total_grad_norm = total_grad_norm ** 0.5
                        
                        logger.info(f"    📐 Total Gradient Norm: {total_grad_norm:.6f}")
                        
                        # 梯度裁剪
                        torch.nn.utils.clip_grad_norm_(self.controller.parameters(), max_norm=1.0)
                        
                        # 执行参数更新
                        self.optimizer.step()
                        
                        # 记录参数更新后的状态
                        param_changes = {}
                        for name, param in self.controller.named_parameters():
                            if param.requires_grad and name in param_norms_before:
                                param_norm_after = param.data.norm().item()
                                param_change = abs(param_norm_after - param_norms_before[name])
                                param_changes[name] = param_change
                        
                        # 显示关键层的参数变化
                        key_layers = ['action_network', 'operator_network', 'sentence_encoder']
                        for layer_name in key_layers:
                            matching_params = {k: v for k, v in param_changes.items() if any(key in k for key in [layer_name])}
                            if matching_params:
                                avg_change = sum(matching_params.values()) / len(matching_params)
                                logger.info(f"    🎯 {layer_name} avg param change: {avg_change:.8f}")
                        
                        logger.info(f"  ✅ Parameter update completed")
                        
                        # 显示优化器状态
                        if hasattr(self.optimizer, 'param_groups') and self.optimizer.param_groups:
                            current_lr = self.optimizer.param_groups[0]['lr']
                            logger.info(f"    📈 Current Learning Rate: {current_lr:.8f}")
                        
                    else:
                        logger.warning(f"  ⚠️ GRPO loss does not require gradients, skipping update")
                
                # 收集结果
                for problem_id, samples in batch_problem_groups.items():
                    for sample in samples:
                        if isinstance(sample, dict):
                            # GRPO采样格式
                            result_tuple = (
                                sample['input'],
                                sample['output'],
                                sample['expected_answer'],
                                sample['score'],
                                sample['cost'],
                                sample['log_prob']
                            )
                        else:
                            # 标准格式
                            result_tuple = sample
                        
                        results.append(result_tuple)
                        rep_scores.append(result_tuple[3])  # score
                
                # 更新统计信息
                self.training_stats['total_problems'] += len(batch_data)
                self.training_stats['total_samples'] += sum(len(samples) for samples in batch_problem_groups.values())
                self.training_stats['group_sizes'].extend([len(samples) for samples in batch_problem_groups.values()])
                
                # 合并到全局problem_groups
                for problem_id, samples in batch_problem_groups.items():
                    problem_groups[problem_id].extend(samples)
                
                # 每4个batch保存一次权重
                if batch_num % 4 == 0 and hasattr(self, 'save_weights_callback') and callable(self.save_weights_callback):
                    logger.info(f"💾 Saving weights after batch {batch_num} (every 4 batches)")
                    try:
                        self.save_weights_callback(f"round_{rep}_batch_{batch_num}")
                        logger.info(f"✅ Successfully saved weights for batch {batch_num}")
                    except Exception as e:
                        logger.error(f"❌ Failed to save weights for batch {batch_num}: {e}")

            # 计算多样性分数
            diversity_score = self.calculate_architecture_diversity(problem_groups)
            self.training_stats['architecture_diversity_scores'].append(diversity_score)
            
            # 记录收敛历史
            avg_rep_score = np.mean(rep_scores) if rep_scores else 0.0
            self.training_stats['convergence_history'].append(avg_rep_score)
            
            rep_time = time.time() - rep_start_time
            total_problems = len(data)
            total_samples = self.training_stats['total_samples']
            
            logger.info(f"🏆 Repetition {rep}/{repetitions} Summary:")
            logger.info(f"  📊 Average Score: {avg_rep_score:.4f}")
            logger.info(f"  🎯 Architecture Diversity: {diversity_score:.4f}")
            logger.info(f"  📈 Problems Processed: {total_problems}")
            logger.info(f"  🔢 Total Samples Generated: {total_samples}")
            logger.info(f"  ⏱️ Repetition Time: {rep_time:.1f}s")
            logger.info(f"  🚀 Problems/sec: {total_problems/rep_time:.2f}")
            
            if textgrad and is_textgrad:
                if prev_rep_score is not None and avg_rep_score <= prev_rep_score:
                    textgrad = True
                    logger.info(f"  🔄 TextGrad enabled due to performance plateau")
                else:
                    textgrad = False
            prev_rep_score = avg_rep_score

        return results
    
    async def evaluate_problem_grpo(self, problem: dict, graph: Callable) -> dict:
        """单个问题的GRPO评估"""
        # 使用采样策略进行问题级采样
        samples = await self.sampling_strategy.adaptive_sample_problem(problem, graph, self)
        
        # 返回最佳样本（根据utility排序）
        if samples:
            best_sample = max(samples, key=lambda x: x['utility'])
            return best_sample
        else:
            # 如果采样失败，回退到标准评估
            return await self.evaluate_problem(problem, graph)
    
    async def evaluate_all_problems_test(self, data: List[dict], graph: Callable, max_concurrent_tasks: int = 10):
        """测试模式评估（保持与原版兼容）"""
        semaphore = asyncio.Semaphore(max_concurrent_tasks)

        async def sem_evaluate(problem):
            async with semaphore:
                return await self.evaluate_problem(problem, graph)

        tasks = [sem_evaluate(problem) for problem in data]
        return await tqdm_asyncio.gather(*tasks, desc=f"Evaluating GRPO {self.name} problems", total=len(data))
    
    async def run_evaluation(
        self, 
        graph: Callable, 
        va_list: List[int], 
        is_test: bool, 
        sample: int, 
        is_textgrad: bool = False, 
        max_concurrent_tasks: int = 30
    ):
        """运行GRPO评估"""
        data = await self.load_data(va_list)

        if is_test:
            logger.info(f"Running GRPO test evaluation on {len(data)} problems")
            results = await self.evaluate_all_problems_test(data, graph, max_concurrent_tasks)
        else:
            logger.info(f"Running GRPO training evaluation with {sample} repetitions")
            results = await self.evaluate_all_problems_grpo(
                data, graph, max_concurrent_tasks, sample, is_textgrad
            )
        
        columns = self.get_result_columns()
        average_score = self.save_results_to_csv(results, columns)
        
        logger.info(f"Average GRPO score on {self.name} dataset: {average_score:.5f}")
        
        # 保存GRPO统计信息
        stats_file = os.path.join(self.log_path, f"grpo_stats_{self.name.lower()}.json")
        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(self.training_stats, f, indent=2, default=str)
            logger.info(f"GRPO training statistics saved to {stats_file}")
        except Exception as e:
            logger.warning(f"Failed to save GRPO statistics: {e}")

        return average_score

    def get_grpo_training_report(self) -> str:
        """生成GRPO训练报告"""
        stats = self.training_stats
        
        avg_group_size = np.mean(stats['group_sizes']) if stats['group_sizes'] else 0
        avg_diversity = np.mean(stats['architecture_diversity_scores']) if stats['architecture_diversity_scores'] else 0
        
        report = f"""
GRPO Training Performance Report
================================

Training Configuration:
- Dataset: {self.name}
- Sampling Rounds: {self.grpo_config.max_sampling_rounds}
- Success Threshold: {self.grpo_config.success_threshold}
- Architecture Noise: {self.grpo_config.architecture_noise_scale}

Performance Metrics:
- Total Problems: {stats['total_problems']}
- Total Samples: {stats['total_samples']}
- Average Group Size: {avg_group_size:.2f}
- Architecture Diversity: {avg_diversity:.4f}

Convergence History:
{' -> '.join([f'{score:.3f}' for score in stats['convergence_history'][-5:]])}

Configuration Details:
- Enable GRPO: {self.grpo_config.enable_grpo}
- Normalization: {self.grpo_config.normalization_strategy}
- Cost Weight: {self.grpo_config.cost_weight}
- Min Group Size: {self.grpo_config.min_group_size}
"""
        return report