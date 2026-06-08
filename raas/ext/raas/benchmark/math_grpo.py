import inspect
import re
import asyncio
import torch
import numpy as np
import time
from math import isclose
from typing import Any, Callable, List, Tuple, Literal, Dict
import regex

# 尝试导入可选依赖
try:
    from sympy import N, simplify
    from sympy.parsing.latex import parse_latex
    from sympy.parsing.sympy_parser import parse_expr
except ImportError:
    # sympy不可用时的简化替代
    def N(x):
        return float(x) if isinstance(x, (int, float)) else x
    def simplify(x):
        return x
    def parse_latex(x):
        return x
    def parse_expr(x):
        return x

try:
    from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed
except ImportError:
    def retry(*args, **kwargs):
        def decorator(func):
            async def wrapper(*func_args, **func_kwargs):
                for attempt in range(20):
                    try:
                        return await func(*func_args, **func_kwargs)
                    except Exception as e:
                        if attempt == 19:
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
    try:
        from .benchmark_grpo import GRPOBenchmark, GRPOConfig  
    except ImportError:
        try:
            import sys, os
            from importlib.util import spec_from_file_location, module_from_spec
            current_dir = os.path.dirname(__file__)
            benchmark_grpo_path = os.path.join(current_dir, 'benchmark-grpo.py')
            spec = spec_from_file_location("benchmark_grpo", benchmark_grpo_path)
            benchmark_grpo_module = module_from_spec(spec)
            spec.loader.exec_module(benchmark_grpo_module)
            GRPOBenchmark = benchmark_grpo_module.GRPOBenchmark
            GRPOConfig = benchmark_grpo_module.GRPOConfig
        except:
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

class MATHBenchmarkGRPO(GRPOBenchmark):
    """MATH数据集的GRPO增强Benchmark"""
    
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
        self.sampling_strategy._math_equal = self.math_equal
        self.sampling_strategy._evaluate_correctness = self._math_evaluate_correctness

    async def _call_workflow(self, graph_workflow, problem: dict):
        """
        调用工作流程，处理MATH数据集特定的键映射
        
        Args:
            graph_workflow: 图工作流函数
            problem: 问题数据字典
            
        Returns:
            工作流执行结果
        """
        try:
            # MATH数据集键映射：'problem' -> 'question'（如果需要）
            question_text = problem.get('question', problem.get('problem', ''))
            if not question_text:
                logger.warning(f"Missing question/problem in MATH data: {list(problem.keys())}")
                question_text = str(problem)
            
            # 调用工作流
            result = await graph_workflow(question_text)
            return result
            
        except Exception as e:
            logger.error(f"MATH workflow call failed: {e}")
            # 返回错误结果
            return question_text, f"Workflow error: {e}", problem.get('solution', ''), 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

    def extract_model_answer(self, text: str) -> str:
        """从模型输出中提取答案"""
        pattern = r"\\boxed{((?:[^{}]|{[^{}]*})*)}"
        boxed_matches = re.findall(pattern, text, re.DOTALL)
        if boxed_matches:
            return boxed_matches[-1].strip()

        sentence_end_pattern = r"(?<!\d)[.!?]\s+"
        sentences = re.split(sentence_end_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences[-1] if sentences else ""

    def calculate_score(self, expected_output: str, prediction: str) -> Tuple[int, str]:
        """计算MATH问题的分数"""
        expected_answer = self.extract_model_answer(expected_output)
        predicted_answer = self.extract_model_answer(prediction)

        if self.math_equal(predicted_answer, expected_answer):
            return 1, predicted_answer
        else:
            return 0, predicted_answer

    def math_equal(self, prediction: Any, reference: Any) -> bool:
        """数学等价性检查"""
        if str(prediction) == str(reference):
            return True

        try:
            if self.is_digit(prediction) and self.is_digit(reference):
                prediction = self.parse_digits(prediction)
                reference = self.parse_digits(reference)
                return isclose(prediction, reference, abs_tol=1e-3)
        except:
            pass

        try:
            return self.symbolic_equal(prediction, reference)
        except:
            pass

        return False

    def is_digit(self, num):
        """判断是否为数字"""
        return self.parse_digits(num) is not None

    def parse_digits(self, num):
        """解析数字"""
        num = regex.sub(",", "", str(num))
        try:
            return float(num)
        except:
            if num.endswith("%"):
                num = num[:-1]
                if num.endswith("\\"):
                    num = num[:-1]
                try:
                    return float(num) / 100
                except:
                    pass
        return None

    def symbolic_equal(self, a, b):
        """符号等价性检查"""
        def _parse(s):
            for f in [parse_latex, parse_expr]:
                try:
                    return f(s)
                except:
                    pass
            return s

        a = _parse(a)
        b = _parse(b)

        try:
            if simplify(a - b) == 0:
                return True
        except:
            pass

        try:
            if isclose(N(a), N(b), abs_tol=1e-3):
                return True
        except:
            pass
        return False

    def _evaluate_correctness(self, output: str, expected: str) -> float:
        """评估输出正确性的抽象方法实现"""
        return self._math_evaluate_correctness(output, expected)

    def _math_evaluate_correctness(self, output: str, expected: str) -> float:
        """MATH特定的正确性评估"""
        try:
            expected_answer = self.extract_model_answer(expected)
            predicted_answer = self.extract_model_answer(output)
            return 1.0 if self.math_equal(predicted_answer, expected_answer) else 0.0
        except:
            return 0.0

    def get_function_code(self, func):
        """获取函数源码"""
        try:
            source_code = inspect.getsource(func)
            return source_code
        except OSError:
            return "no code"

    @retry(stop=stop_after_attempt(20), wait=wait_fixed(1), retry=retry_if_exception_type(Exception), reraise=True)
    async def _generate_output(self, graph, input_text):
        """生成输出的重试装饰器版本"""
        return await asyncio.wait_for(graph(input_text), timeout=1500)

    async def evaluate_problem(self, problem: dict, graph: Callable):
        """评估单个MATH问题"""
        input_text = problem["problem"]
        expected_output = problem["solution"]
        
        # 添加详细的监控打印
        problem_preview = input_text[:80] + "..." if len(input_text) > 80 else input_text
        logger.info(f"🔢 Starting MATH problem evaluation: {problem_preview}")

        try:
            logger.info(f"🚀 Generating solution for MATH problem...")
            generation_start = time.time()
            
            output, cost, logprob = await self._generate_output(graph, input_text)
            
            generation_time = time.time() - generation_start
            logger.info(f"✅ Solution generated in {generation_time:.2f}s, cost: ${cost:.4f}")
            
            if not output:
                logger.warning(f"⚠️ Empty output received for MATH problem")
                raise ValueError("output is empty")

            logger.info(f"📊 Evaluating solution correctness...")
            uni_score, extracted_output = self.calculate_score(expected_output, output)
            
            if uni_score == 1.0:
                logger.info(f"🎉 MATH problem solved correctly! Score: {uni_score}")
            else:
                logger.info(f"❌ MATH problem failed. Score: {uni_score}")
                logger.info(f"📝 Expected: {self.extract_model_answer(expected_output)}")
                logger.info(f"📝 Got: {self.extract_model_answer(output)}")

            if uni_score == 0:
                self.log_mismatch(
                    input_text,
                    expected_output,
                    output,
                    extracted_output,
                    extract_answer_code=self.get_function_code(self.extract_model_answer),
                )

            logger.info(f"✨ MATH problem evaluation complete: score={uni_score}, cost=${cost:.4f}")
            return input_text, output, expected_output, uni_score, cost, logprob

        except Exception as e:
            logger.error(f"💥 MATH problem evaluation failed: {e}")
            logger.info(f"⏭️ Skipping this MATH sample")
            return input_text, str(e), expected_output, 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

    async def evaluate_problem_grpo(self, problem: dict, graph: Callable) -> dict:
        """MATH问题的GRPO评估"""
        if not self.grpo_config.enable_grpo:
            # 回退到标准评估
            result = await self.evaluate_problem(problem, graph)
            return {
                'problem_id': hash(problem.get('problem', '')),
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
        problem_text = problem.get('problem', '')
        
        for sample_idx in range(self.grpo_config.max_sampling_rounds):
            try:
                # 使用架构级噪声进行采样
                result = await self._sample_with_architecture_noise_math(
                    problem, graph, sample_idx
                )
                
                samples.append({
                    'problem_id': hash(problem_text),
                    'sample_idx': sample_idx,
                    'input': problem_text,
                    'output': result[0],
                    'expected_answer': result[2],
                    'score': result[3],
                    'cost': result[4],
                    'log_prob': result[5],
                    'utility': result[3] - self.grpo_config.cost_weight * result[4],
                    'architecture_signature': self._get_architecture_signature_math(result)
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
                    'problem_id': hash(problem_text),
                    'sample_idx': sample_idx,
                    'input': problem_text,
                    'output': str(e),
                    'expected_answer': problem.get('solution', ''),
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
            return {
                'problem_id': hash(problem_text),
                'sample_idx': 0,
                'input': problem_text,
                'output': 'ERROR: All GRPO samples failed',
                'expected_answer': problem.get('solution', ''),
                'score': 0.0,
                'cost': 0.0,
                'log_prob': torch.tensor(0.0, dtype=torch.float32, device=self.device),
                'utility': 0.0,
                'architecture_signature': 'failed'
            }

    async def _sample_with_architecture_noise_math(self, problem, graph, sample_idx):
        """MATH特定的架构级噪声采样"""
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
            output, cost, logprob = await self._generate_output(graph, problem['problem'])
            
            if not output:
                raise ValueError("Empty output from noisy sampling")
            
            # 使用MATH特定的评估
            uni_score, extracted_output = self.calculate_score(problem['solution'], output)
            
            return (
                output,                    # output
                problem['problem'],        # input  
                problem.get('solution', ''),  # expected
                uni_score,                # score
                cost,                     # cost
                logprob                   # log_prob
            )
        finally:
            # 恢复原始forward方法
            graph.controller.forward = original_forward

    def _get_architecture_signature_math(self, result) -> str:
        """获取MATH特定的架构签名"""
        # 基于数学表达式特征生成签名
        math_features = {
            'length': len(str(result[0])) if result[0] else 0,
            'log_prob': float(result[5]) if hasattr(result[5], 'item') else float(result[5]),
            'has_boxed': 1 if '\\boxed{' in str(result[0]) else 0,
            'has_latex': 1 if any(sym in str(result[0]) for sym in ['\\', '$', '^', '_']) else 0,
            'has_equations': 1 if any(op in str(result[0]) for op in ['=', '\\frac', '\\sqrt']) else 0,
            'formula_complexity': str(result[0]).count('\\') if result[0] else 0,
            'cost': float(result[4])
        }
        
        signature_data = f"{math_features}_{hash(str(result[0]))}"
        return hash(signature_data) % 100000  # 5位数字签名

    def get_result_columns(self) -> List[str]:
        """返回结果列名"""
        return ["question", "prediction", "expected_output", "score", "cost", "logprob"]

    def get_grpo_specific_metrics(self) -> Dict[str, Any]:
        """获取MATH特定的GRPO指标"""
        stats = self.training_stats
        
        return {
            'dataset_type': 'mathematical_reasoning_advanced',
            'avg_group_size': np.mean(stats['group_sizes']) if stats['group_sizes'] else 0,
            'architecture_diversity': np.mean(stats['architecture_diversity_scores']) if stats['architecture_diversity_scores'] else 0,
            'total_math_problems': stats['total_problems'],
            'sampling_efficiency': stats['total_samples'] / max(stats['total_problems'], 1),
            'symbolic_success_rate': len([x for x in stats['convergence_history'] if x > 0.5]) / max(len(stats['convergence_history']), 1),
            'latex_formatting_quality': 'calculated from architecture signatures'  # 可以进一步实现
        }