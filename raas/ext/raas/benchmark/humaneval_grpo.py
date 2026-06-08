import asyncio
import threading
import time
import torch
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple, Literal

# 尝试导入可选依赖
try:
    from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed
except ImportError:
    # 简单的重试装饰器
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

class HumanEvalBenchmarkGRPO(GRPOBenchmark):
    """HumanEval数据集的GRPO增强Benchmark"""
    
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
        
        # 重写采样策略的代码等价性检查
        self.sampling_strategy._evaluate_correctness = self._humaneval_evaluate_correctness

    class TimeoutError(Exception):
        pass

    def run_with_timeout(self, func, args, timeout):
        """在超时时间内运行函数"""
        result = []
        stop_event = threading.Event()

        def target():
            try:
                result.append(func(*args))
            except Exception as e:
                result.append(e)
            finally:
                stop_event.set()

        thread = threading.Thread(target=target)
        thread.start()
        is_timeout = not stop_event.wait(timeout)

        if is_timeout:
            raise self.TimeoutError("Function execution timed out")

        if not result:
            return None
        if isinstance(result[0], Exception):
            raise result[0]
        return result[0]

    def check_solution(self, solution, test, entry_point):
        """检查代码解决方案的正确性"""
        solution = sanitize(code=solution, entrypoint=entry_point)
        try:
            global_dict = {
                "math": __import__("math"),
                "hashlib": __import__("hashlib"),
                "re": __import__("re"),
                "List": List,
                "Dict": Dict,
                "Tuple": Tuple,
                "Optional": Optional,
                "Any": Any,
            }

            # 处理特殊情况 - 与原始raas保持一致
            if entry_point == "decode_cyclic":
                solution = (
                    '\n\ndef encode_cyclic(s: str):\n    """\n    returns encoded string by cycling groups of three characters.\n    """\n    # split string to groups. Each of length 3.\n    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]\n    # cycle elements in each group. Unless group has fewer elements than 3.\n    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]\n    return "".join(groups)'
                    + "\n\n"
                    + solution
                )
            elif entry_point == "decode_shift":
                solution = (
                    '\n\ndef encode_shift(s: str):\n    """\n    returns encoded string by shifting every character by 5 in the alphabet.\n    """\n    return "".join([chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s])\n\n\n'
                    + solution
                )
            elif entry_point == "find_zero":
                solution = (
                    "\n\ndef poly(xs: list, x: float):\n    return sum(coeff * (x ** i) for i, coeff in enumerate(xs))\n\n"
                    + solution
                )

            exec(solution, global_dict)

            if entry_point not in global_dict:
                return (
                    self.FAIL,
                    f"Function '{entry_point}' not found in the solution",
                )

            exec(test, global_dict)

            check = global_dict["check"]

            result = self.run_with_timeout(check, (global_dict[entry_point],), 15)

            if result is None:
                return (self.PASS, "All test cases passed successfully.")

        except self.TimeoutError:
            result = (
                self.FAIL,
                "Execution timed out. Please check if your solution contains infinite loops or overly time-consuming operations.",
            )
        except Exception as e:
            error_message = f"Error: {str(e)}.\n Solution: {solution}.\n Test: {test}"
            result = (self.FAIL, error_message)

            with open("error.log", "a", encoding="utf-8") as log_file:
                log_file.write(f"Error: {str(e)}\n")
                log_file.write(f"Solution: {solution}\n")
                log_file.write(f"Test: {test}\n")
                log_file.write("-" * 50 + "\n")

        return result

    def _humaneval_evaluate_correctness(self, output: str, expected: str) -> float:
        """HumanEval特定的正确性评估（需要完整的测试用例）"""
        # 这是一个简化版本，实际使用时需要完整的测试用例
        # 在GRPO采样过程中，我们需要访问complete problem info
        return 1.0 if "def " in output and len(output.strip()) > 10 else 0.0

    @retry(stop=stop_after_attempt(20), wait=wait_fixed(1), retry=retry_if_exception_type(Exception), reraise=True)
    async def _generate_output(self, graph, prompt, entry_point):
        """生成输出的重试装饰器版本，确保始终返回3元组"""
        try:
            result = await asyncio.wait_for(graph(prompt, entry_point, self.log_path), timeout=1500)
            
            # 如果结果不是元组或列表，创建一个
            if not isinstance(result, (tuple, list)):
                if isinstance(result, str):
                    return (result, 0.0, 0.0)
                else:
                    return ("", 0.0, 0.0)
            
            # 转换为列表以便操作
            result_list = list(result)
            
            # 确保有足够的元素
            while len(result_list) < 3:
                if len(result_list) == 0:
                    result_list.append("")  # prediction
                elif len(result_list) == 1:
                    result_list.append(0.0)  # cost
                else:
                    result_list.append(0.0)  # logprob
            
            # 只返回前3个元素
            return (result_list[0], result_list[1], result_list[2])
            
        except Exception as e:
            logger.error(f"Error in _generate_output: {e}")
            return ("", 0.0, 0.0)

    async def evaluate_problem(self, data: dict, graph: Callable):
        """评估单个HumanEval问题"""
        input_text = data["prompt"]
        expected_output = (
            "\nCorrect Solution:\ndef "
            + data["entry_point"]
            + "(params you should put here):"
            + "\n\n"
            + data["canonical_solution"]
        )

        try:
            prediction, cost, logprob = await self._generate_output(graph, input_text, data["entry_point"])

            if not prediction:
                raise ValueError("prediction is empty")
            
            ret = self.check_solution(prediction, data["test"], data["entry_point"])
            if not isinstance(ret, (list, tuple)) or len(ret) < 2:
                ret = (self.FAIL, "Invalid solution format")
            test_case_details = ret[1]
            expected_output = test_case_details + expected_output
            score = 1.0 if ret[0] == self.PASS else 0.0
            if score == 0:
                self.log_mismatch(input_text, expected_output, prediction, test_case_details)

            return input_text, prediction, expected_output, score, cost, logprob

        except asyncio.TimeoutError:
            logger.info("Timeout error. Skipping this sample.")
            return input_text, "TIMEOUT", expected_output, 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

        except Exception as e:
            logger.info(f"Maximum retries reached. Skipping this sample. Error: {e}") 
            return input_text, str(e), expected_output, 0.0, 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device)

    async def evaluate_problem_grpo(self, problem: dict, graph: Callable) -> dict:
        """HumanEval问题的GRPO评估"""
        if not self.grpo_config.enable_grpo:
            # 回退到标准评估
            result = await self.evaluate_problem(problem, graph)
            return {
                'problem_id': hash(problem.get('prompt', '')),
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
        problem_prompt = problem.get('prompt', '')
        
        for sample_idx in range(self.grpo_config.max_sampling_rounds):
            try:
                # 使用架构级噪声进行采样
                result = await self._sample_with_architecture_noise_humaneval(
                    problem, graph, sample_idx
                )
                
                samples.append({
                    'problem_id': hash(problem_prompt),
                    'sample_idx': sample_idx,
                    'input': problem_prompt,
                    'output': result[0],
                    'expected_answer': result[2],
                    'score': result[3],
                    'cost': result[4],
                    'log_prob': result[5],
                    'utility': result[3] - self.grpo_config.cost_weight * result[4],
                    'architecture_signature': self._get_architecture_signature_humaneval(result)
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
                    'problem_id': hash(problem_prompt),
                    'sample_idx': sample_idx,
                    'input': problem_prompt,
                    'output': str(e),
                    'expected_answer': problem.get('canonical_solution', ''),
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
                'problem_id': hash(problem_prompt),
                'sample_idx': 0,
                'input': problem_prompt,
                'output': 'ERROR: All GRPO samples failed',
                'expected_answer': problem.get('canonical_solution', ''),
                'score': 0.0,
                'cost': 0.0,
                'log_prob': torch.tensor(0.0, dtype=torch.float32, device=self.device),
                'utility': 0.0,
                'architecture_signature': 'failed'
            }

    async def _sample_with_architecture_noise_humaneval(self, problem, graph, sample_idx):
        """HumanEval特定的架构级噪声采样"""
        try:
            # 保存原始forward方法
            original_forward = graph.controller.forward
            
            # 注入噪声到控制器
            def noisy_forward(query, operators_embedding, selection_operator_names, log_path=None):
                # 为每个操作符添加微弱噪声
                noisy_embedding = operators_embedding.clone()
                noise = torch.randn_like(noisy_embedding) * self.grpo_config.architecture_noise_scale
                noisy_embedding += noise
                
                # 调用原始forward，但不返回GRPO信息（兼容graph.py的期望）
                return original_forward(query, noisy_embedding, selection_operator_names, log_path, 
                                      sample_idx=sample_idx, inject_noise=True, return_grpo_info=False)
            
            # 临时替换forward方法
            graph.controller.forward = noisy_forward
            
            # 执行采样
            prediction, cost, logprob = await self._generate_output(graph, problem['prompt'], problem['entry_point'])
            
            if not prediction:
                raise ValueError("Empty output from noisy sampling")
            
            # 使用HumanEval特定的评估
            ret = self.check_solution(prediction, problem['test'], problem['entry_point'])
            if not isinstance(ret, (list, tuple)) or len(ret) < 2:
                ret = (self.FAIL, "Invalid solution format")
            
            test_case_details = ret[1]
            expected_output = test_case_details + f"\nCorrect Solution:\ndef {problem['entry_point']}(params):\n\n{problem['canonical_solution']}"
            score = 1.0 if ret[0] == self.PASS else 0.0
            
            return (
                prediction,      # output
                problem['prompt'],  # input  
                expected_output,    # expected
                score,             # score
                cost,              # cost
                logprob            # log_prob
            )
        finally:
            # 恢复原始forward方法
            graph.controller.forward = original_forward

    def _get_architecture_signature_humaneval(self, result) -> str:
        """获取HumanEval特定的架构签名"""
        # 基于代码特征生成签名
        code_features = {
            'length': len(str(result[0])) if result[0] else 0,
            'log_prob': float(result[5]) if hasattr(result[5], 'item') else float(result[5]),
            'has_function_def': 1 if 'def ' in str(result[0]) else 0,
            'has_return': 1 if 'return' in str(result[0]) else 0,
            'has_loops': 1 if any(kw in str(result[0]) for kw in ['for ', 'while ']) else 0,
            'indentation_levels': str(result[0]).count('    ') if result[0] else 0,
            'cost': float(result[4])
        }
        
        signature_data = f"{code_features}_{hash(str(result[0]))}"
        return hash(signature_data) % 100000  # 5位数字签名

    def calculate_score(self, expected_output: str, prediction: str) -> Tuple[float, str]:
        """计算分数（HumanEval使用测试用例，这里是兼容接口）"""
        return 0.0, prediction

    def get_result_columns(self) -> List[str]:
        """返回结果列名"""
        return ["inputs", "prediction", "expected_output", "score", "cost", "logprob"]

    def get_grpo_specific_metrics(self) -> Dict[str, Any]:
        """获取HumanEval特定的GRPO指标"""
        stats = self.training_stats
        
        return {
            'dataset_type': 'code_generation',
            'avg_group_size': np.mean(stats['group_sizes']) if stats['group_sizes'] else 0,
            'architecture_diversity': np.mean(stats['architecture_diversity_scores']) if stats['architecture_diversity_scores'] else 0,
            'total_code_problems': stats['total_problems'],
            'sampling_efficiency': stats['total_samples'] / max(stats['total_problems'], 1),
            'code_success_rate': len([x for x in stats['convergence_history'] if x > 0.3]) / max(len(stats['convergence_history']), 1),
            'syntax_diversity': 'calculated from architecture signatures'  # 可以进一步实现
        }

    async def _call_workflow(self, graph_workflow, problem: dict):
        """
        HumanEval特定的工作流调用方法
        
        Args:
            graph_workflow: 图工作流函数
            problem: 问题数据字典（包含prompt, entry_point等）
            
        Returns:
            元组 (prediction, cost, logprob) - 与基类期望的格式一致
        """
        try:
            prompt = problem.get('prompt', '')
            entry_point = problem.get('entry_point', '')
            
            # 直接调用图工作流
            result = await asyncio.wait_for(
                graph_workflow(prompt, entry_point, self.log_path), 
                timeout=1500
            )
            
            # graph_workflow 应该返回 (prediction, cost, logprob) 元组
            if isinstance(result, tuple) and len(result) >= 3:
                return result[:3]  # 确保返回恰好3个元素
            elif isinstance(result, (tuple, list)) and len(result) == 2:
                # 如果只有2个元素，添加默认 logprob
                prediction, cost = result
                return (prediction, cost, torch.tensor(0.0, dtype=torch.float32, device=self.device))
            elif isinstance(result, (tuple, list)) and len(result) >= 1:
                # 如果结果格式不完整，填充默认值
                prediction = result[0] if len(result) > 0 else ""
                cost = result[1] if len(result) > 1 else 0.0
                logprob = result[2] if len(result) > 2 else torch.tensor(0.0, dtype=torch.float32, device=self.device)
                return (prediction, cost, logprob)
            else:
                logger.warning(f"Unexpected workflow result format: {type(result)}")
                return ("", 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device))
                
        except Exception as e:
            logger.error(f"Error in _call_workflow: {e}")
            return ("", 0.0, torch.tensor(0.0, dtype=torch.float32, device=self.device))

    def _evaluate_correctness(self, output: str, expected: str) -> float:
        """
        HumanEval特定的正确性评估
        
        Args:
            output: 模型生成的代码
            expected: 期望的输出（实际上这里不直接使用，而是通过测试用例）
            
        Returns:
            正确性分数 (0.0 或 1.0)
        """
        # 这里的expected参数在HumanEval中不是直接的答案，
        # 而是需要通过测试用例来验证
        # 这个方法在GRPO框架中主要用于快速评估，
        # 实际的详细评估在evaluate_problem中进行
        return 1.0 if output and len(output.strip()) > 0 else 0.0