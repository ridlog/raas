import torch
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import logging

# 导入原始工具（如果可用）
try:
    from raas.ext.raas.models.utils import get_sentence_embedding
except ImportError:
    # 提供替代实现
    def get_sentence_embedding(sentence):
        # 基于哈希的简单嵌入
        hash_val = hash(sentence) % (2**31)
        torch.manual_seed(hash_val)
        return torch.randn(384)

# GRPO配置类
@dataclass 
class GRPOConfig:
    """GRPO算法配置"""
    enable_grpo: bool = True
    max_sampling_rounds: int = 6
    success_threshold: int = 2
    architecture_noise_scale: float = 0.05
    normalization_strategy: str = 'group_mean'
    cost_weight: float = 3.0
    min_group_size: int = 2
    track_architecture_diversity: bool = True
    noise_type: str = 'gaussian'  # 'gaussian', 'uniform', 'adaptive'
    diversity_penalty: float = 0.1
    early_stopping_enabled: bool = True

class GRPOSamplingStrategy:
    """GRPO采样策略工具类"""
    
    def __init__(self, config: GRPOConfig):
        self.config = config
        self.sampling_history = defaultdict(list)
        self.architecture_signatures = set()
        
    def should_continue_sampling(self, problem_id: str, consecutive_success: int, 
                                current_round: int) -> bool:
        """判断是否应该继续采样"""
        # 检查连续成功条件
        if consecutive_success >= self.config.success_threshold:
            return False
            
        # 检查最大轮数
        if current_round >= self.config.max_sampling_rounds:
            return False
            
        return True
    
    def generate_architecture_signature(self, result: Tuple[Any, ...], 
                                      sample_idx: int) -> str:
        """生成架构签名用于多样性跟踪"""
        features = {
            'output_length': len(str(result[0])) if result[0] else 0,
            'log_prob': float(result[5]) if hasattr(result[5], 'item') else float(result[5]),
            'cost': float(result[4]) if len(result) > 4 else 0,
            'sample_idx': sample_idx
        }
        
        signature_data = f"{features}_{hash(str(result[0]) if result[0] else '')}"
        return hashlib.md5(signature_data.encode()).hexdigest()[:8]
    
    def update_sampling_history(self, problem_id: str, sample_result: Dict[str, Any]):
        """更新采样历史"""
        self.sampling_history[problem_id].append(sample_result)
        if 'architecture_signature' in sample_result:
            self.architecture_signatures.add(sample_result['architecture_signature'])
    
    def get_diversity_score(self) -> float:
        """计算当前多样性分数"""
        total_samples = sum(len(samples) for samples in self.sampling_history.values())
        unique_architectures = len(self.architecture_signatures)
        
        if total_samples == 0:
            return 0.0
            
        return unique_architectures / total_samples
    
    def reset_history(self):
        """重置采样历史"""
        self.sampling_history.clear()
        self.architecture_signatures.clear()

class GRPOAdvantageCalculator:
    """GRPO相对优势计算器"""
    
    def __init__(self, config: GRPOConfig):
        self.config = config
        self.calculation_history = []
        
    def calculate_utilities(self, samples: List[Dict[str, Any]]) -> List[float]:
        """计算样本效用值"""
        utilities = []
        for sample in samples:
            score = sample.get('score', 0.0)
            cost = sample.get('cost', 0.0)
            utility = score - self.config.cost_weight * cost
            utilities.append(utility)
        return utilities
    
    def calculate_relative_advantages(self, problem_groups: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[float]]:
        """计算问题组内的相对优势"""
        advantages = {}
        calculation_stats = {
            'total_problems': len(problem_groups),
            'total_samples': 0,
            'normalization_strategy': self.config.normalization_strategy,
            'problems_with_single_sample': 0
        }
        
        for problem_id, samples in problem_groups.items():
            if len(samples) < self.config.min_group_size:
                # 单个样本或样本数不足，使用绝对效用
                utilities = self.calculate_utilities(samples)
                advantages[problem_id] = utilities
                calculation_stats['problems_with_single_sample'] += 1
            else:
                # 多个样本，计算相对优势
                utilities = self.calculate_utilities(samples)
                utilities_array = np.array(utilities)
                
                if self.config.normalization_strategy == 'group_mean':
                    baseline = np.mean(utilities_array)
                    relative_advantages = utilities_array - baseline
                elif self.config.normalization_strategy == 'group_median':
                    baseline = np.median(utilities_array)
                    relative_advantages = utilities_array - baseline
                elif self.config.normalization_strategy == 'min_max':
                    min_util = np.min(utilities_array)
                    max_util = np.max(utilities_array)
                    if max_util > min_util:
                        relative_advantages = (utilities_array - min_util) / (max_util - min_util) - 0.5
                    else:
                        relative_advantages = np.zeros_like(utilities_array)
                else:
                    # 默认使用组均值
                    baseline = np.mean(utilities_array)
                    relative_advantages = utilities_array - baseline
                
                advantages[problem_id] = relative_advantages.tolist()
            
            calculation_stats['total_samples'] += len(samples)
        
        # 记录计算统计
        self.calculation_history.append(calculation_stats)
        
        return advantages
    
    def calculate_grpo_loss(self, problem_groups: Dict[str, List[Dict[str, Any]]], 
                          advantages: Dict[str, List[float]]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """计算GRPO损失及相关统计"""
        total_loss = torch.tensor(0.0, requires_grad=True)
        total_samples = 0
        loss_components = []
        
        # 计算基础GRPO损失
        for problem_id, samples in problem_groups.items():
            if problem_id not in advantages:
                continue
                
            advs = advantages[problem_id]
            for i, sample in enumerate(samples):
                if i < len(advs):
                    log_prob = sample.get('log_prob', 0)
                    if isinstance(log_prob, (int, float)):
                        log_prob = torch.tensor(float(log_prob), requires_grad=True)
                    elif hasattr(log_prob, 'requires_grad'):
                        log_prob = log_prob.requires_grad_(True)
                    
                    # 基础GRPO损失：-log_prob * advantage
                    advantage_tensor = torch.tensor(float(advs[i]), requires_grad=False)
                    sample_loss = -log_prob * advantage_tensor
                    
                    # 添加多样性惩罚（如果启用）
                    if self.config.diversity_penalty > 0:
                        architecture_signature = sample.get('architecture_signature', '')
                        # 简化版多样性惩罚：基于架构签名的重复程度
                        diversity_penalty = self._calculate_diversity_penalty(architecture_signature, problem_groups)
                        sample_loss += self.config.diversity_penalty * diversity_penalty
                    
                    total_loss = total_loss + sample_loss
                    total_samples += 1
                    
                    loss_components.append({
                        'problem_id': problem_id,
                        'sample_idx': i,
                        'log_prob': float(log_prob),
                        'advantage': float(advs[i]),
                        'sample_loss': float(sample_loss)
                    })
        
        # 归一化损失
        if total_samples > 0:
            normalized_loss = total_loss / total_samples
        else:
            normalized_loss = torch.tensor(0.0, requires_grad=True)
        
        # 计算统计信息
        loss_stats = {
            'total_samples': total_samples,
            'mean_loss': float(normalized_loss),
            'loss_variance': np.var([comp['sample_loss'] for comp in loss_components]) if loss_components else 0.0,
            'advantage_mean': np.mean([comp['advantage'] for comp in loss_components]) if loss_components else 0.0,
            'advantage_std': np.std([comp['advantage'] for comp in loss_components]) if loss_components else 0.0
        }
        
        return normalized_loss, loss_stats
    
    def _calculate_diversity_penalty(self, architecture_signature: str, 
                                   problem_groups: Dict[str, List[Dict[str, Any]]]) -> float:
        """计算多样性惩罚"""
        if not architecture_signature:
            return 0.0
        
        # 统计相同架构签名的出现次数
        signature_count = 0
        total_signatures = 0
        
        for samples in problem_groups.values():
            for sample in samples:
                sample_signature = sample.get('architecture_signature', '')
                if sample_signature == architecture_signature:
                    signature_count += 1
                if sample_signature:
                    total_signatures += 1
        
        if total_signatures == 0:
            return 0.0
            
        # 重复率作为惩罚
        repetition_rate = signature_count / total_signatures
        return repetition_rate
    
    def get_calculation_statistics(self) -> Dict[str, Any]:
        """获取计算统计信息"""
        if not self.calculation_history:
            return {}
        
        recent_stats = self.calculation_history[-1]
        historical_avg = {
            'avg_total_samples': np.mean([stats['total_samples'] for stats in self.calculation_history]),
            'avg_problems_with_single_sample': np.mean([stats['problems_with_single_sample'] for stats in self.calculation_history])
        }
        
        return {
            'recent_calculation': recent_stats,
            'historical_averages': historical_avg,
            'total_calculations': len(self.calculation_history)
        }

class GRPOTrainingMonitor:
    """GRPO训练监控器"""
    
    def __init__(self, config: GRPOConfig):
        self.config = config
        self.training_metrics = {
            'epoch_losses': [],
            'diversity_scores': [],
            'convergence_history': [],
            'sampling_efficiency': [],
            'advantage_statistics': []
        }
        
    def update_training_metrics(self, epoch: int, loss: float, diversity_score: float, 
                              avg_score: float, sampling_stats: Dict[str, Any]):
        """更新训练指标"""
        self.training_metrics['epoch_losses'].append({'epoch': epoch, 'loss': loss})
        self.training_metrics['diversity_scores'].append({'epoch': epoch, 'diversity': diversity_score})
        self.training_metrics['convergence_history'].append({'epoch': epoch, 'score': avg_score})
        
        # 计算采样效率
        total_samples = sampling_stats.get('total_samples', 0)
        total_problems = sampling_stats.get('total_problems', 1)
        efficiency = total_samples / total_problems if total_problems > 0 else 0
        self.training_metrics['sampling_efficiency'].append({'epoch': epoch, 'efficiency': efficiency})
    
    def detect_convergence_issues(self, window_size: int = 5) -> List[str]:
        """检测收敛问题"""
        issues = []
        
        if len(self.training_metrics['convergence_history']) >= window_size:
            recent_scores = [entry['score'] for entry in self.training_metrics['convergence_history'][-window_size:]]
            
            # 检查是否停止改进
            if np.std(recent_scores) < 0.01:
                issues.append("Convergence stalled - scores not improving")
            
            # 检查是否性能下降
            if len(recent_scores) >= 3 and all(recent_scores[i] >= recent_scores[i+1] for i in range(len(recent_scores)-1)):
                issues.append("Performance degrading - consider adjusting learning rate")
        
        # 检查多样性问题
        if len(self.training_metrics['diversity_scores']) >= 3:
            recent_diversity = [entry['diversity'] for entry in self.training_metrics['diversity_scores'][-3:]]
            if np.mean(recent_diversity) < 0.3:
                issues.append("Low architecture diversity - consider increasing noise scale")
        
        return issues
    
    def generate_training_report(self) -> str:
        """生成训练报告"""
        if not self.training_metrics['convergence_history']:
            return "No training data available"
        
        latest_metrics = {
            'final_score': self.training_metrics['convergence_history'][-1]['score'] if self.training_metrics['convergence_history'] else 0,
            'final_loss': self.training_metrics['epoch_losses'][-1]['loss'] if self.training_metrics['epoch_losses'] else 0,
            'final_diversity': self.training_metrics['diversity_scores'][-1]['diversity'] if self.training_metrics['diversity_scores'] else 0,
            'avg_sampling_efficiency': np.mean([entry['efficiency'] for entry in self.training_metrics['sampling_efficiency']]) if self.training_metrics['sampling_efficiency'] else 0
        }
        
        issues = self.detect_convergence_issues()
        
        report = f"""
GRPO Training Report
==================

Configuration:
- Max Sampling Rounds: {self.config.max_sampling_rounds}
- Success Threshold: {self.config.success_threshold}
- Architecture Noise Scale: {self.config.architecture_noise_scale}
- Cost Weight: {self.config.cost_weight}
- Normalization Strategy: {self.config.normalization_strategy}

Final Metrics:
- Final Score: {latest_metrics['final_score']:.4f}
- Final Loss: {latest_metrics['final_loss']:.4f}
- Architecture Diversity: {latest_metrics['final_diversity']:.4f}
- Sampling Efficiency: {latest_metrics['avg_sampling_efficiency']:.2f}

Training Issues Detected:
{chr(10).join(f"- {issue}" for issue in issues) if issues else "- No issues detected"}

Recommendations:
{self._generate_recommendations(latest_metrics, issues)}
"""
        return report
    
    def _generate_recommendations(self, metrics: Dict[str, float], issues: List[str]) -> str:
        """生成优化建议"""
        recommendations = []
        
        if metrics['final_diversity'] < 0.3:
            recommendations.append("Increase architecture_noise_scale to improve diversity")
        elif metrics['final_diversity'] > 0.8:
            recommendations.append("Consider reducing architecture_noise_scale to focus on better solutions")
        
        if metrics['avg_sampling_efficiency'] > 4:
            recommendations.append("Reduce max_sampling_rounds to improve computational efficiency")
        elif metrics['avg_sampling_efficiency'] < 2:
            recommendations.append("Consider increasing max_sampling_rounds for better exploration")
        
        if "Convergence stalled" in str(issues):
            recommendations.append("Try adjusting learning rate or noise scale")
        
        if not recommendations:
            recommendations.append("Current configuration appears optimal")
        
        return "\n".join(f"- {rec}" for rec in recommendations)
    
    def save_metrics(self, filepath: str):
        """保存训练指标到文件"""
        try:
            with open(filepath, 'w') as f:
                json.dump(self.training_metrics, f, indent=2, default=str)
        except Exception as e:
            logging.warning(f"Failed to save metrics: {e}")
    
    def load_metrics(self, filepath: str):
        """从文件加载训练指标"""
        try:
            with open(filepath, 'r') as f:
                self.training_metrics = json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load metrics: {e}")

# GRPO工具函数
def create_grpo_config(enable_grpo: bool = True, 
                      max_sampling_rounds: int = 6,
                      success_threshold: int = 2,
                      architecture_noise_scale: float = 0.05,
                      **kwargs) -> GRPOConfig:
    """创建GRPO配置的便利函数"""
    return GRPOConfig(
        enable_grpo=enable_grpo,
        max_sampling_rounds=max_sampling_rounds,
        success_threshold=success_threshold,
        architecture_noise_scale=architecture_noise_scale,
        **kwargs
    )

def validate_grpo_config(config: GRPOConfig) -> List[str]:
    """验证GRPO配置的有效性"""
    warnings = []
    
    if config.max_sampling_rounds > 10:
        warnings.append("max_sampling_rounds > 10 may cause excessive computational overhead")
    
    if config.architecture_noise_scale > 0.1:
        warnings.append("architecture_noise_scale > 0.1 may cause training instability")
    
    if config.cost_weight <= 0:
        warnings.append("cost_weight <= 0 may ignore computational costs")
    
    if config.success_threshold > config.max_sampling_rounds:
        warnings.append("success_threshold cannot be greater than max_sampling_rounds")
    
    return warnings

def calculate_grpo_efficiency_metrics(problem_groups: Dict[str, List[Dict[str, Any]]]) -> Dict[str, float]:
    """计算GRPO效率指标"""
    total_problems = len(problem_groups)
    total_samples = sum(len(samples) for samples in problem_groups.values())
    
    if total_problems == 0:
        return {}
    
    # 计算各种效率指标
    avg_samples_per_problem = total_samples / total_problems
    
    # 早停成功率（连续2次成功后停止的比例）
    early_stop_count = 0
    max_round_count = 0
    
    for samples in problem_groups.values():
        sample_count = len(samples)
        success_count = sum(1 for sample in samples if sample.get('score', 0) > 0.9)
        
        if sample_count < 6 and success_count >= 2:  # 假设最大轮数为6
            early_stop_count += 1
        elif sample_count >= 6:
            max_round_count += 1
    
    early_stop_rate = early_stop_count / total_problems if total_problems > 0 else 0
    max_round_rate = max_round_count / total_problems if total_problems > 0 else 0
    
    return {
        'avg_samples_per_problem': avg_samples_per_problem,
        'early_stop_rate': early_stop_rate,
        'max_round_rate': max_round_rate,
        'total_problems': total_problems,
        'total_samples': total_samples,
        'sampling_efficiency': total_problems / total_samples if total_samples > 0 else 0
    }