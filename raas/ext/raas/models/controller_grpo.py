import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.special import gammaln
from typing import List, Tuple, Optional, Dict, Any, Union
import numpy as np

# 导入原始工具
try:
    from raas.ext.raas.models.utils import SentenceEncoder, sample_operators
    print("Successfully imported SentenceEncoder from raas utils")
except ImportError:
    # 如果无法导入，创建替代实现
    try:
        from sentence_transformers import SentenceTransformer
        import os
        
        class SentenceEncoder(torch.nn.Module):
            def __init__(self, device=None):
                super().__init__()
                self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                print("Initializing SentenceEncoder with offline-first approach...")
                
                # 初始化为None，确保离线模式可用
                self.model = None
                self.tokenizer = None
                self.bert_model = None
                
                # 快速离线检查：直接使用fallback，避免网络连接
                try:
                    # 仅当有明确的本地缓存时才尝试加载
                    cache_dir = os.path.expanduser("~/.cache/huggingface/sentence_transformers")
                    model_name = 'sentence-transformers_all-MiniLM-L6-v2'
                    local_model_path = os.path.join(cache_dir, model_name)
                    
                    if os.path.exists(local_model_path) and os.listdir(local_model_path):
                        print(f"Found local cache at {local_model_path}, attempting to load...")
                        # 设置短超时，避免网络请求
                        import socket
                        original_timeout = socket.getdefaulttimeout()
                        socket.setdefaulttimeout(3)  # 3秒超时
                        
                        try:
                            self.model = SentenceTransformer(local_model_path, device=str(self.device))
                            print("Successfully loaded from local cache")
                        except Exception as local_error:
                            print(f"Local cache load failed: {local_error}, using fallback")
                            self.model = None
                        finally:
                            socket.setdefaulttimeout(original_timeout)
                    else:
                        print("No local cache found, using offline fallback only")
                        
                except Exception as e:
                    print(f"Cache check failed: {e}, using offline fallback only")
                
                # 如果没有模型，确保使用完全离线模式
                if self.model is None:
                    print("Initialized with offline-only fallback implementation")
                
                # 冻结参数（如果有的话）
                if hasattr(self, 'model') and self.model is not None:
                    try:
                        for param in self.model.parameters():
                            param.requires_grad = False
                    except:
                        pass

            def forward(self, sentence):
                try:
                    if hasattr(self, 'model') and self.model is not None:
                        # 使用sentence-transformers
                        embeddings = self.model.encode(sentence)
                        return torch.tensor(embeddings, dtype=torch.float32, device=self.device)
                    
                    elif hasattr(self, 'bert_model') and self.bert_model is not None:
                        # 使用transformers实现
                        inputs = self.tokenizer(sentence, return_tensors='pt', padding=True, truncation=True, max_length=512)
                        
                        with torch.no_grad():
                            outputs = self.bert_model(**inputs)
                            # 使用mean pooling
                            embeddings = outputs.last_hidden_state.mean(dim=1)
                        
                        return embeddings.squeeze(0).to(self.device)
                    
                    else:
                        # 完全离线的fallback实现
                        return self._fallback_encoding(sentence).to(self.device)
                        
                except Exception as e:
                    print(f"Encoding failed: {e}, using fallback")
                    return self._fallback_encoding(sentence).to(self.device)
            
            def _fallback_encoding(self, sentence: str) -> torch.Tensor:
                """完全离线的编码实现 - 增强版"""
                # 创建基于内容的一致性嵌入
                words = sentence.lower().split()
                
                # 基于单词创建特征向量
                features = []
                
                # 1. 基础统计特征
                features.extend([
                    len(sentence) / 200.0,  # 句子长度
                    len(words) / 50.0,      # 单词数量
                    len(set(words)) / max(len(words), 1),  # 词汇多样性
                    sentence.count(' ') / max(len(sentence), 1),  # 空格密度
                ])
                
                # 2. 词汇语义特征（基于常见编程/数学词汇）
                programming_keywords = [
                    'def', 'function', 'return', 'if', 'else', 'for', 'while', 'class', 'import', 
                    'try', 'except', 'with', 'lambda', 'yield', 'async', 'await', 'print'
                ]
                math_keywords = [
                    'solve', 'calculate', 'find', 'equation', 'problem', 'number', 'sum', 'product',
                    'divide', 'multiply', 'add', 'subtract', 'algorithm', 'formula', 'compute'
                ]
                logic_keywords = [
                    'and', 'or', 'not', 'true', 'false', 'none', 'null', 'empty', 'all', 'any'
                ]
                
                prog_score = sum(1 for word in words if word in programming_keywords) / max(len(words), 1)
                math_score = sum(1 for word in words if word in math_keywords) / max(len(words), 1)
                logic_score = sum(1 for word in words if word in logic_keywords) / max(len(words), 1)
                
                features.extend([prog_score, math_score, logic_score])
                
                # 3. 字符特征
                special_chars = ['(', ')', '[', ']', '{', '}', '=', '+', '-', '*', '/', '<', '>', '?', '!', ':', ';']
                for char in special_chars:
                    features.append(sentence.count(char) / max(len(sentence), 1))
                
                # 4. 语言模式特征
                # 检测代码模式
                has_camel_case = any(word[0].islower() and any(c.isupper() for c in word) for word in words)
                has_snake_case = any('_' in word for word in words)
                has_parentheses = '(' in sentence and ')' in sentence
                has_brackets = '[' in sentence and ']' in sentence
                
                features.extend([
                    1.0 if has_camel_case else 0.0,
                    1.0 if has_snake_case else 0.0,
                    1.0 if has_parentheses else 0.0,
                    1.0 if has_brackets else 0.0,
                ])
                
                # 5. N-gram特征（基于字符）
                bigrams = [sentence[i:i+2] for i in range(len(sentence)-1)]
                trigrams = [sentence[i:i+3] for i in range(len(sentence)-2)]
                
                common_bigrams = ['th', 'he', 'in', 'er', 'an', 're', 'ed', 'nd', 'on', 'en']
                common_trigrams = ['the', 'and', 'ing', 'ion', 'tio', 'for', 'ent', 'her']
                
                for bigram in common_bigrams:
                    features.append(bigrams.count(bigram) / max(len(bigrams), 1))
                
                for trigram in common_trigrams:
                    features.append(trigrams.count(trigram) / max(len(trigrams), 1))
                
                # 6. 哈希特征（用于填充剩余维度）
                import hashlib
                sentence_hash = hashlib.sha256(sentence.encode('utf-8')).hexdigest()
                
                # 将哈希转换为数值特征
                hash_features = []
                for i in range(0, len(sentence_hash), 2):
                    hex_pair = sentence_hash[i:i+2]
                    hash_features.append(int(hex_pair, 16) / 255.0 - 0.5)  # 归一化到[-0.5, 0.5]
                
                features.extend(hash_features[:min(len(hash_features), 384 - len(features))])
                
                # 7. 填充到384维
                while len(features) < 384:
                    # 使用句子内容和当前位置生成确定性特征
                    seed_val = hash(sentence + str(len(features))) % 2**31
                    normalized_val = (seed_val / (2**31)) * 2 - 1  # 归一化到[-1, 1]
                    features.append(normalized_val)
                
                return torch.tensor(features[:384], dtype=torch.float32, device=self.device)
        
        def sample_operators(probs: torch.Tensor, threshold: float = 0.25) -> torch.Tensor:
            device = probs.device
            probs = probs.detach()
            
            num_ops = probs.size(0)
            if num_ops == 0:
                return torch.tensor([], dtype=torch.long, device=device)

            selected = torch.tensor([], dtype=torch.long, device=device)
            cumulative = 0.0
            remaining = torch.arange(num_ops, device=device)
            
            while cumulative < threshold and remaining.numel() > 0:
                sampled = torch.multinomial(probs[remaining], num_samples=1)
                idx = remaining[sampled].squeeze()

                if not torch.any(selected == idx):
                    selected = torch.cat([selected, idx.unsqueeze(0)])
                    cumulative += probs[idx].item()
                
                mask = torch.ones_like(remaining, dtype=torch.bool)
                mask[sampled] = False
                remaining = remaining[mask]
            
            if selected.numel() == 0:
                selected = probs.argmax().unsqueeze(0)
            
            return selected
    except ImportError:
        # 如果sentence_transformers也不可用，创建基本实现
        class SentenceEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # 简单的嵌入层
                self.embedding_dim = 384
                
            def forward(self, sentence):
                # 基于字符串哈希的简单嵌入
                hash_val = hash(sentence) % (2**31)
                torch.manual_seed(hash_val)
                return torch.randn(self.embedding_dim)
        
        def sample_operators(probs: torch.Tensor, threshold: float = 0.25) -> torch.Tensor:
            # 简单的采样实现
            device = probs.device
            if probs.numel() == 0:
                return torch.tensor([], dtype=torch.long, device=device)
            return torch.multinomial(probs, num_samples=1)

# 全局句子编码器实例（延迟初始化）
sentence_encoder = None

def get_sentence_encoder():
    """获取句子编码器实例（延迟初始化）"""
    global sentence_encoder
    if sentence_encoder is None:
        sentence_encoder = SentenceEncoder()
    return sentence_encoder

class ArchitectureNoiseInjector:
    """架构级噪声注入器"""
    
    def __init__(self, noise_scale: float = 0.05, noise_type: str = 'gaussian'):
        self.noise_scale = noise_scale
        self.noise_type = noise_type
        self.noise_history = []  # 用于跟踪噪声注入历史
        
    def inject_noise(self, embeddings: torch.Tensor, sample_idx: int = 0) -> torch.Tensor:
        """向操作符嵌入注入微弱噪声"""
        if self.noise_scale <= 0:
            return embeddings
            
        device = embeddings.device
        
        if self.noise_type == 'gaussian':
            # 高斯噪声
            noise = torch.randn_like(embeddings) * self.noise_scale
        elif self.noise_type == 'uniform':
            # 均匀噪声
            noise = (torch.rand_like(embeddings) - 0.5) * 2 * self.noise_scale
        elif self.noise_type == 'adaptive':
            # 自适应噪声（基于采样索引调整）
            adaptive_scale = self.noise_scale * (0.8 + 0.4 * sample_idx / 10)  # 随采样增加而增强
            noise = torch.randn_like(embeddings) * adaptive_scale
        else:
            noise = torch.zeros_like(embeddings)
        
        # 记录噪声注入
        noise_magnitude = torch.norm(noise).item()
        self.noise_history.append({
            'sample_idx': sample_idx,
            'noise_scale': self.noise_scale,
            'actual_magnitude': noise_magnitude,
            'noise_type': self.noise_type
        })
        
        return embeddings + noise
    
    def get_noise_statistics(self) -> Dict[str, Any]:
        """获取噪声注入统计信息"""
        if not self.noise_history:
            return {}
            
        magnitudes = [entry['actual_magnitude'] for entry in self.noise_history]
        return {
            'total_injections': len(self.noise_history),
            'avg_noise_magnitude': np.mean(magnitudes),
            'noise_variance': np.var(magnitudes),
            'current_scale': self.noise_scale,
            'noise_type': self.noise_type
        }

class ArchitectureDiversityOperatorSelector(nn.Module):
    """支持架构多样性的操作符选择器"""
    
    def __init__(self, input_dim: int = 384, hidden_dim: int = 32, device=None, is_first_layer: bool = False):
        super().__init__()
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_first_layer = is_first_layer
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 架构编码器（支持噪声注入）
        if self.is_first_layer:
            self.operator_encoder = nn.Linear(input_dim, hidden_dim)
        else:
            self.operator_encoder = nn.Linear(input_dim * 2, hidden_dim)
        
        self.query_encoder = nn.Linear(input_dim, hidden_dim)
        
        # 多样性增强层
        self.diversity_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 噪声注入器
        self.noise_injector = ArchitectureNoiseInjector()
        
    def set_noise_scale(self, noise_scale: float):
        """设置噪声规模"""
        self.noise_injector.noise_scale = noise_scale
        
    def forward(self, query_embed: torch.Tensor, operators_embed: torch.Tensor, 
               prev_operators_embed: torch.Tensor = None, sample_idx: int = 0, 
               inject_noise: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """前向传播（支持噪声注入）"""
        
        if query_embed.dim() == 1:
            query_embed = query_embed.unsqueeze(0)

        # 编码查询
        query_embed = self.query_encoder(query_embed)   
        query_embed = F.normalize(query_embed, p=2, dim=1)

        # 注入架构级噪声
        if inject_noise:
            noisy_operators_embed = self.noise_injector.inject_noise(operators_embed, sample_idx)
        else:
            noisy_operators_embed = operators_embed

        # 编码操作符（考虑前一层选择）
        if prev_operators_embed is not None and not self.is_first_layer:
            prev_operator = prev_operators_embed[0].unsqueeze(0)
            prev_expanded = prev_operator.expand(noisy_operators_embed.size(0), -1)
            concat_embed = torch.cat([noisy_operators_embed, prev_expanded], dim=1)
            all_operators_embed = self.operator_encoder(concat_embed)
        else:
            all_operators_embed = self.operator_encoder(noisy_operators_embed)

        all_operators_embed = F.normalize(all_operators_embed, p=2, dim=1)       

        # 计算相似度分数
        scores = torch.matmul(query_embed, all_operators_embed.T)
        
        # 多样性门控机制
        diversity_weights = self.diversity_gate(all_operators_embed)
        diversity_enhanced_scores = scores * (1 + 0.1 * diversity_weights.squeeze(-1))

        probs = F.softmax(diversity_enhanced_scores, dim=1)
        log_probs = F.log_softmax(diversity_enhanced_scores, dim=1)
        
        # 返回额外信息用于GRPO统计
        grpo_info = {
            'diversity_weights': diversity_weights.detach().cpu().numpy(),
            'noise_stats': self.noise_injector.get_noise_statistics() if inject_noise else {},
            'score_variance': torch.var(scores).item()
        }

        return log_probs, probs, grpo_info

class ArchitectureDiversityController(nn.Module):
    """支持架构多样性和GRPO的多层控制器"""
    
    def __init__(self, input_dim: int = 384, hidden_dim: int = 32, num_layers: int = 4, 
                 device=None, grpo_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_layers = num_layers
        self.grpo_config = grpo_config or {}
        
        # 创建多样性增强的操作符选择器层
        self.layers = nn.ModuleList([
            ArchitectureDiversityOperatorSelector(input_dim, hidden_dim, device=self.device, is_first_layer=(i == 0)) 
            for i in range(num_layers)
        ])
        
        # GRPO相关组件
        self.grpo_enabled = self.grpo_config.get('enable_grpo', True)
        self.architecture_noise_scale = self.grpo_config.get('architecture_noise_scale', 0.05)
        self.track_diversity = self.grpo_config.get('track_architecture_diversity', True)
        
        # 设置噪声规模
        for layer in self.layers:
            layer.set_noise_scale(self.architecture_noise_scale)
        
        # 架构多样性跟踪
        self.architecture_signatures = []
        self.selection_history = []
        
    def set_grpo_mode(self, enabled: bool):
        """设置GRPO模式"""
        self.grpo_enabled = enabled
        
    def update_noise_scale(self, new_scale: float):
        """更新噪声规模"""
        self.architecture_noise_scale = new_scale
        for layer in self.layers:
            layer.set_noise_scale(new_scale)

    def forward(self, query, operators_embedding, selection_operator_names, log_path=None, 
               sample_idx: int = 0, inject_noise: bool = None, return_grpo_info: bool = False) -> Union[
                   Tuple[List[torch.Tensor], List[List[str]]], 
                   Tuple[List[torch.Tensor], List[List[str]], Dict[str, Any]]
               ]:
        """
        GRPO增强的前向传播 - 兼容原始raas接口
        
        Args:
            query: 输入查询
            operators_embedding: 操作符嵌入
            selection_operator_names: 操作符名称列表
            log_path: 日志路径
            sample_idx: 采样索引（用于GRPO）
            inject_noise: 是否注入噪声（None时根据GRPO模式决定）
            return_grpo_info: 是否返回GRPO信息（True时返回3元组，False时返回2元组以兼容原始raas）
        """
        
        # 决定是否注入噪声
        if inject_noise is None:
            inject_noise = self.grpo_enabled
        
        # 编码查询
        query_embedding = get_sentence_encoder()(query).to(self.device)
        operators_embedding = operators_embedding.to(self.device) 
        
        log_probs_layers = []
        selected_names_layers = []
        grpo_info_layers = []
        prev_operators = None

        for layer_idx, layer in enumerate(self.layers):
            # 前向传播（支持噪声注入）
            if layer_idx == 0:
                log_probs, probs, grpo_info = layer(
                    query_embedding, operators_embedding, sample_idx=sample_idx, inject_noise=inject_noise
                )
            else:
                log_probs, probs, grpo_info = layer(
                    query_embedding, operators_embedding, prev_operators, sample_idx=sample_idx, inject_noise=inject_noise
                )
                
            probs_1d = probs.squeeze(0)
            log_probs_1d = log_probs.squeeze(0)

            # 使用多样性增强的采样策略
            selected_indices = self._diverse_sample_operators(probs_1d, layer_idx, sample_idx)
            selected_indices_list = selected_indices.cpu().tolist()
            selected_names = [selection_operator_names[idx] for idx in selected_indices_list]
            
            penalty_applied = False

            # 第一层特殊规则（保持原有逻辑）
            if layer_idx == 0:
                if any(name.lower() == "earlystop" for name in selected_names):
                    penalty_applied = True
                    try:
                        generate_idx = selection_operator_names.index("Generate")
                    except ValueError:
                        generate_idx = 0
                    selected_indices = torch.tensor([generate_idx], device=self.device)
                    selected_names = ["Generate"]
                elif not any("generate" in name.lower() for name in selected_names):
                    try:
                        generate_idx = selection_operator_names.index("Generate")
                    except ValueError:
                        generate_idx = 0
                    selected_indices = torch.tensor([generate_idx], device=self.device)
                    selected_names = ["Generate"]
                elif "generate" not in selected_names[0].lower() and any("generate" in name.lower() for name in selected_names):
                    for idx, name in enumerate(selected_names):
                        if "generate" in name.lower():
                            selected_names = [selected_names[idx]] + selected_names[:idx] + selected_names[idx+1:]

            # 计算层级log概率
            if selected_indices.numel() > 0:
                layer_log_prob = torch.sum(log_probs_1d[selected_indices])
            else:
                layer_log_prob = torch.tensor(0.0, device=self.device)

            # 应用惩罚
            if layer_idx == 0 and penalty_applied:
                layer_log_prob = layer_log_prob + torch.tensor(-1.5, device=self.device)

            log_probs_layers.append(layer_log_prob)
            selected_names_layers.append(selected_names)
            grpo_info_layers.append(grpo_info)

            # 更新前一层选择
            if selected_indices.numel() > 0:
                selected_indices = selected_indices.to(operators_embedding.device)
                prev_operators = operators_embedding[selected_indices]
            else:
                prev_operators = None
            
            # 早停条件
            if (layer_idx == 0 and penalty_applied) or any(name.lower() == "earlystop" for name in selected_names):
                break

        # 记录架构签名（用于多样性跟踪）
        if self.track_diversity:
            architecture_signature = self._generate_architecture_signature(selected_names_layers, sample_idx)
            self.architecture_signatures.append(architecture_signature)
        
        # 根据参数决定返回格式
        if return_grpo_info:
            # 整合GRPO信息
            grpo_summary = self._summarize_grpo_info(grpo_info_layers, sample_idx)
            return log_probs_layers, selected_names_layers, grpo_summary
        else:
            # 兼容原始raas接口，只返回2个值
            return log_probs_layers, selected_names_layers

    def _diverse_sample_operators(self, probs: torch.Tensor, layer_idx: int, sample_idx: int, 
                                 threshold: float = 0.25) -> torch.Tensor:
        """多样性增强的操作符采样"""
        
        # 基础采样
        base_selection = sample_operators(probs, threshold)
        
        if not self.grpo_enabled or len(self.selection_history) == 0:
            return base_selection
        
        # GRPO多样性增强：避免重复选择相同的操作符组合
        recent_selections = [entry['layer_{}_selection'.format(layer_idx)] 
                           for entry in self.selection_history[-5:] 
                           if 'layer_{}_selection'.format(layer_idx) in entry]
        
        # 如果基础选择太常见，尝试多样化
        if len(recent_selections) >= 3:
            base_set = set(base_selection.cpu().tolist())
            repetition_count = sum(1 for sel in recent_selections 
                                 if set(sel) == base_set)
            
            if repetition_count >= 2:  # 如果重复太多，增加多样性
                # 重新采样，降低已选择操作符的概率
                diverse_probs = probs.clone()
                for idx in base_selection:
                    diverse_probs[idx] *= 0.7  # 降低概率
                diverse_probs = F.softmax(diverse_probs, dim=0)  # 重新归一化
                base_selection = sample_operators(diverse_probs, threshold)
        
        # 记录选择历史
        if len(self.selection_history) <= sample_idx:
            self.selection_history.extend([{} for _ in range(sample_idx + 1 - len(self.selection_history))])
        self.selection_history[sample_idx]['layer_{}_selection'.format(layer_idx)] = base_selection.cpu().tolist()
        
        return base_selection

    def _generate_architecture_signature(self, selected_names_layers: List[List[str]], sample_idx: int) -> str:
        """生成架构签名用于多样性跟踪"""
        # 创建基于选择序列的签名
        flat_selection = [name for layer_names in selected_names_layers for name in layer_names]
        signature_str = "_".join(sorted(flat_selection)) + f"_sample{sample_idx}"
        return str(hash(signature_str) % 100000)  # 5位数字签名

    def _summarize_grpo_info(self, grpo_info_layers: List[Dict[str, Any]], sample_idx: int) -> Dict[str, Any]:
        """整合各层的GRPO信息"""
        summary = {
            'sample_idx': sample_idx,
            'total_layers': len(grpo_info_layers),
            'avg_score_variance': 0.0,
            'total_diversity_weights': 0.0,
            'noise_injection_count': 0
        }
        
        if not grpo_info_layers:
            return summary
        
        # 计算平均分数方差
        score_variances = [info.get('score_variance', 0) for info in grpo_info_layers]
        summary['avg_score_variance'] = np.mean(score_variances) if score_variances else 0.0
        
        # 汇总多样性权重
        all_diversity_weights = []
        for info in grpo_info_layers:
            if 'diversity_weights' in info:
                all_diversity_weights.extend(info['diversity_weights'].flatten())
        summary['total_diversity_weights'] = np.sum(all_diversity_weights) if all_diversity_weights else 0.0
        
        # 统计噪声注入
        for info in grpo_info_layers:
            if info.get('noise_stats', {}).get('total_injections', 0) > 0:
                summary['noise_injection_count'] += 1
                
        return summary

    def get_architecture_diversity_score(self) -> float:
        """计算当前架构多样性分数"""
        if not self.architecture_signatures:
            return 0.0
        
        unique_signatures = len(set(self.architecture_signatures))
        total_signatures = len(self.architecture_signatures)
        
        return unique_signatures / total_signatures if total_signatures > 0 else 0.0

    def reset_diversity_tracking(self):
        """重置多样性跟踪"""
        self.architecture_signatures.clear()
        self.selection_history.clear()
        
        # 重置各层的噪声历史
        for layer in self.layers:
            layer.noise_injector.noise_history.clear()

    def get_grpo_statistics(self) -> Dict[str, Any]:
        """获取GRPO训练统计信息"""
        return {
            'grpo_enabled': self.grpo_enabled,
            'architecture_noise_scale': self.architecture_noise_scale,
            'diversity_score': self.get_architecture_diversity_score(),
            'total_samples': len(self.architecture_signatures),
            'unique_architectures': len(set(self.architecture_signatures)),
            'avg_selections_per_layer': np.mean([len(hist) for hist in self.selection_history]) if self.selection_history else 0,
            'noise_injection_stats': [layer.noise_injector.get_noise_statistics() for layer in self.layers]
        }

# 为了向后兼容，创建原始接口的GRPO增强版本
class MultiLayerControllerGRPO(ArchitectureDiversityController):
    """GRPO增强的多层控制器（保持与原始接口兼容）"""
    
    def __init__(self, input_dim: int = 384, hidden_dim: int = 32, num_layers: int = 4, 
                 device=None, grpo_config: Optional[Dict[str, Any]] = None):
        super().__init__(input_dim, hidden_dim, num_layers, device, grpo_config)
    
    def forward(self, query, operators_embedding, selection_operator_names, log_path=None):
        """保持原始接口的前向传播"""
        log_probs_layers, selected_names_layers, grpo_summary = super().forward(
            query, operators_embedding, selection_operator_names, log_path, 
            sample_idx=0, inject_noise=False  # 默认不注入噪声，保持兼容性
        )
        return log_probs_layers, selected_names_layers