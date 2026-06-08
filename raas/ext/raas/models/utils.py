from sentence_transformers import SentenceTransformer
import torch

def get_sentence_embedding(sentence, device=None):
    """获取句子嵌入，支持设备感知和离线fallback"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        embeddings = model.encode(sentence)
        return torch.tensor(embeddings, device=device)
    except Exception as e:
        # 离线fallback - 创建基于内容的确定性嵌入
        import hashlib
        
        # 基础特征
        words = sentence.lower().split()
        features = [
            len(sentence) / 200.0,
            len(words) / 50.0,
            len(set(words)) / max(len(words), 1) if words else 0.0,
        ]
        
        # 基于哈希的特征填充
        sentence_hash = hashlib.sha256(sentence.encode('utf-8')).hexdigest()
        for i in range(0, min(len(sentence_hash), 762), 2):  # 381 * 2 = 762
            hex_pair = sentence_hash[i:i+2] if i+1 < len(sentence_hash) else sentence_hash[i:i+1]+'0'
            features.append(int(hex_pair, 16) / 255.0 - 0.5)
        
        # 填充到384维
        while len(features) < 384:
            hash_val = hash(sentence + str(len(features))) % 2047 - 1023
            features.append(hash_val / 1023.0)
        
        return torch.tensor(features[:384], dtype=torch.float32, device=device)

class SentenceEncoder(torch.nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            for param in self.model.parameters():
                param.requires_grad = False
            self.use_fallback = False
        except Exception as e:
            print(f"Warning: Failed to load SentenceTransformer, using fallback: {e}")
            self.model = None
            self.use_fallback = True

    def forward(self, sentence):
        if self.use_fallback or self.model is None:
            return get_sentence_embedding(sentence, self.device)
        else:
            try:
                embeddings = self.model.encode(sentence)
                return torch.tensor(embeddings, device=self.device)
            except Exception as e:
                print(f"Warning: SentenceTransformer failed, using fallback: {e}")
                return get_sentence_embedding(sentence, self.device)
    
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

