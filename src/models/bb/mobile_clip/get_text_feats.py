import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

# импортируем из твоего локального mobileclip
from open_clip import create_model_and_transforms


class MobileCLIPTextWrapper(nn.Module):
    """
    Обёртка над MobileCLIP text encoder для интеграции в RegrUAV.
    Поддерживает режим partial fine-tuning: обучаются только text_projection и последний блок.
    """

    def __init__(self, variant='', pretrained=True, partial_unfreeze=True, device="cuda", path2model=''):
        super().__init__()
        # строим MobileCLIP модель (s или b)
        self.model, _, preprocess = create_model_and_transforms(model_name=variant, pretrained=path2model, device=device)
        self.tokenizer = open_clip.get_tokenizer(variant)

        self.device = device
        self.model.to(device)

        # Заморозка всех параметров
        for p in self.model.parameters():
            p.requires_grad = False

        if partial_unfreeze:
            # разморозим text_projection
            if hasattr(self.model, "text_projection"):
                for p in self.model.text_projection.parameters():
                    p.requires_grad = True

            # разморозим последний блок transformer
            if hasattr(self.model, "transformer"):
                last_block = self.model.transformer.resblocks[-1]
                for p in last_block.parameters():
                    p.requires_grad = True


    def forward(self, texts):
        """"
        texts: список строк, одна строка, либо уже токенизированный LongTensor
        """
        if isinstance(texts, str):
            texts = [texts]
        if isinstance(texts, list):
            tokens = self.tokenizer(texts)  # -> LongTensor [B, seq_len]
        elif isinstance(texts, tuple):
            tokens = self.tokenizer(texts)
        else:
            tokens = texts

        tokens = tokens.to(self.device).long()  # гарантируем LongTensor
        text_features = self.model.encode_text(tokens)  # [B, D]
        text_features = F.normalize(text_features, dim=-1)
        
        return text_features
    