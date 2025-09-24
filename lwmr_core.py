import math, time, random, re, os, numpy as np
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

DEFAULT_ACTIONS = ["arithmetic","transform","expand","simplify","retrieve","verify","branch","conclude"]

ACTION_REGEX = {
    "arithmetic": [r"\b(add|sum|plus|minus|subtract|times|multiply|divide)\b", r"\d+\s*[\+\-\*/]\s*\d+"],
    "transform":  [r"\bconvert|rewrite|reformulate|transform\b"],
    "expand":     [r"\bexpand|break down|split\b"],
    "simplify":   [r"\bsimplify|reduce|combine\b"],
    "retrieve":   [r"\baccording to|given that|from the problem\b"],
    "verify":     [r"\bcheck|verify|confirm|ensure\b"],
    "branch":     [r"\bif\b|\beither\b|\botherwise\b"],
    "conclude":   [r"\btherefore|thus|so the answer|final(ly)?\b"]
}

def label_actions_from_text(text: str, action_list: List[str]=DEFAULT_ACTIONS) -> List[int]:
    idxs, lower, pos = [], text.lower(), 0
    while pos < len(lower):
        matched = False
        for ai, aname in enumerate(action_list):
            for pat in ACTION_REGEX.get(aname, []):
                m = re.search(pat, lower[pos:])
                if m: idxs.append(ai); pos += m.end(); matched = True; break
            if matched: break
        if not matched:
            m = re.search(r"[.!?\n]", lower[pos:]); 
            if not m: break
            pos += m.end()
    return idxs or [action_list.index("conclude")]

class SoftPromptAdaptor(nn.Module):
    def __init__(self, d_z: int, d_model: int, m: int = 10):
        super().__init__(); self.m = m
        self.proj = nn.Sequential(nn.Linear(d_z, d_model*m), nn.Tanh())
    def forward(self, z): return self.proj(z).view(z.size(0), self.m, -1)

class LWMReasoner(nn.Module):
    def __init__(self, backbone, tokenizer, latent_dim=1024, action_names=None, gru_hidden=None, soft_m=10):
        super().__init__()
        self.backbone, self.tokenizer = backbone, tokenizer
        self.hidden_size = getattr(backbone.config, "hidden_size", getattr(backbone.config, "n_embd", None))
        assert self.hidden_size is not None, "Backbone must expose hidden_size or n_embd"
        self.latent_dim = latent_dim
        self.action_names = action_names or DEFAULT_ACTIONS
        self.num_actions = len(self.action_names)
        self.encoder = nn.Linear(self.hidden_size, self.latent_dim)
        self.decoder_proj = nn.Linear(self.latent_dim, self.hidden_size)
        self.soft_prompt = SoftPromptAdaptor(self.latent_dim, self.hidden_size, m=soft_m)
        self.gru = nn.GRU(self.latent_dim + self.num_actions, gru_hidden or self.latent_dim, batch_first=True)
        self.to_latent = nn.Linear(gru_hidden or self.latent_dim, self.latent_dim)
        self.action_head = nn.Linear(self.latent_dim, self.num_actions)
        for p in self.backbone.parameters(): p.requires_grad = False

    def _pool_hidden(self, h, attn_mask=None):
        if attn_mask is None: return h.mean(1)
        m = attn_mask.unsqueeze(-1); return (h*m).sum(1) / m.sum(1).clamp(min=1e-6)

    def encode(self, input_ids, attention_mask=None):
        with torch.no_grad():
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            h = out.hidden_states[-1]  # decoder-only last hidden states
        return self.encoder(self._pool_hidden(h, attention_mask))

    def predict_action_logits(self, z_t): 
        return self.action_head(z_t)

    def dynamics_step(self, z_t, a_idx):
        onehot = F.one_hot(a_idx, num_classes=self.num_actions).float()
        x = torch.cat([z_t, onehot], -1).unsqueeze(1)
        h,_ = self.gru(x); 
        return self.to_latent(h.squeeze(1))

    def rollout(self, z0, K=5, temperature=0.7, deterministic=True):
        z = z0; z_traj=[z0]; a_traj=[]; a_prob_traj=[]
        for _ in range(K):
            probs = F.softmax(self.predict_action_logits(z)/max(temperature,1e-6), -1)
            a_prob_traj.append(probs)
            a = probs.argmax(-1) if deterministic else torch.multinomial(probs,1).squeeze(1)
            a_traj.append(a); z = self.dynamics_step(z,a); z_traj.append(z)
        return {"z_final":z, "z_traj":z_traj, "a_traj":a_traj, "a_prob_traj":a_prob_traj}

    def decode(self, z_T, prompt_texts, max_new_tokens=32, temperature=0.0, top_p=1.0):
        # decoder-only soft prompt concatenation
        soft = self.soft_prompt(z_T)
        batch = self.tokenizer(prompt_texts, return_tensors="pt", padding=True, truncation=True).to(z_T.device)
        input_embeds = self.backbone.transformer.wte(batch["input_ids"])
        inputs_embeds = torch.cat([soft, input_embeds], 1)
        attn_soft = torch.ones(soft.size()[:2], device=z_T.device)
        attention_mask = torch.cat([attn_soft, batch["attention_mask"]], 1)
        return self.backbone.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=temperature>0.0,
            temperature=(temperature if temperature>0 else None),
            top_p=top_p, max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id
        )

def extract_numeric_answer(text: str) -> str:
    m = re.search(r"the answer is (\-?\d+)", text.lower())
    if m: return m.group(1)
    nums = re.findall(r"\-?\d+", text)
    return nums[-1] if nums else ""
