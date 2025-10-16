import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import tiktoken
import zipfile
import io

# --- Tokenizer ---
enc = tiktoken.get_encoding("gpt2")  # ~50k vocab

# --- Load text ---
file_path = r"C:\Users\Krishna\Desktop\the-verdict.txt"
if not os.path.exists(file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("")
    text_data = ""
else:
    with open(file_path, 'r', encoding='utf-8') as f:
        text_data = f.read()

print(text_data[:99])

# --- Config ---
GPT_2_config = {
    'vocab_size': enc.n_vocab,      # ensure matches tokenizer
    'n_head': 12,
    'drop': 0.1,
    'n_layers': 12,
    'context_length': 256,
    'qkv_bias': False,
    'emb_dim': 768
}

# --- Utilities for encode/decode ---
def text_to_token_ids(text: str) -> torch.LongTensor:
    # returns shape [1, T]
    ids = enc.encode(text, allowed_special={'<|endoftext|>'})
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

def token_to_text(token_ids: torch.LongTensor) -> str:
    # accepts [1, T] or [T]
    if token_ids.dim() == 2:
        token_ids = token_ids.squeeze(0)
    return enc.decode(token_ids.tolist())

# --- Layers ---
class Layernorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-8
        self.gamma = nn.Parameter(torch.ones(emb_dim))
        self.beta = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return (x - mean) / (std + self.eps) * self.gamma + self.beta

class Geluactivation(nn.Module):
    def forward(self, x):
        return F.gelu(x)

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['emb_dim']
        self.layers = nn.Sequential(
            nn.Linear(d, 4 * d),
            Geluactivation(),
            nn.Linear(4 * d, d)
        )

    def forward(self, x):
        return self.layers(x)

class Causalattention(nn.Module):
    def __init__(self, d_in, d_out, context_length, drop, qkv_bias=False):
        super().__init__()
        self.context_length = context_length
        self.drop = nn.Dropout(drop)
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        # x: (B, T, d_in)
        B, T, _ = x.shape
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)
        scores = q @ k.transpose(1, 2)  # (B, T, T)
        scores = scores / (k.shape[-1] ** 0.5)
        mask = self.mask[:T, :T].bool()
        scores = scores.masked_fill(mask.unsqueeze(0).to(scores.device), float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        return attn @ v  # (B, T, d_out)

class Multiheadattention(nn.Module):
    def __init__(self, d_model, d_head, context_length, drop, num_heads, qkv_bias=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.heads = nn.ModuleList([
            Causalattention(d_model, d_head, context_length, drop, qkv_bias)
            for _ in range(num_heads)
        ])
        self.out_proj = nn.Linear(d_head * num_heads, d_model)

    def forward(self, x):
        contexts = [h(x) for h in self.heads]   # list of (B, T, d_head)
        cat = torch.cat(contexts, dim=-1)       # (B, T, d_head * num_heads)
        return self.out_proj(cat)               # (B, T, d_model)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg['emb_dim']
        self.ln1 = Layernorm(d_model)
        self.ln2 = Layernorm(d_model)
        self.drop = nn.Dropout(cfg['drop'])
        head_dim = d_model // cfg['n_head']
        self.att = Multiheadattention(
            d_model, head_dim, cfg['context_length'], cfg['drop'], cfg['n_head'], cfg['qkv_bias']
        )
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.drop(self.att(self.ln1(x)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg['emb_dim']
        self.tok_emb = nn.Embedding(cfg['vocab_size'], d)
        self.pos_emb = nn.Embedding(cfg['context_length'], d)
        self.drop = nn.Dropout(cfg['drop'])
        self.trfs_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_norm = Layernorm(d)
        self.lm_head = nn.Linear(d, cfg['vocab_size'], bias=False)

    def forward(self, in_idx: torch.LongTensor):
        # Expect (B, T). Normalize shape defensively.
        if in_idx.dim() == 1:
            in_idx = in_idx.unsqueeze(0)     # (1, T)
        if in_idx.dim() == 3 and in_idx.size(-1) == 1:
            in_idx = in_idx.squeeze(-1)      # (B, T)
        assert in_idx.dim() == 2, f"Expected (B,T) token ids, got shape {in_idx.shape}"

        B, T = in_idx.shape
        T = min(T, self.cfg['context_length'])
        in_idx = in_idx[:, -T:]              # respect context window

        tok = self.tok_emb(in_idx)           # (B, T, d)
        pos = self.pos_emb(torch.arange(T, device=in_idx.device)).unsqueeze(0).expand(B, -1, -1)
        x = self.drop(tok + pos)
        for block in self.trfs_blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)               # (B, T, V)

# --- Generation ---
@torch.no_grad()
def generate_simple_text(model: GPT, idx: torch.LongTensor, max_new_tokens: int, context_size: int, device: torch.device):
    # Ensure idx is 2D LongTensor on the right device
    if idx.dim() == 1:
        idx = idx.unsqueeze(0)
    if idx.dim() == 3 and idx.size(-1) == 1:
        idx = idx.squeeze(-1)
    idx = idx.to(device).long()              # (1, T)

    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]    # (1, t<=context)
        logits = model(idx_cond)             # (1, t, V)
        next_token_logits = logits[:, -1, :] # (1, V)
        probs = torch.softmax(next_token_logits, dim=-1)  # (1, V)
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)  # (1, 1)
        idx = torch.cat([idx, idx_next], dim=-1)          # (1, T+1)
    return idx  # (1, T+max_new_tokens)

# --- Loss / Eval ---
def calc_loss_batch(input_batch: torch.LongTensor, output_batch: torch.LongTensor, device: torch.device):
    # input_batch: (B, T), output_batch: (B, T)
    input_batch = input_batch.to(device).long()
    output_batch = output_batch.to(device).long()

    logits = model(input_batch)  # (B, T, V)
    B, T, V = logits.shape
    loss = F.cross_entropy(logits.reshape(B * T, V), output_batch.reshape(B * T))
    return loss

def calc_loss_loader(data_loader, device, num_batches=None):
    if len(data_loader) == 0:
        return float('nan')
    total_loss, count = 0.0, 0
    for i, (inp, out) in enumerate(data_loader):
        if (num_batches is not None) and (i >= num_batches):
            break
        loss = calc_loss_batch(inp, out, device)
        total_loss += loss.item()
        count += 1
    return total_loss / max(count, 1)

# --- Dataset / DataLoader ---
class GPTDatasetV1(Dataset):
    def __init__(self, text: str, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []
        token_ids = enc.encode(text, allowed_special={'<|endoftext|>'})
        # Create fixed-length, overlapping windows
        for i in range(0, max(0, len(token_ids) - max_length), stride):
            inp = token_ids[i: i + max_length]
            tgt = token_ids[i + 1: i + max_length + 1]
            if len(tgt) != len(inp):  # safety
                continue
            # Store as LongTensor rows
            self.input_ids.append(torch.tensor(inp, dtype=torch.long))
            self.target_ids.append(torch.tensor(tgt, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    dataset = GPTDatasetV1(txt, max_length, stride)
    # Default collate_fn will stack tensors → (B, T)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        drop_last=drop_last,
                        num_workers=num_workers)
    return loader

# --- Train / Eval / Sample ---
def evaluate_model(train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

def generate_and_print_sample(start_context: str, device: torch.device):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context)  # [1, T]
    token_ids = generate_simple_text(model, encoded, max_new_tokens=50,
                                     context_size=context_size, device=device)
    decoded = token_to_text(token_ids)
    print(decoded.replace("\n", ""))
    model.train()

def train_model_simple(train_loader, val_loader, device, num_epochs, eval_feq, eval_iter, start_context):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, output_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, output_batch, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if (global_step % eval_feq) == 0:
                tr_loss, vl_loss = evaluate_model(train_loader, val_loader, device, eval_iter)
                train_losses.append(tr_loss)
                val_losses.append(vl_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep{epoch+1} (Step {global_step:06d}): Train {tr_loss:.3f} | Val {vl_loss:.3f}")

        # sample once per epoch
        generate_and_print_sample(start_context, device)

    return train_losses, val_losses, track_tokens_seen

def save_weights_to_zip(model, zip_path="model_weights.zip", file_name="model_weights.pth"):
    """
    Saves model state_dict directly into a zip file without creating a separate .pth file.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)  # reset buffer pointer

    # Write into zip
    with zipfile.ZipFile(zip_path, 'a') as zipf:  # 'a' = append, 'w' = overwrite
        zipf.writestr(file_name, buffer.read())

    print(f"Saved {file_name} directly into {zip_path}")

# --- Main ---
if __name__ == '__main__':
    torch.manual_seed(123)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = GPT(GPT_2_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-4, weight_decay=0.1)

    train_ratio = 0.9
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    train_loader = create_dataloader_v1(
        train_data,
        batch_size=2,
        max_length=GPT_2_config['context_length'],
        stride=GPT_2_config['context_length'],
        shuffle=True,
        drop_last=True,
        num_workers=0
    )
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=GPT_2_config['context_length'],
        stride=GPT_2_config['context_length'],
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    num_epochs = 50
    train_losses, val_losses, track_tokens_seen = train_model_simple(
        train_loader, val_loader, device, num_epochs,
        eval_feq=5, eval_iter=5, start_context="Every effort moves you"
    )
    save_weights_to_zip(model,zip_path="model_weights.zip", file_name="model_weights2.pth")
    



    


    