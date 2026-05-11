from __future__ import annotations
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM


KEY_LRS=(12, 16, 20, 24)
SPEC_LRS = (16,20,24)
WIN = 64
NEIG=8


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B",torch_dtype=torch.float16)
LM_HEAD_WEIGHT = model.lm_head.weight.detach().clone().to(torch.float16).to(DEVICE)
del model



def last_real_index(attention_mask):
    return int(attention_mask.nonzero(as_tuple=False)[-1].item())



def tail_indices(attention_mask,k):
    real = attention_mask.nonzero(as_tuple = False).squeeze(-1)
    return real[-k :]



def baseline_features(hs,attention_mask):
    last_idx  = last_real_index(attention_mask)
    tail_idx = tail_indices(attention_mask, WIN)

    last_tok = hs[list(KEY_LRS),last_idx,:]
    va = last_tok.flatten()


    tail_tokens=hs[:,tail_idx,:]
    tail_mean = tail_tokens[list(KEY_LRS)].mean(dim=1)
    vb = tail_mean.flatten()


    traj = hs[:,last_idx,:]
    norms = traj.norm(dim = -1)
    a = traj[:-1]
    b=traj[1:]

    cos = (a*b).sum(dim=-1)/(a.norm(dim=-1)*b.norm(dim=-1)+1e-9)
    mx = traj.abs().max(dim=-1).values
    vc = torch.cat([norms,cos, mx],dim=0)
    return torch.cat([va,vb, vc], dim=0)


def eigenscore_features(hs,attention_mask):
    tail_idx = tail_indices(attention_mask,WIN)
    k = tail_idx.numel()
    out=[]

    for lyr in SPEC_LRS:
        x = hs[lyr,tail_idx,:]
        x = x- x.mean(dim=0,keepdim=True)

        gram = (x @ x.t())/max(k-1,1)
        eigvals = torch.linalg.eigvalsh(gram).clamp(min=1e-9)
        es = torch.sort(eigvals,descending=True).values

        top = es[:NEIG]
        if top.numel()<NEIG:
            top = F.pad(top,(0,NEIG-top.numel()),value=1e-9)
        lt = top.log()

        ls = es.sum().clamp(min=1e-9).log()
        ld = lt.sum()
        out.append(torch.cat([lt,ls.unsqueeze(0),ld.unsqueeze(0)]))
    return torch.cat(out,dim=0)



def coherence_features(hs,attention_mask):
    tail_idx = tail_indices(attention_mask, WIN)
    k = tail_idx.numel()
    x = hs[24,tail_idx,:]
    nrm  = x.norm(dim=-1,keepdim=True).clamp(min = 1e-9)
    xn = x/nrm
    last=xn[-1]

    offsets = [2,4,8,16,32]
    cof = []
    for off in offsets:
        if k>off:
            cof.append(float((xn[-1]*xn[-1-off]).sum()))
        else:
            cof.append(0.0)

    cl = (xn*last.unsqueeze(0)).sum(dim=-1)

    if k > 1:
        pw_mat = xn @ xn.t()
        mask=~torch.eye(k,dtype=torch.bool)
        od = pw_mat[mask]
        pw_mean=float(od.mean())
        pw_std = float(od.std())
    else:
        pw_mean,pw_std = 0.0,0.0

    gram = (x @ x.t())/max(k-1,1)
    eigs = torch.linalg.eigvalsh(gram).clamp(min=1e-9)
    edim = float(eigs.sum()/eigs.max())

    slen = float(int(attention_mask.sum().item()))

    return torch.cat([
        torch.tensor(cof,dtype=torch.float32),
        torch.tensor([float(cl.mean()), float(cl.std() if k>1 else 0.0), float(cl.min()),float(cl.max()), pw_mean,pw_std, edim,slen], dtype = torch.float32),
    ],dim=0)


def logit_lens_features(hs,attention_mask):
    W = LM_HEAD_WEIGHT
    last_idx = last_real_index(attention_mask)
    lpl = hs[1:25,last_idx, :].to(W.dtype).to(W.device)
    logits = (lpl @ W.t()).float()
    log_p=F.log_softmax(logits,dim=-1)
    p = log_p.exp()
    mxlp = log_p.max(dim=-1).values
    ent = -(p*log_p).sum(dim=-1)
    return torch.cat([mxlp.cpu(),ent.cpu()],dim=0)



def aggregate(hidden_states, attention_mask):
    hs = hidden_states.float().cpu()
    mask = attention_mask.cpu()

    base=baseline_features(hs,mask)
    eig = eigenscore_features(hs,mask)
    coh = coherence_features(hs, mask)
    lens=logit_lens_features(hs,mask)
    return torch.cat([base,eig,coh,lens], dim=0)


def extract_geometric_features(hidden_states,attention_mask):
    return torch.zeros(0)


def aggregation_and_feature_extraction(hidden_states,attention_mask,use_geometric=False):
    agg_features = aggregate(hidden_states,attention_mask)
    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features,geo_features],dim=0)
    return agg_features
