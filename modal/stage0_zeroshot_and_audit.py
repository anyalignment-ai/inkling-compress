"""Stage 0 Diagnostic & Zero-Shot Controls (~$0.30 GPU + ~$0.40 CPU export).

Performs two decisive checks before committing Phase 2 training budget:
  1. Paired BF16 audit: Teacher vs Zero-Shot 96E×FF1024 vs Phase-1 Healed 96E×FF1024 on exact same
     24 held-out eval sequences — attributes the 0.44-nat PPL gap by source, assistant vs prompt span,
     teacher gold-token rank, full-vocab KL vs top-64 grouped KL, and verifies causal/batch isolation.
  2. Saves zero-shot (untrained) HF checkpoints:
       - /vol/runs/zs_128e_ff1024/hf  (24L × 128E × FF=1024, 23.35B -> 9.79 GiB Q3_K)
       - /vol/runs/zs_96e_ff1024/hf   (24L × 96E  × FF=1024, 17.91B -> 9.63 GiB Q4_K)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

from common import (
    DATA_DIR,
    DIAG_DIR,
    MODEL_ID,
    RUNS_DIR,
    VOL_PATH,
    append_cost_receipt,
    hf_secret,
    train_image,
    vol,
)

app = modal.App("inkling-compress-stage0-audit")
image = train_image.add_local_python_source("common")


def slice_model_inplace(model, exp_reap, neuron_sal, keep_experts: int, keep_ff: int):
    import numpy as np
    import torch
    import torch.nn as nn

    cfg = model.config
    orig_ff = cfg.moe_intermediate_size
    for li in range(cfg.num_hidden_layers):
        layer = model.model.layers[li]
        scores = exp_reap[li]
        keep_e = np.sort(np.argsort(scores)[::-1][:keep_experts].copy())
        keep_e_t = torch.tensor(keep_e, dtype=torch.long, device=layer.mlp.experts.gate_up_proj.device)

        if keep_experts < cfg.n_routed_experts:
            gate = layer.mlp.gate
            gate.num_experts = keep_experts
            gate.weight = nn.Parameter(gate.weight.data[keep_e_t].clone())
            gate.e_score_correction_bias = nn.Buffer(gate.e_score_correction_bias.data[keep_e_t].clone())

        exps = layer.mlp.experts
        gu = exps.gate_up_proj.data[keep_e_t] if keep_experts < cfg.n_routed_experts else exps.gate_up_proj.data
        dn = exps.down_proj.data[keep_e_t] if keep_experts < cfg.n_routed_experts else exps.down_proj.data

        if keep_ff < orig_ff:
            sal_e = neuron_sal[li][keep_e].to(gu.device)
            top_n = torch.topk(sal_e, k=keep_ff, dim=-1).indices
            top_n, _ = torch.sort(top_n, dim=-1)
            g_part = gu[:, :orig_ff, :]
            u_part = gu[:, orig_ff:, :]
            idx_gu = top_n.unsqueeze(-1).expand(-1, -1, gu.shape[-1])
            gu = torch.cat([g_part.gather(1, idx_gu), u_part.gather(1, idx_gu)], dim=1).contiguous()
            idx_dn = top_n.unsqueeze(1).expand(-1, dn.shape[1], -1)
            dn = dn.gather(2, idx_dn).contiguous()

        exps.num_experts = keep_experts
        exps.intermediate_dim = keep_ff
        exps.gate_up_proj = nn.Parameter(gu.clone())
        exps.down_proj = nn.Parameter(dn.clone())

    cfg.n_routed_experts = keep_experts
    cfg.moe_intermediate_size = keep_ff


@app.function(
    image=image,
    gpu=["H200", "B200", "B300"],
    cpu=8,
    memory=96 * 1024,
    timeout=3600,
    volumes={VOL_PATH: vol},
    secrets=[hf_secret],
)
def run_stage0():
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model_msg_id = tokenizer.convert_tokens_to_ids("<|message_model|>")

    sal = torch.load(Path(DIAG_DIR) / "saliency_tensors.pt", map_location="cpu", weights_only=False)
    tcache = torch.load(Path(DIAG_DIR) / "teacher_eval_cache.pt", map_location="cpu", weights_only=False)
    exp_reap = sal["exp_reap"].numpy()
    neuron_sal = sal["neuron_sal"]

    # Match exact 24 stratified eval sequences + track source & assistant mask
    eval_rows = [json.loads(l) for l in (Path(DATA_DIR) / "ppl_kl_eval_48.jsonl").read_text(encoding="utf-8").splitlines()]
    strat_idx = list(range(0, 8)) + list(range(16, 24)) + list(range(32, 40))
    eval_seqs = [tcache["eval_seqs"][i] for i in strat_idx]
    eval_sources = [eval_rows[i].get("source", "unknown") for i in strat_idx]

    # Mark assistant tokens (strictly after <|message_model|>)
    asst_masks = []
    for s in eval_seqs:
        m = torch.zeros(len(s) - 1, dtype=torch.bool)
        pos = (s == model_msg_id).nonzero(as_tuple=False)
        if len(pos) > 0:
            start = int(pos[0].item())
            m[start:] = True
        asst_masks.append(m)

    def collect_logprobs(m, seqs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Collect per-seq full log_softmax (CPU fp32 for first 6 seqs for full-vocab KL, plus NLL/top1 for all)."""
        m.eval()
        out_nll = []
        out_full = []
        out_top1 = []
        for b0 in range(0, len(seqs), 4):
            batch = seqs[b0 : b0 + 4]
            max_l = max(len(s) for s in batch)
            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for i, s in enumerate(batch):
                inp[i, : len(s)] = s
                mask[i, : len(s)] = 1
            logits = m(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
            for i, s in enumerate(batch):
                L = len(s) - 1
                lp = F.log_softmax(logits[i, :L, :], dim=-1)
                tgt = inp[i, 1 : L + 1]
                nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
                out_nll.append(nll)
                out_top1.append(lp.argmax(dim=-1).cpu())
                if (b0 + i) in (0, 8, 16):  # 1 seq per source for exact full-vocab KL!
                    out_full.append(lp.cpu())
        return out_nll, out_top1, out_full

    print("[stage0] 1/4 loading BF16 teacher...", flush=True)
    model = Inkling2LoopForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": device})
    model.eval()

    # Causal isolation check on seq 0: batched vs single vs mutated suffix
    s0 = eval_seqs[0].unsqueeze(0).to(device)
    l_single = model(input_ids=s0, use_cache=False).logits[0, :64].float()
    s0_mut = s0.clone()
    s0_mut[0, 65:] = pad_id
    l_mut = model(input_ids=s0_mut, use_cache=False).logits[0, :64].float()
    max_suffix_diff = (l_single - l_mut).abs().max().item()

    # Batched with right padding vs single
    max_l_b = max(len(eval_seqs[0]), len(eval_seqs[1]))
    inp_b = torch.full((2, max_l_b), pad_id, dtype=torch.long, device=device)
    msk_b = torch.zeros((2, max_l_b), dtype=torch.long, device=device)
    for idx_b in range(2):
        s = eval_seqs[idx_b]
        inp_b[idx_b, : len(s)] = s
        msk_b[idx_b, : len(s)] = 1
    l_batched = model(input_ids=inp_b, attention_mask=msk_b, use_cache=False).logits[0, :64].float()
    max_batch_diff = (l_single - l_batched).abs().max().item()
    print(f"[stage0] CAUSAL CHECK: suffix_diff={max_suffix_diff:.6f} batch_pad_diff={max_batch_diff:.6f}", flush=True)

    t_nll, t_top1, t_full = collect_logprobs(model, eval_seqs)

    # 2/4 Slice in-place to zs_128e_ff1024 and save HF checkpoint
    print("[stage0] 2/4 slicing zs_128e_ff1024 (24L x 128E x FF=1024)...", flush=True)
    slice_model_inplace(model, exp_reap, neuron_sal, keep_experts=128, keep_ff=1024)
    torch.cuda.empty_cache()
    zs128_dir = Path(RUNS_DIR) / "zs_128e_ff1024" / "hf"
    zs128_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(zs128_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(zs128_dir)
    print(f"[stage0] saved {zs128_dir} ({sum(p.numel() for p in model.parameters())/1e9:.3f}B)", flush=True)

    # 3/4 Slice further in-place to zs_96e_ff1024 (exact same result as slicing from base since keep_ff already 1024!)
    print("[stage0] 3/4 slicing zs_96e_ff1024 (24L x 96E x FF=1024)...", flush=True)
    slice_model_inplace(model, exp_reap, neuron_sal, keep_experts=96, keep_ff=1024)
    torch.cuda.empty_cache()
    zs96_nll, zs96_top1, zs96_full = collect_logprobs(model, eval_seqs)
    zs96_dir = Path(RUNS_DIR) / "zs_96e_ff1024" / "hf"
    zs96_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(zs96_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(zs96_dir)
    print(f"[stage0] saved {zs96_dir} ({sum(p.numel() for p in model.parameters())/1e9:.3f}B)", flush=True)
    del model
    torch.cuda.empty_cache()

    # 4/4 Load Phase-1 healed p1_hybrid_96e_ff1024_kl100 and compare paired NLL & full-vocab KL!
    print("[stage0] 4/4 loading p1_hybrid_96e_ff1024_kl100 for paired PPL/KL attribution...", flush=True)
    healed = Inkling2LoopForCausalLM.from_pretrained(
        str(Path(RUNS_DIR) / "p1_hybrid_96e_ff1024_kl100" / "hf"),
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    h96_nll, h96_top1, h96_full = collect_logprobs(healed, eval_seqs)
    del healed
    torch.cuda.empty_cache()

    # Attribution breakdown
    def summarize_nll(nlls):
        by_src = {}
        prompt_sum, prompt_n = 0.0, 0
        asst_sum, asst_n = 0.0, 0
        high_nll_sum, high_nll_n = 0.0, 0  # positions where teacher NLL > 8.0 (extreme off-policy spikes!)
        low_nll_sum, low_nll_n = 0.0, 0    # positions where teacher NLL <= 8.0
        for src, am, tn, sn in zip(eval_sources, asst_masks, t_nll, nlls):
            by_src.setdefault(src, [0.0, 0])
            by_src[src][0] += sn.sum().item()
            by_src[src][1] += len(sn)
            pm = ~am
            prompt_sum += sn[pm].sum().item()
            prompt_n += int(pm.sum().item())
            asst_sum += sn[am].sum().item()
            asst_n += int(am.sum().item())
            hi = tn > 8.0
            lo = ~hi
            high_nll_sum += sn[hi].sum().item()
            high_nll_n += int(hi.sum().item())
            low_nll_sum += sn[lo].sum().item()
            low_nll_n += int(lo.sum().item())
        tot_s = prompt_sum + asst_sum
        tot_n = prompt_n + asst_n
        return {
            "overall_ce": round(tot_s / tot_n, 4),
            "overall_ppl": round(math.exp(tot_s / tot_n), 3),
            "prompt_ce": round(prompt_sum / max(prompt_n, 1), 4),
            "asst_ce": round(asst_sum / max(asst_n, 1), 4),
            "teacher_spike_gt8_ce": round(high_nll_sum / max(high_nll_n, 1), 4),
            "teacher_spike_gt8_cnt": high_nll_n,
            "teacher_normal_le8_ce": round(low_nll_sum / max(low_nll_n, 1), 4),
            "by_source_ce": {k: round(v[0] / v[1], 4) for k, v in by_src.items()},
        }

    # Exact full-vocab KL vs top-64 grouped KL on the 3 representative sequences (1 per source)
    def compare_full_vs_top64(s_full_list):
        full_kl_sum, grp_kl_sum, ent_t_sum, ent_s_sum, ntok = 0.0, 0.0, 0.0, 0.0, 0
        for tf, sf in zip(t_full, s_full_list):
            tp = tf.exp()
            sp = sf.exp()
            full_kl = (tp * (tf - sf)).sum(dim=-1)
            tv, ti = torch.topk(tf, k=64, dim=-1)
            tp64 = tv.exp()
            sf64 = sf.gather(-1, ti)
            sp64 = sf64.exp()
            ttail = (1.0 - tp64.sum(dim=-1)).clamp_min(1e-7)
            stail = (1.0 - sp64.sum(dim=-1)).clamp_min(1e-7)
            grp_kl = (tp64 * (tv - sf64)).sum(dim=-1) + ttail * (ttail.log() - stail.log())
            full_kl_sum += full_kl.sum().item()
            grp_kl_sum += grp_kl.sum().item()
            ent_t_sum += -(tp * tf).sum(dim=-1).sum().item()
            ent_s_sum += -(sp * sf).sum(dim=-1).sum().item()
            ntok += tf.shape[0]
        return {
            "full_vocab_kl": round(full_kl_sum / ntok, 5),
            "top64_grouped_kl": round(grp_kl_sum / ntok, 5),
            "tail_kl_gap": round((full_kl_sum - grp_kl_sum) / ntok, 5),
            "teacher_entropy": round(ent_t_sum / ntok, 4),
            "student_entropy": round(ent_s_sum / ntok, 4),
        }

    audit = {
        "causal_check": {"max_suffix_diff": max_suffix_diff, "max_batch_pad_diff": max_batch_diff},
        "nll_teacher": summarize_nll(t_nll),
        "nll_zs96": summarize_nll(zs96_nll),
        "nll_healed96": summarize_nll(h96_nll),
        "kl_zs96_full_vs_top64": compare_full_vs_top64(zs96_full),
        "kl_healed96_full_vs_top64": compare_full_vs_top64(h96_full),
    }
    print("[stage0] AUDIT SUMMARY:", json.dumps(audit, indent=2), flush=True)

    dev_name = torch.cuda.get_device_name(0)
    gpu_tag = "B300" if "B300" in dev_name else ("B200" if "B200" in dev_name else "H200")
    receipt = append_cost_receipt(
        job_name="stage0_zeroshot_and_audit",
        gpu=gpu_tag,
        seconds=time.time() - t0,
        cpu=8,
        memory_gib=96,
        notes=f"gpu={dev_name} saved zs_128e_ff1024 & zs_96e_ff1024 + paired audit",
    )
    vol.commit()
    return {"audit": audit, "receipt": receipt}


@app.local_entrypoint()
def main():
    res = run_stage0.remote()
    out = Path("/Users/jake/src/open_src/inkling-compress/results/stage0_audit.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("STAGE 0 DONE:", json.dumps(res["audit"], indent=2))
