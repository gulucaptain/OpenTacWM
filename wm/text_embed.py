"""Embed every distinct instruction once with UMT5. usage: text_embed.py WAN_DIR CACHE OUT.pt"""
import json, sys, torch
from transformers import AutoTokenizer, UMT5EncoderModel
wan, cache, out = sys.argv[1:]; T = sorted({e["text"] for s in json.load(open(cache + "/index.json")) for e in s["episodes"]} | {""})
tok = AutoTokenizer.from_pretrained(wan, subfolder="tokenizer"); m = UMT5EncoderModel.from_pretrained(wan, subfolder="text_encoder", torch_dtype=torch.bfloat16).cuda().eval(); R = {}
with torch.inference_mode():
    for t in T: q = tok(t, max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt").to("cuda"); R[t] = m(**q).last_hidden_state[0].half().cpu().clone()
torch.save(R, out); print(len(R), "texts, longest", max(len(v) for v in R.values()))
