import gc
import time

import torch

from arabic_gpt.config import make_config
from arabic_gpt.model import ArabicGPT
from arabic_gpt.tokenization import padded_vocab

cfg = make_config('t4', '/content/bench')
mc = cfg.model
mc.vocab_size = padded_vocab(32768, 64)
print('params', ArabicGPT(mc).num_params())
device = 'cuda'
dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print('dtype', dt, 'bf16_supported', torch.cuda.is_bf16_supported())


def bench(micro):
    torch.manual_seed(0)
    model = ArabicGPT(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randint(0, mc.vocab_size, (micro, mc.block_size), device=device)
    y = torch.randint(0, mc.vocab_size, (micro, mc.block_size), device=device)
    ctx = torch.autocast('cuda', dtype=dt)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # warmup
    for _ in range(2):
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.time()
    steps = 8
    for _ in range(steps):
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    sec = time.time() - t0
    tok_s = micro * mc.block_size * steps / sec
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f'micro={micro:>2}  {tok_s:,.0f} tok/s  peak={peak:.2f} GiB  sec/step={sec/steps:.3f}')
    del model, opt, x, y
    gc.collect(); torch.cuda.empty_cache()


for micro in (4, 8, 16, 24):
    try:
        bench(micro)
    except RuntimeError as e:
        print(f'micro={micro} FAILED: {type(e).__name__}: {str(e)[:200]}')
        gc.collect(); torch.cuda.empty_cache()
