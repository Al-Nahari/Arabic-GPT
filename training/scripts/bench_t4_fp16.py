import gc
import time

import torch

from arabic_gpt.config import make_config
from arabic_gpt.model import ArabicGPT
from arabic_gpt.tokenization import padded_vocab

cfg = make_config('t4', '/content/bench')
mc = cfg.model
mc.vocab_size = padded_vocab(32768, 64)
print('gpu', torch.cuda.get_device_name(0), 'cap', torch.cuda.get_device_capability(0),
      'bf16_supported', torch.cuda.is_bf16_supported(), 'torch', torch.__version__)
device = 'cuda'


def bench(micro, dt, steps=6):
    torch.manual_seed(0)
    model = ArabicGPT(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=(dt == torch.float16))
    x = torch.randint(0, mc.vocab_size, (micro, mc.block_size), device=device)
    y = torch.randint(0, mc.vocab_size, (micro, mc.block_size), device=device)
    ctx = torch.autocast('cuda', dtype=dt)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        with ctx:
            _, loss = model(x, y)
        (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        with ctx:
            _, loss = model(x, y)
        (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    sec = time.time() - t0
    tok_s = micro * mc.block_size * steps / sec
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f'{str(dt).split(".")[-1]:>8} micro={micro:>2}  {tok_s:,.0f} tok/s  peak={peak:.2f} GiB  sec/step={sec/steps:.3f}', flush=True)
    del model, opt, x, y, scaler
    gc.collect(); torch.cuda.empty_cache()


for dt in (torch.float16, torch.bfloat16):
    for micro in (4, 8):
        try:
            bench(micro, dt)
        except RuntimeError as e:
            print(f'{dt} micro={micro} FAILED: {type(e).__name__}: {str(e)[:160]}', flush=True)
            gc.collect(); torch.cuda.empty_cache()
