"""One formal training segment. Gradient accumulation never crosses an epoch."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import network
from .run_data import (SEED, TRAIN_SIZE, UPDATES, epoch_order, file_sha, now,
                       train_ids, training_pair, update_batch, write_json)


def save_state(run, net, update, signature):
    path = run / "weights" / "training_state.pt"
    tmp = path.with_suffix(".partial")
    state = {
        "update": update, "plan_sha256": signature,
        "lora": network.lora_state(net), "optimizer": net.optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
    }
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_state(path, net, signature):
    state = torch.load(path, weights_only=False, map_location="cpu")
    if state["plan_sha256"] != signature or len(state["optimizer"]["state"]) != len(net.parameters):
        raise ValueError("Checkpoint does not contain this run's full training state")
    network.restore_lora(net, state["lora"])
    net.optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    return int(state["update"])


def train_segment(run, end):
    from .supervisor import ensure_plan, verify_gate, verify_evaluation
    from . import protocol
    from .run_data import codec_prompts, plan_codec
    plan = ensure_plan(run)
    verify_gate(run)
    codec = plan_codec(plan)
    if end not in (32, UPDATES, 2 * UPDATES, 3 * UPDATES):
        raise ValueError("Unexpected stopping update")
    previous_eval = {UPDATES: 32, 2 * UPDATES: UPDATES, 3 * UPDATES: 2 * UPDATES}.get(end)
    if previous_eval:
        verify_evaluation(run, previous_eval, protocol.load_protocol())
    if end == 3 * UPDATES:
        from .run_data import load_json
        if load_json(run / "third_epoch_decision.json")["allow"] is not True:
            raise ValueError("Frozen validation criteria did not authorize a third epoch")
    weights = run / "weights"
    weights.mkdir(exist_ok=True)
    signature = file_sha(run / "plan.json")
    ids = train_ids()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    positive, negative = codec_prompts(codec)
    net = network.build_training(seed=SEED, prompt=positive, negative_prompt=negative)
    checkpoint = weights / "training_state.pt"
    step = load_state(checkpoint, net, signature) if checkpoint.exists() else 0
    if step > end or step < (previous_eval or 0):
        raise ValueError("Recovery state is outside the expected segment")
    epoch = None
    while step < end:
        next_epoch, batch_index = divmod(step, UPDATES)
        next_epoch += 1
        if epoch != next_epoch:
            epoch = next_epoch
            order = epoch_order(ids, epoch)
        buildings = update_batch(order, batch_index)
        tic = time.perf_counter()
        net.optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.
        for offset, building in enumerate(buildings):
            pair = training_pair(run, building, net.vae, codec)
            seed = SEED + (epoch - 1) * TRAIN_SIZE + batch_index * 4 + offset
            loss = network.flow_loss(net, pair["target"], pair["active"], seed=seed)
            if loss.numel() != 1 or not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training objective at building {building}")
            (loss / len(buildings)).backward()
            batch_loss += float(loss.detach().cpu()) / len(buildings)
        if not all(p.grad is not None for p in net.parameters):
            raise RuntimeError(f"Disconnected VACE gradient at update {step + 1}")
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters, 1., error_if_nonfinite=True))
        if batch_loss > 0 and grad == 0:
            raise RuntimeError(f"Positive objective with zero VACE gradient at update {step + 1}")
        net.optimizer.step()
        step += 1
        record = {"time": now(), "update": step, "epoch": epoch, "buildings": buildings,
                  "sample_count_in_epoch": min((batch_index + 1) * 4, TRAIN_SIZE),
                  "flow_loss": batch_loss, "gradient_norm_before_clip": grad,
                  "seconds": round(time.perf_counter() - tic, 3),
                  "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        # The durable state, not the append-only worker log, defines recovery.
        if step == 1 or step % 10 == 0 or step == end:
            write_json(run / "train_progress.json", record)
        if step == 1:
            write_json(run / "first_formal_update.json", record)
        print(json.dumps(record), flush=True)
        if step == 1 or step % 100 == 0 or step == end:
            save_state(run, net, step, signature)
    delta = weights / f"update_{end:05}.safetensors"
    network.save_lora(net, delta, end)
    write_json(run / "stages" / f"train_{end}.json",
               {"update": end, "time": now(), "delta_sha256": file_sha(delta),
                "plan_sha256": signature, "training_buildings_per_epoch": TRAIN_SIZE})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    train_segment(args.run, args.end)
