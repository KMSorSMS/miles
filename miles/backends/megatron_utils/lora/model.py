"""Multi-LoRA slot operations extending the shared Megatron model execution."""

from argparse import Namespace
from collections.abc import Sequence
from contextlib import nullcontext

from megatron.core.distributed import DistributedDataParallel as DDP

from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.native.checkpoint import NativeAdapterSlots
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer, accumulate_gradients, step_slot_optimizers
from miles.backends.megatron_utils.tinker_model import run_tinker_forward_backward
from miles.utils.types import RolloutBatch


def run_forward_backward(
    args: Namespace,
    batch_id: int,
    model: Sequence[DDP],
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots,
    rollout_data: RolloutBatch,
    *,
    forward_only: bool = False,
) -> dict:
    return run_tinker_forward_backward(
        args,
        batch_id,
        model,
        rollout_data,
        forward_only=forward_only,
        adapter_slots=adapter_slots,
        optimizer=None,
        defer_grad_finalize=False,
        grad_context=nullcontext() if forward_only else accumulate_gradients(model),
    )


def optim_step(
    slot_optimizers: dict[int, SlotOptimizer],
    adam_params_by_slot: dict[int, dict],
) -> dict[int, dict]:
    stepped = {slot: slot_optimizers[slot] for slot in adam_params_by_slot}
    return step_slot_optimizers(stepped, adam_params_by_slot)


def load_slot(
    args: Namespace,
    model: Sequence[DDP],
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots,
    slot: int,
    rank: int,
    alpha: float,
    seed: int | None = None,
) -> SlotOptimizer:
    adapter_slots.init(slot, rank, alpha, seed=seed)
    slot_optimizer = SlotOptimizer(args, model, slot, adapter_slots.slot_parameters(slot), rank=rank)
    slot_optimizer.zero_grads()
    return slot_optimizer


def unload_slot(adapter_slots: BridgeAdapterSlots | NativeAdapterSlots, slot_optimizer: SlotOptimizer) -> None:
    """The caller drops the instance afterwards; its state dies with it."""
    adapter_slots.clear(slot_optimizer.slot)
    slot_optimizer.zero_grads()
