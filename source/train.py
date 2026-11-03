from __future__ import annotations

import json
import time
import jax

import jax.numpy as jnp
import numpy as np
import optax

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from .circuit import forward_quaternion
from .data import Dataset, atomic_path
from .params import CircuitConfig, CircuitParams
from .utils.metric import auc


@dataclass
class FitResult:
    r"""Outcome of the training.

    Attributes:
        params (CircuitParams): circuit parameters.
        val_auc (float): validation AUC of the selected model.
        best_epoch (int): best epoch.
        best_restart (int): best restart.
        history (list): list of dictionaries, one per epoch, each saving the mean loss, gradient norm
            and validation AUC of every restart.
        hyper (dict): training hyperparameters.
        wall_s (float): training wall time in seconds.
    """
    params: CircuitParams
    val_auc: float
    best_epoch: int
    best_restart: int
    history: list = field(default_factory=list)
    hyper: dict = field(default_factory=dict)
    wall_s: float = 0.0

    def save(self, path) -> None:
        model = {"config": self.params.config.to_dict(), "n_params": self.params.config.n_params,
                 "params": self.params.to_json(), "val_auc": self.val_auc, "best_epoch": self.best_epoch,
                 "best_restart": self.best_restart, "history": self.history, "hyper": self.hyper,
                 "wall_s": self.wall_s}
        with atomic_path(path) as tmp:
            tmp.write_text(json.dumps(model, indent=1))

    @classmethod
    def load(cls, path) -> FitResult:
        model = json.loads(Path(path).read_text())
        params = CircuitParams.from_json(CircuitConfig.from_dict(model["config"]), model["params"])
        return cls(params, model["val_auc"], model["best_epoch"], model["best_restart"], model["history"],
                   model["hyper"], model["wall_s"])


def _check_dtype(dtype) -> np.dtype:
    r"""Return `dtype` as a numpy dtype, refusing float64 when JAX would silently truncate it to float32.

    Args:
        dtype: data type of real tensors, float32 or float64.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, got {dtype}")
    if dtype == np.float64 and not jax.config.jax_enable_x64:
        raise ValueError("dtype float64 needs jax.config.update('jax_enable_x64', True)")
    return dtype


def _train_epoch_fn(forward: Callable, optimizer: optax.GradientTransformation, train_set: Dataset,
                    dtype=jnp.float32):
    r"""Jitted training epoch step.

    Args:
        forward (Callable): forward pass.
        optimizer (optax.GradientTransformation): optimizer.
        train_set (Dataset): training set.
        dtype: data type of real tensors.
    """
    pulses = jnp.asarray(train_set.pulses, dtype)
    mass = jnp.asarray(train_set.mass, dtype)
    y = jnp.asarray(train_set.y, dtype)
    w = jnp.asarray(train_set.weights, dtype)

    def loss_fn(params, batch):
        scores = forward(params, pulses[batch], mass[batch], dtype=dtype)
        return jnp.mean(w[batch] * optax.sigmoid_binary_cross_entropy(scores, y[batch]))

    def update(params, state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, (loss, optax.tree.norm(grads))

    def step(carry, batch):
        params, state = carry
        params, state, metrics = jax.vmap(update, in_axes=(0, 0, None))(params, state, batch)
        return (params, state), metrics

    @jax.jit
    def run_epoch(params, state, batches):
        (params, state), (losses, grad_norms) = jax.lax.scan(step, (params, state), batches)
        return params, state, losses.mean(0), grad_norms.mean(0)
    return run_epoch


def _eval_fn(forward: Callable, batch_size: int = 4096, dtype=jnp.float32):
    r"""Jitted validation epoch step, returns circuit output score.

    Args:
        forward (Callable): forward pass.
        batch_size (int): batch size, number of jet per step.
        dtype: data type of real tensors.
    """
    dtype = _check_dtype(dtype)
    forward = partial(forward, dtype=dtype)
    single  = jax.jit(forward)
    batched = jax.jit(jax.vmap(forward, in_axes=(0, None, None)))

    def score(params, inputs, stacked: bool = False, batch_size: int = batch_size):
        f = batched if stacked else single
        params = jax.tree_util.tree_map(lambda v: jnp.asarray(v, dtype), params)
        pulses, mass = np.asarray(inputs.pulses, dtype), np.asarray(inputs.mass, dtype)
        out = [np.asarray(f(params, pulses[i:i + batch_size], mass[i:i + batch_size]))
               for i in range(0, len(inputs), batch_size)]
        return np.concatenate(out, -1).astype(np.float64)
    return score


def _take_restart(params: CircuitParams, restart: int) -> CircuitParams:
    r"""Extract one restart from stacked parameters.

    Args:
        params (CircuitParams): circuit parameters.
        restart (int): index of the restart.
    """
    return jax.tree_util.tree_map(lambda v: np.asarray(v[restart]), params)


def fit(config: CircuitConfig, train_set: Dataset, val_set: Dataset, *, forward: Callable = forward_quaternion,
        epochs: int = 100, batch_size: int = 256, lr: float = 0.02, lr_floor: float = 0.02,
        restarts: int = 8, seed: int = 0, log_freq: int = 1, logger: Callable | None = print,
        dtype=jnp.float32) -> FitResult:
    r"""Run circuit training.

    Args:
        config (CircuitConfig): circuit configuration.
        train_set (Dataset): training set.
        val_set (Dataset): validation set.
        forward (Callable): forward pass, (default `forward_quaternion`).
        epochs (int): number of epochs.
        batch_size (int): batch size, number of jet per step.
        lr (float): learning rate.
        lr_floor (float): the minimum value of the multiplier used to adjust the learning rate in
            the cosine decay learning rate schedule.
        restarts (int): number of restarts.
        seed (int): random seed for parameter initialisation and batch shuffling.
        log_freq (int): logging frequency in epoch number, 0 for none.
        logger (Callable): logging method taking one string, None for silence.
        dtype: data type of the parameters and of the forward pass, float64 needs `jax_enable_x64`.
    """
    # Sanity check
    dtype = _check_dtype(dtype)
    if len(train_set) < batch_size:
        raise ValueError(f"training set ({len(train_set)}) smaller than one batch ({batch_size})")
    if len(np.unique(val_set.y)) < 2:
        raise ValueError("the validation set needs both classes to define an AUC")

    log = logger or (lambda message: None)
    t0 = time.time()

    keys = jax.random.split(jax.random.PRNGKey(seed), restarts)
    params = jax.vmap(lambda key: CircuitParams.init(config, key, dtype))(keys)
    rng = np.random.default_rng(seed)

    steps = len(train_set) // batch_size

    # Optimizer
    optimizer = optax.adam(optax.cosine_decay_schedule(lr, epochs * steps, alpha=lr_floor))
    state = jax.vmap(optimizer.init)(params)    # register parameters

    # Jitted functions
    run_epoch = _train_epoch_fn(forward, optimizer, train_set, dtype)
    score = _eval_fn(forward, dtype=dtype)

    best_auc, best_epoch, best_restart, best_params = -np.inf, None, None, None
    history = []
    for epoch in range(epochs):
        # Shuffle batches
        batches = rng.permutation(len(train_set))[:steps * batch_size].reshape(steps, batch_size)

        # Train step
        params, state, losses, grad_norms = run_epoch(params, state, jnp.asarray(batches))
        losses, grad_norms = np.asarray(losses, np.float64), np.asarray(grad_norms, np.float64)

        # Validation step
        aucs = np.array([auc(val_set.y, s, val_set.weights) if np.isfinite(s).all() else np.nan
                         for s in score(params, val_set, stacked=True)])
        best = int(np.argmax(np.nan_to_num(aucs, nan=-np.inf)))
        if aucs[best] > best_auc:
            best_auc, best_epoch, best_restart = float(aucs[best]), epoch, best
            best_params = _take_restart(params, best)

        # Logging
        history.append({"epoch": epoch,
                        "loss": np.round(losses, 6).tolist(),
                        "grad_norm": np.round(grad_norms, 6).tolist(),
                        "val_auc": np.round(aucs, 5).tolist()})

        width = len(str(epochs))
        if log_freq and (epoch % log_freq == log_freq - 1 or epoch == epochs - 1):
            elapsed = time.time() - t0
            best_at = "-" if best_epoch is None else best_epoch + 1
            log(f"Epoch {epoch + 1:>{width}}/{epochs} │ "
                f"loss {losses.mean():.4f} │ "
                f"validation AUC {aucs[best]:.4f} │ "
                f"best {best_auc:.4f} (epoch {best_at}) │ "
                f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")

        if np.isnan(aucs).all():
            log(f"Epoch {epoch + 1:>{width}}/{epochs}; all restarts diverged, stopping.")
            break

    if best_params is None:
        raise RuntimeError("No restart produced finite validation scores. Try lowering the learning rate.")

    hyper = {"forward": forward.__name__, "epochs": epochs, "batch_size": batch_size, "lr": lr, "lr_floor": lr_floor,
             "restarts": restarts, "seed": seed, "n_train": len(train_set), "n_val": len(val_set),
             "dtype": dtype.name}
    return FitResult(params=best_params.to_numpy(), val_auc=best_auc, best_epoch=best_epoch, best_restart=best_restart,
                     history=history, hyper=hyper, wall_s=time.time() - t0)