"""Epoch-wise linear learning-rate warmup followed by cosine decay."""
import math


def scheduled_dino_edge_hard_fraction(epoch, config):
    """First hold_epochs use easy pairs; next ramp_epochs admit hard groups.

    Epoch is zero-based: hold30/ramp70 gives none for epochs1..30,
    1/70 at epoch31, 100% at epoch100, and 100% thereafter.
    """
    if not isinstance(config, dict):
        raise ValueError('DINO edge curriculum must be a schedule dictionary')
    hold = config.get('hold_epochs', 30)
    ramp = config.get('ramp_epochs', 70)
    for name, value, minimum in (('epoch', epoch, 0), ('hold_epochs', hold, 0),
                                  ('ramp_epochs', ramp, 1)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value != int(value) or value < minimum):
            raise ValueError('Invalid DINO edge curriculum ' + name)
    if set(config) - {'hold_epochs', 'ramp_epochs'}:
        raise ValueError('Unknown DINO edge curriculum schedule keys')
    return min(max((epoch + 1 - hold) / ramp, 0.), 1.)


def cosine_teacher_context_weight(epoch, total_epochs, start=0., end=1., hold_epochs=0):
    """Zero-indexed epochs; optional first N whole epochs held at start.

    With a hold, epoch N+1 is the first cosine step and the final epoch is
    exactly end. With no hold, preserve the historical first=start calendar.
    """
    if (epoch < 0 or total_epochs < 2 or
            not all(math.isfinite(float(x)) for x in (epoch, total_epochs, start, end))
            or not 0. <= start <= end <= 1.):
        raise ValueError('Invalid teacher residual cosine schedule')
    if (not math.isfinite(float(hold_epochs)) or hold_epochs != int(hold_epochs)
            or not 0 <= hold_epochs < total_epochs):
        raise ValueError('Invalid teacher residual hold duration')
    if hold_epochs:
        progress = min(max((float(epoch) + 1 - hold_epochs)
                           / (total_epochs - hold_epochs), 0.), 1.)
    else:
        progress = min(float(epoch) / (total_epochs - 1), 1.)
    return float(start + (end - start) * .5 * (1. - math.cos(math.pi * progress)))


def scheduled_teacher_mmg_residual_weight(epoch, total_epochs, config):
    """Teacher-only coefficient of post-GNN context in LN(pre + alpha*post)."""
    if not isinstance(config, dict) or config.get('mode', 'cosine') != 'cosine':
        raise ValueError('Teacher MMG residual schedule requires mode=cosine')
    if set(config) - {'mode', 'start', 'end', 'hold_epochs'}:
        raise ValueError('Unknown teacher MMG residual schedule keys')
    start, end = config.get('start', .05), config.get('end', .5)
    hold = config.get('hold_epochs', 0)
    for name, value in (('start', start), ('end', end)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError('Invalid teacher MMG residual ' + name)
    for name, value, minimum in (('epoch', epoch, 0), ('total_epochs', total_epochs, 2),
                                  ('hold_epochs', hold, 0)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value != int(value) or value < minimum):
            raise ValueError('Invalid teacher MMG residual ' + name)
    return cosine_teacher_context_weight(epoch, total_epochs, start, end, hold)


def scheduled_spectral_anchor_angles(epoch, config):
    """Cosine geodesic rotation schedule for SOSA (node_theta, edge_theta).

    Zero-indexed epoch, one-indexed start_epoch. Holds at *_start before
    start_epoch, smoothly rotates along cosine to *_end over ramp_epochs,
    and holds at *_end thereafter.
    """
    if not isinstance(config, dict):
        raise ValueError('spectral_anchor_schedule must be a dictionary')
    start_ep = int(config.get('start_epoch', 21))
    ramp = int(config.get('ramp_epochs', 120))
    n0 = float(config.get('node_start', 0.08))
    n1 = float(config.get('node_end', 0.85))
    e0 = float(config.get('edge_start', 0.08))
    e1 = float(config.get('edge_end', 1.05))
    if epoch < 0 or start_ep < 1 or ramp < 1:
        raise ValueError('Invalid spectral_anchor_schedule epochs')
    for val in (n0, n1, e0, e1):
        if not math.isfinite(val) or not 0.0 < val < 0.5 * math.pi:
            raise ValueError('Spectral anchor angles must lie strictly in (0, pi/2)')
    if epoch + 1 < start_ep:
        return n0, e0
    progress = min(max((epoch + 1 - start_ep) / max(ramp - 1, 1), 0.0), 1.0)
    blend = 0.5 * (1.0 - math.cos(math.pi * progress))
    return n0 + (n1 - n0) * blend, e0 + (e1 - e0) * blend


def scheduled_barlow_weights(epoch, config, base_weights):
    """One-indexed onset, updating only Object/Edge alignment weights.

    An absent schedule preserves the original behavior. The caller passes
    these weights into loss_views so disabled Barlow/DINO heads are not executed.
    """
    weights = dict(base_weights)
    if config is None:
        return weights
    factor = scheduled_direction_weight(epoch, dict(config, max_weight=1.))
    for key in ('object', 'edge'):
        weights[key] = float(base_weights.get(key, 1.)) * factor
    for key in ('object_raw_dino', 'edge_raw_dino', 'prototype_balance'):
        if key in base_weights:
            weights[key] = float(base_weights[key]) * factor
    return weights


def learning_rate_scale(epoch, total_epochs, warmup_epochs=0):
    if total_epochs < 1 or not 0 <= warmup_epochs < total_epochs or epoch < 0:
        raise ValueError('Invalid training/warmup duration')
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs - 1, 1)
    return .5 * (1 + math.cos(math.pi * min(progress, 1.)))


def scheduled_direction_weight(epoch, config, control=None):
    """Zero-indexed epoch, one-indexed start_epoch; runtime auto/off switch.

    start_epoch=101 means EXACTLY epochs1..100 have zero auxiliary weight.
    Returning to auto catches up with the configured calendar ramp.
    """
    start = int(config.get('start_epoch', 101))
    ramp = int(config.get('ramp_epochs', 10))
    maximum = float(config.get('max_weight', .05))
    mode = (control or {}).get('mode', 'auto')
    if epoch < 0 or start < 1 or ramp < 1 or not math.isfinite(maximum) or maximum < 0:
        raise ValueError('Invalid delayed direction schedule')
    if mode not in ('auto', 'off'):
        raise ValueError('Direction control mode must be auto or off')
    if mode == 'off' or epoch + 1 < start:
        return 0.
    return maximum * min((epoch + 2 - start) / ramp, 1.)
