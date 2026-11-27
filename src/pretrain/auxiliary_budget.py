"""Accumulate auxiliary gradients, then cap against JEPA at optimizer steps."""
import math
import torch


def partial_order_schedule(epoch, total_epochs, config):
    """Zero-indexed epoch. Auxiliary ramp is independent of the LR schedule."""
    pure = int(config.get('pure_jepa_epochs', 10))
    ramp = int(config.get('direction_ramp_epochs', 10))
    maximum = float(config.get('direction_max_weight', .05))
    start = float(config.get('initial_teacher_momentum', .996))
    slow = float(config.get('slow_teacher_momentum', .999))
    end = float(config.get('final_teacher_momentum', .9995))
    if (pure < 0 or ramp < 1 or maximum < 0 or not math.isfinite(maximum)
            or not 0 <= start <= slow <= end < 1):
        raise ValueError('Invalid partial-order schedule')
    if epoch < pure:
        return dict(direction_weight=0., teacher_momentum=start)
    weight = maximum * min((epoch-pure+1)/ramp, 1.)
    progress = max(0., min((epoch-pure-ramp+1)/max(total_epochs-pure-ramp, 1), 1.))
    momentum = slow + (end-slow)*.5*(1-math.cos(math.pi*progress))
    return dict(direction_weight=weight, teacher_momentum=momentum)


class AuxiliaryGradientBudget:
    """Head gradients are exempt; shared groups use accumulated JEPA norms.

    The reference excludes variance/covariance pressure. Cap before global
    gradient clipping; this is a gradient bound, not an AdamW update guarantee.
    """
    def __init__(self, parameter_groups, auxiliary_parameters, ratio=.1):
        self.ratio = float(ratio)
        if not math.isfinite(self.ratio) or not 0 < self.ratio <= 1:
            raise ValueError('Auxiliary gradient ratio must be in (0,1]')
        auxiliary_ids = {id(p) for p in auxiliary_parameters}
        self.params = [p for g in parameter_groups for p in g['params']]
        if len({id(p) for p in self.params}) != len(self.params):
            raise ValueError('Duplicate optimizer parameters')
        self.groups = []
        offset = 0
        for group in parameter_groups:
            indices = [i for i in range(offset, offset+len(group['params']))
                       if id(self.params[i]) not in auxiliary_ids]
            self.groups.append((group.get('group_name', str(offset)), indices))
            offset += len(group['params'])
        self.exempt = [i for i,p in enumerate(self.params) if id(p) in auxiliary_ids]
        self.shared = [i for _, indices in self.groups for i in indices]
        self.reset()

    def reset(self):
        self.aux = {}
        self.reference = {}

    @staticmethod
    def _add(destination, index, gradient):
        if gradient is not None:
            if index in destination:
                destination[index].add_(gradient.detach())
            else:
                destination[index] = gradient.detach().clone()

    def backward(self, total, auxiliary, reference, divisor=1., active=True):
        if not active:
            (total/divisor).backward()
            return
        ag = torch.autograd.grad(auxiliary/divisor, self.params,
                                 retain_graph=True, allow_unused=True)
        rg = torch.autograd.grad(reference/divisor, [self.params[i] for i in self.shared],
                                 retain_graph=True, allow_unused=True)
        for i, gradient in enumerate(ag):
            self._add(self.aux, i, gradient)
        for i, gradient in zip(self.shared, rg):
            self._add(self.reference, i, gradient)
        ((total-auxiliary)/divisor).backward()

    @torch.no_grad()
    def apply(self, rescale=1.):
        result = {}
        def norm(values, indices):
            terms = [values[i].float().square().sum() for i in indices if i in values]
            return float(torch.stack(terms).sum().sqrt())*rescale if terms else 0.
        for name, indices in self.groups:
            # JEPA-only predictors must not inflate the budget of tokens or
            # encoders actually reached by the direction objective.
            active_indices = [i for i in indices if i in self.aux]
            aux_norm = norm(self.aux, active_indices)
            ref_norm = norm(self.reference, active_indices)
            scale = min(1., self.ratio*ref_norm/max(aux_norm, 1e-30)) if aux_norm else 1.
            products = [(self.aux[i].float()*self.reference[i].float()).sum()
                        for i in active_indices if i in self.reference]
            dot = float(torch.stack(products).sum())*rescale**2 if products else 0.
            prefix = 'direction_budget_'+name
            result.update({prefix+'_before':aux_norm, prefix+'_reference':ref_norm,
                           prefix+'_after':aux_norm*scale, prefix+'_scale':scale,
                           prefix+'_cosine':dot/max(aux_norm*ref_norm,1e-30)})
            for i in indices:
                if i in self.aux:
                    addition = self.aux[i]*(scale*rescale)
                    if self.params[i].grad is None:
                        self.params[i].grad = addition.clone()
                    else:
                        self.params[i].grad.add_(addition)
        for i in self.exempt:
            if i in self.aux:
                addition = self.aux[i]*rescale
                if self.params[i].grad is None:
                    self.params[i].grad = addition.clone()
                else:
                    self.params[i].grad.add_(addition)
        self.reset()
        return result
