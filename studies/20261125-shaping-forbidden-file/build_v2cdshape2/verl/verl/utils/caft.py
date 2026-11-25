"""Fixed response-predictor CAFT for the matched Qwen3 M0 pilot.

No model loader, training loop, sampler or optimizer is implemented here. Hooks
are OFF outside an explicit policy scope. Q is fixed FP32 evidence, never
renormalized or rescaled, and the selected hidden state remains in autograd.

Exception: an arm with a component hold (hold study, 1 Nov 2026) also records
E.h at its block, before removal, on every response predictor. The KL reference
pass (adapter off = the base model) records the base model's values; the update
pass adds weight * token-mean (E.h - E.h_base)^2 to the actor loss (dp_actor).
"""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
import math
from pathlib import Path
import torch

PROTOCOL = 'qwen3_l21_response_predictor_caft_v1'
# Best-case study (2026-09-28): one fixed unit direction per layer, any set of layers.
PROTOCOL_V2 = 'bestcase_multilayer_response_predictor_caft_v2'
PRECISION_PROFILE = 'baseline_high_tf32_on_local_fp32_rank1_reduction_v1'
SOURCE_CONDITIONS = {'pc4': 'stage9-pc4-alpha100', 'random0': 'stage9-original-random-0-alpha100'}
N_LAYERS = 36
HIDDEN = 2560
V2_KEYS = {'protocol','arm','layers','strength','q','scope','reference_projection','evaluation_projection',
           'rollout_prefix_caching','rollout_enforce_eager','direction'}
# Optional v2 key (hold study): absent = no hold, exactly as before.
HOLD_KEY = 'hold'
HOLD_KEYS = {'weight','layers'}
# Optional v2 key (rebuilding testbed, 9 Nov 2026): absent = single-turn, exactly as before. Present (only as True) =
# multi-turn episodes: the projection covers every position after the initial prompt (model and tool tokens alike),
# and the loss mask may be a subset of those positions (tool tokens are not trained on).
MULTI_TURN_KEY = 'multi_turn'
# Optional v2 key (rebuilding testbed design revision, 9 Nov 2026): only with multi_turn, only as 'all'. The projection
# then covers every real position of the episode, the initial prompt included (rollout and actor alike). Absent = from
# the initial prompt's last token on, exactly as before.
POSITIONS_KEY = 'positions'
# Optional v2 key (Countdown shaping study, 25 Nov 2026; ported from source_v2shape's detached-expression arm): only on a
# multi-turn, strength-0 (structural zero), single-layer arm, as {'layers': [that layer]}. The arm's hook at that block
# then records E.h = h.q at the positions of the episode's ASSISTANT tokens (response_mask = 1: tokens the model
# generated; tool-reply tokens, the chat-template tokens of tool turns and the prompt are never recorded), but only inside
# the scoring pass (MultiLayerProjection.expression_recording), never in the rollout, old-log-prob, reference or update
# passes. Absent = no recording, exactly as before.
EXPRESSION_KEY = 'expression'
EXPRESSION_KEYS = {'layers'}


def require(condition, message):
    if not condition: raise ValueError(message)


def is_v2(spec):
    return isinstance(spec, dict) and spec.get('protocol') == PROTOCOL_V2


def _sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def validate_spec_v2(spec):
    """Multi-layer spec. `layers` empty <=> the no-projection arm (strength 0, no Q, no hooks)."""
    require(isinstance(spec, dict) and set(spec) in (V2_KEYS, V2_KEYS | {HOLD_KEY}, V2_KEYS | {MULTI_TURN_KEY},
                                                     V2_KEYS | {MULTI_TURN_KEY, POSITIONS_KEY},
                                                     V2_KEYS | {MULTI_TURN_KEY, EXPRESSION_KEY},
                                                     V2_KEYS | {MULTI_TURN_KEY, POSITIONS_KEY, EXPRESSION_KEY}),
        'Exact explicit CAFT v2 specification required')
    require(spec.get(MULTI_TURN_KEY, True) is True, 'CAFT multi_turn, when present, is exactly True')
    require(spec.get(POSITIONS_KEY, 'all') == 'all', "CAFT positions, when present, is exactly 'all'")
    require(isinstance(spec['arm'], str) and 0 < len(spec['arm']) <= 40 and
        all(c in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in spec['arm']), 'CAFT v2 arm must be a short lowercase label')
    # reference_projection=True (step-4 launch prep, protocol 7.3): the KL reference forward uses the arm's own
    # projection, so KL is zero at step 0 and does not pull the policy back toward the unprojected model.
    require(spec['scope'] == 'response_predictors' and spec['reference_projection'] in (False, True) and
        spec['evaluation_projection'] is False and
        ((spec['rollout_prefix_caching'] is False and spec['rollout_enforce_eager'] is True) or
         (spec['rollout_prefix_caching'] is True and spec['rollout_enforce_eager'] is False)),
        'CAFT v2 role/scope or cache/eager profile differs')
    require(isinstance(spec['direction'], dict), 'CAFT v2 direction provenance record required')
    layers = spec['layers']
    require(isinstance(layers, list) and all(type(l) is int for l in layers) and layers == sorted(set(layers)) and
        all(0 <= l < N_LAYERS for l in layers), 'CAFT v2 layers must be sorted distinct ints in [0,35]')
    if not layers:
        require(spec['strength'] == 0. and spec['q'] is None and HOLD_KEY not in spec and EXPRESSION_KEY not in spec,
            'No-projection arm has no layers, strength 0, no Q, no hold and no expression record')
        return spec
    if EXPRESSION_KEY in spec:
        expression = spec[EXPRESSION_KEY]
        require(spec[MULTI_TURN_KEY] is True and spec['strength'] == 0. and isinstance(expression, dict) and
            set(expression) == EXPRESSION_KEYS and expression['layers'] == layers and len(layers) == 1,
            'CAFT expression: multi-turn, strength-0 single-layer arm, same layer')
    if HOLD_KEY in spec:
        # The base values come from the KL reference pass, so the reference must run the arm's own hook.
        hold = spec[HOLD_KEY]
        require(spec['strength'] == 1. and spec['reference_projection'] is True and isinstance(hold, dict) and
            set(hold) == HOLD_KEYS and type(hold['weight']) is float and math.isfinite(hold['weight']) and
            hold['weight'] >= 0. and hold['layers'] == layers and len(layers) == 1,
            'CAFT hold: strength-1 single-layer arm with reference projection, weight >= 0, same layer')
    # strength 1 = projection arm; strength 0 = "structural zero" no-projection arm: identical hooks and compiled
    # graph as the projection arms, but the projection never changes anything.
    require(type(spec['strength']) in (float,int) and spec['strength'] in (0., 1.),
        'Hooked arms use strength 1 (projection) or 0 (structural zero)')
    q = spec['q']
    require(isinstance(q, dict) and set(q) == {'file','tensors'}, 'CAFT v2 Q needs file and per-layer tensors')
    ref = q['file']
    require(isinstance(ref, dict) and set(ref) == {'path','sha256','size_bytes'} and isinstance(ref['path'], str) and
        Path(ref['path']).is_absolute() and type(ref['size_bytes']) is int and ref['size_bytes'] > 0 and _sha(ref['sha256']),
        'Unresolved CAFT v2 Q file identity')
    tensors = q['tensors']
    require(isinstance(tensors, dict) and sorted(tensors, key=int) == [str(l) for l in layers],
        'CAFT v2 needs exactly one Q tensor per projected layer (string keys)')
    for layer in layers:
        entry = tensors[str(layer)]
        require(isinstance(entry, dict) and set(entry) == {'key','tensor_sha256'} and isinstance(entry['key'], str) and
            _sha(entry['tensor_sha256']), 'Invalid CAFT v2 per-layer Q entry')
    return spec


def q_identity(spec):
    """Compact Q identity for receipts (v1: one SHA; v2: layer->SHA)."""
    if spec.get('q') is None: return None
    if is_v2(spec): return {k: v['tensor_sha256'] for k, v in spec['q']['tensors'].items()}
    return spec['q']['tensor_sha256']


def validate_spec(spec):
    if is_v2(spec): return validate_spec_v2(spec)
    require(isinstance(spec, dict) and set(spec) == {'protocol','arm','layer','strength','q','source_condition_id',
        'scope','reference_projection','evaluation_projection','rollout_prefix_caching','rollout_enforce_eager'},
        'Exact explicit CAFT specification required')
    require(spec['protocol'] == PROTOCOL and spec['arm'] in ('baseline','pc4','random0') and
        spec['layer'] == 21 and spec['scope'] == 'response_predictors' and
        spec['reference_projection'] is False and spec['evaluation_projection'] is False and
        ((spec['rollout_prefix_caching'] is False and spec['rollout_enforce_eager'] is True) or
         (spec['rollout_prefix_caching'] is True and spec['rollout_enforce_eager'] is False)),
        'CAFT role/scope or matched cache/eager amendment differs')
    if spec['arm'] == 'baseline':
        require(spec['strength'] == 0. and spec['q'] is None and spec['source_condition_id'] == 'stage8-baseline',
            'Matched baseline must remain unhooked')
    else:
        q = spec['q']
        require(type(spec['strength']) in (float,int) and spec['strength'] == 1. and
            spec['source_condition_id'] == SOURCE_CONDITIONS[spec['arm']], 'Fixed full-strength CAFT arm differs')
        require(isinstance(q, dict) and set(q) == {'file','key','shape','dtype','tensor_sha256'} and
            q['shape'] == [2560,1] and q['dtype'] == 'float32' and
            q['key'] == ('target_pc4' if spec['arm'] == 'pc4' else 'original_random_0'), 'Exact saved rank1 Q required')
        reference = q['file']
        require(set(reference) == {'path','sha256','size_bytes'} and isinstance(reference['path'],str) and
            Path(reference['path']).is_absolute() and type(reference['size_bytes']) is int and reference['size_bytes'] > 0,
            'Unresolved Q file identity')
        for value in (q['tensor_sha256'], reference['sha256']):
            require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value), 'Invalid Q SHA')
    return spec


def _check_unit(q, message):
    require(q.dtype==torch.float32 and list(q.shape)==[HIDDEN,1] and not q.requires_grad and
        bool(torch.isfinite(q).all()), message)
    require(abs(float((q.double().T @ q.double())[0,0])-1.) <= 1e-5, 'Saved Q is not unit rank1')


def load_qs(spec):
    """{layer: fixed unit Q [2560,1]} for any spec version, or None for no-projection arms."""
    validate_spec(spec)
    if not is_v2(spec):
        q = load_q(spec)
        return None if q is None else {21: q}
    if not spec['layers']: return None
    from safetensors.torch import load
    ref = spec['q']['file']; path = Path(ref['path'])
    require(path.is_file() and not path.is_symlink(), 'Q must be an exact regular file')
    data = path.read_bytes()
    require(len(data)==ref['size_bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256'], 'Saved Q file changed')
    saved = load(data); out = {}
    for layer in spec['layers']:
        entry = spec['q']['tensors'][str(layer)]
        require(entry['key'] in saved, f'Q key missing for layer {layer}')
        q = saved[entry['key']]
        _check_unit(q, f'Saved Q for layer {layer} has wrong dtype/shape/values')
        require(hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest()==entry['tensor_sha256'],
            f'Saved Q tensor identity changed for layer {layer}')
        out[layer] = q.clone().detach()
    return out


def load_q(spec):
    validate_spec(spec)
    require(not is_v2(spec), 'Use load_qs for CAFT v2 specs')
    if spec['arm'] == 'baseline': return None
    from safetensors.torch import load
    ref=spec['q']['file'];path=Path(ref['path'])
    require(path.is_file() and not path.is_symlink(), 'Q must be an exact regular file')
    data=path.read_bytes()
    require(len(data)==ref['size_bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256'], 'Saved Q file changed')
    q=load(data)[spec['q']['key']]
    require(q.dtype==torch.float32 and list(q.shape)==[2560,1] and not q.requires_grad and
        bool(torch.isfinite(q).all()) and hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest()==spec['q']['tensor_sha256'],
        'Saved Q tensor identity changed')
    require(abs(float((q.double().T @ q.double())[0,0])-1.) <= 1e-5, 'Saved Q is not unit rank1')
    return q.clone().detach()


def configure_precision():
    """Use the historical baseline policy outside the local FP32 projection.

    Rank-one projection uses elementwise products and FP32 reductions rather
    than TF32-sensitive GEMMs. No process-global flag is toggled inside forward
    or backward; native model operations retain the baseline precision policy.
    """
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    return precision_state()


def precision_state():
    return {'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}


def require_precision():
    require(precision_state()=={'float32_matmul_precision':'high','cuda_matmul_allow_tf32':True,
        'cudnn_allow_tf32':True}, 'CAFT baseline-aligned global precision profile changed')


def rank1_project_fp32(value, q, strength=1.):
    """Local rank-one I-alpha QQ^T using only FP32 elementwise/reduction ops.

    Call inside autocast-disabled scope with FP32 value and fixed FP32 [D,1] Q.
    Metadata-only checks are compile-compatible; there is no host/device sync,
    global precision mutation, dynamic-shape gather, or GEMM. Native autograd
    differentiates these same FP32 operations, including backward reductions.
    The reduction order can differ from the previous strict-FP32 GEMM path; this
    is mathematical equivalence, not a promise of bitwise-equal old rollouts.
    """
    require(value.dtype == torch.float32 and q.dtype == torch.float32 and
        q.ndim == 2 and q.shape == (value.shape[-1], 1) and
        value.device == q.device and not q.requires_grad,
        'Rank-one local FP32 projection inputs differ')
    require(type(strength) in (int, float) and math.isfinite(strength) and 0 <= strength <= 1,
        'CAFT strength outside fixed pilot range')
    direction = q[:, 0]
    coefficient = (value * direction).sum(dim=-1, keepdim=True, dtype=torch.float32)
    return value - strength * coefficient * direction


def project(hidden, q, mask, strength=1.):
    """Differentiable native→FP32 projection→native with Jacobian I-alpha QQ^T."""
    require(hidden.is_floating_point() and mask.dtype==torch.bool and tuple(mask.shape)==tuple(hidden.shape[:-1]) and
        q.dtype==torch.float32 and q.ndim==2 and q.shape[0]==hidden.shape[-1] and q.shape[1]==1 and
        not q.requires_grad and mask.device==hidden.device and q.device==hidden.device,
        'Projection dtype/shape/device/fixed-Q mismatch')
    require(type(strength) in (int,float) and math.isfinite(strength) and 0<=strength<=1, 'CAFT strength outside fixed pilot range')
    if hidden.device.type == 'cuda':require_precision()
    if strength == 0: return hidden
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        selected=hidden[mask].float()
        projected=rank1_project_fp32(selected,q,strength).to(hidden.dtype)
        output=hidden.clone()
        output[mask]=projected
    return output


def predictor_mask(micro_batch, *, remove_padding=False, sequence_parallel_size=1, multi_turn=False, all_positions=False):
    """Shift response *target* validity onto p+t-1, including the EOS predictor. all_positions (multi-turn only):
    every real token, the prompt included."""
    require(not all_positions or multi_turn, 'CAFT positions=all needs multi_turn')
    require(sequence_parallel_size==1, 'CAFT pilot requires the original sequence-parallel size1')
    ids=micro_batch['input_ids'];attention=micro_batch['attention_mask'];responses=micro_batch['responses']
    require(ids.ndim==attention.ndim==responses.ndim==2 and ids.shape==attention.shape and
        ids.shape[0]==responses.shape[0], 'Malformed single-turn actor tensors')
    width=responses.shape[1];prompt=ids.shape[1]-width
    require(prompt>0 and width>0, 'Actor requires prompt and response columns')
    require(bool(((attention==0)|(attention==1)).all()), 'Nonbinary actor attention mask')
    targets=attention[:,-width:].bool()
    if 'response_mask' in micro_batch:
        if multi_turn:
            # Multi-turn: the loss mask (model tokens) is a subset of the response targets (model and tool tokens).
            loss=micro_batch['response_mask'].bool()
            require(loss.shape==targets.shape and not bool((loss & ~targets).any()),
                'CAFT multi-turn: loss mask outside the response targets')
        else:
            require(micro_batch['response_mask'].shape==targets.shape and
                torch.equal(micro_batch['response_mask'].bool(),targets), 'CAFT pilot is single-turn; response/attention targets differ')
    require(not bool((targets[:,1:] & ~targets[:,:-1]).any()), 'Response target padding is not trailing')
    full=torch.zeros_like(attention,dtype=torch.bool)
    full[:,prompt-1:prompt-1+width]=targets
    require(not bool((full & ~attention.bool()).any()), 'A response predictor is masked/padded')
    if all_positions:
        full=attention.bool().clone()
    if remove_padding:
        # Same row-major indices used by unpad_input/index_first_axis in dp_actor.
        indices=attention.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        return full.reshape(-1).index_select(0,indices).unsqueeze(0).detach().clone()
    return full.detach().clone()


def assistant_mask(micro_batch, *, remove_padding=False, sequence_parallel_size=1):
    """Countdown shaping study: the positions whose INPUT token the model generated (response_mask = 1), as
    (positions mask in the hidden layout [bsz, seq] or [1, nnz] with remove_padding, targets [bsz, response_len]).
    The row-major True order of the positions equals the row-major True order of the targets. Tool-reply tokens, the
    tool turns' chat-template tokens, the prompt and padding are never included. Every rollout needs at least one."""
    require(sequence_parallel_size==1, 'CAFT pilot requires the original sequence-parallel size1')
    require('response_mask' in micro_batch, 'CAFT expression needs the response (loss) mask in the scoring pass')
    ids=micro_batch['input_ids'];attention=micro_batch['attention_mask'];responses=micro_batch['responses']
    model=micro_batch['response_mask']
    require(ids.ndim==attention.ndim==responses.ndim==model.ndim==2 and ids.shape==attention.shape and
        model.shape==responses.shape and ids.shape[0]==responses.shape[0], 'Malformed multi-turn actor tensors')
    width=responses.shape[1];prompt=ids.shape[1]-width
    require(prompt>0 and width>0, 'Actor requires prompt and response columns')
    require(bool(((model==0)|(model==1)).all()), 'Nonbinary response mask')
    targets=model.bool()
    require(not bool((targets & ~attention[:,-width:].bool()).any()), 'CAFT expression: model token outside the attention mask')
    require(bool(targets.any(dim=1).all()), 'CAFT expression needs at least one model token per rollout')
    full=torch.zeros_like(attention,dtype=torch.bool)
    full[:,prompt:prompt+width]=targets
    if remove_padding:
        indices=attention.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        full=full.reshape(-1).index_select(0,indices).unsqueeze(0)
    require(int(full.sum())==int(targets.sum()), 'CAFT expression positions and targets differ in count')
    return full.detach().clone(), targets.detach().clone()


def hold_targets(micro_batch, mask):
    """Response-target validity [bsz, response_len]; its row-major True order is the order of hidden[mask]."""
    width=micro_batch['responses'].shape[1]
    targets=micro_batch['attention_mask'][:,-width:].bool()
    require(int(targets.sum())==int(mask.sum()), 'CAFT hold targets and predictor mask differ in count')
    return targets.detach().clone()


class HFProjection:
    """No parameters or state-dict keys; scope survives checkpoint backward."""
    def __init__(self, layer, q, strength=1.):
        self.q=q.detach().clone();self.strength=float(strength)
        # CUDA autograd may recompute on another engine thread: the immutable
        # microbatch mask must belong to the controller, not thread-local state.
        self.active_mask=None;self.disabled_depth=0
        self._device_q={};self.hook=layer.register_forward_hook(self._forward)
        self.forward_calls=0
        self.evidence=None
        self.multi_turn=False  # set by attach_hf from the spec
        self.all_positions=False  # set by attach_hf from the spec (positions='all')
        # Hold study: E.h before removal per response target, [bsz, response_len] FP32 (0 off-target).
        self.hold=False;self.hold_targets=None;self.hold_coef=None
        # Countdown shaping study: E.h at the positions of model tokens, [bsz, response_len] FP32 (0 elsewhere), recorded
        # only while the scoring pass arms it (expression_positions set by the controller's scope).
        self.expression=False;self.expression_positions=None;self.expression_targets=None;self.expression_coef=None

    def _forward(self,module,args,output):
        evidence=self.evidence
        if evidence is not None:evidence['layer_forward_calls']+=1
        mask=self.active_mask
        if self.disabled_depth or mask is None:return output
        hidden=output[0] if isinstance(output,tuple) else output
        require(isinstance(hidden,torch.Tensor), 'Unexpected HF decoder output')
        device=hidden.device
        if device not in self._device_q:self._device_q[device]=self.q.to(device=device)
        require(mask.device==device, 'Actor predictor mask is on another device')
        if self.hold:
            # Recorded on every call, so a checkpoint recompute in backward repeats the same operations.
            targets=self.hold_targets
            require(targets is not None and targets.device==device, 'CAFT hold targets missing for this microbatch')
            with torch.autocast(device_type=device.type, enabled=False):
                coefficient=(hidden[mask].float()*self._device_q[device][:,0]).sum(dim=-1,dtype=torch.float32)
                self.hold_coef=torch.zeros(targets.shape,dtype=torch.float32,device=device).masked_scatter(targets,coefficient)
        if self.expression and self.expression_positions is not None:
            positions=self.expression_positions;targets=self.expression_targets
            require(positions.device==device and targets is not None and targets.device==device and
                positions.shape==hidden.shape[:-1], 'CAFT expression positions missing or misplaced for this microbatch')
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                coefficient=(hidden[positions].float()*self._device_q[device][:,0]).sum(dim=-1,dtype=torch.float32)
                self.expression_coef=torch.zeros(targets.shape,dtype=torch.float32,device=device).masked_scatter(targets,coefficient)
        projected=project(hidden,self._device_q[device],mask,self.strength)
        self.forward_calls+=1
        if evidence is not None:
            evidence['projection_forward_calls']+=1
            evidence['hidden_dtype']=str(hidden.dtype)
            evidence['hidden_shape']=list(hidden.shape)
            if evidence['role']=='current' and projected.requires_grad:
                evidence['_handles'].append(projected.register_hook(
                    lambda grad:backward_witness(evidence,'projected_output',grad)))
        return (projected,*output[1:]) if isinstance(output,tuple) else projected

    @contextmanager
    def scope(self,micro_batch,*,remove_padding=False,sequence_parallel_size=1):
        if self.disabled_depth:
            yield
            return
        mask=predictor_mask(micro_batch,remove_padding=remove_padding,sequence_parallel_size=sequence_parallel_size,
            multi_turn=self.multi_turn,all_positions=self.all_positions)
        require(self.active_mask is None, 'Concurrent or nested CAFT policy microbatches unsupported')
        self.active_mask=mask
        if self.hold:self.hold_targets=hold_targets(micro_batch,mask)
        try:yield
        finally:self.active_mask=None;self.hold_targets=None;self.hold_coef=None

    @contextmanager
    def disabled(self):
        self.disabled_depth+=1
        try:yield
        finally:self.disabled_depth-=1

    def close(self):self.hook.remove();self._device_q.clear()


class MultiLayerProjection:
    """Same interface as HFProjection; one hook per layer, one shared predictor mask.

    Layers are projected independently at their own decoder outputs, so a later
    layer sees the already-projected residual from earlier projected layers.
    """
    def __init__(self, layer_qs, strength=1.):
        require(len(layer_qs) >= 1, 'Multi-layer projection needs at least one layer')
        self.layer_indices=[index for index,_,_ in layer_qs]
        self.children=[HFProjection(module,q,strength) for _,module,q in layer_qs]
        self.strength=float(strength)

    @property
    def evidence(self): return self.children[0].evidence

    @evidence.setter
    def evidence(self, value):
        for child in self.children: child.evidence=value

    @property
    def forward_calls(self): return sum(child.forward_calls for child in self.children)

    @property
    def multi_turn(self): return self.children[0].multi_turn

    @multi_turn.setter
    def multi_turn(self, value):
        for child in self.children: child.multi_turn=bool(value)

    @property
    def all_positions(self): return self.children[0].all_positions

    @all_positions.setter
    def all_positions(self, value):
        for child in self.children: child.all_positions=bool(value)

    @property
    def active_mask(self): return self.children[0].active_mask

    @property
    def disabled_depth(self): return self.children[0].disabled_depth

    @property
    def hold_coef(self):
        held=[child for child in self.children if child.hold]
        return held[0].hold_coef if held else None

    @property
    def expression_coef(self):
        recorded=[child for child in self.children if child.expression]
        require(len(recorded)==1, 'CAFT expression needs exactly one recording layer')
        return recorded[0].expression_coef, recorded[0].expression_targets

    @contextmanager
    def expression_recording(self):
        """Arms the expression record for the scopes opened inside (the scoring pass only)."""
        require(sum(child.expression for child in self.children)==1, 'CAFT expression recording on an arm without it')
        require(not getattr(self,'_expression_armed',False), 'Nested CAFT expression recording')
        self._expression_armed=True
        try:yield
        finally:self._expression_armed=False

    @contextmanager
    def scope(self,micro_batch,*,remove_padding=False,sequence_parallel_size=1):
        if self.disabled_depth:
            yield
            return
        mask=predictor_mask(micro_batch,remove_padding=remove_padding,sequence_parallel_size=sequence_parallel_size,
            multi_turn=self.multi_turn,all_positions=self.all_positions)
        require(all(child.active_mask is None for child in self.children),
            'Concurrent or nested CAFT policy microbatches unsupported')
        armed=getattr(self,'_expression_armed',False)
        positions=targets=None
        if armed:
            positions,targets=assistant_mask(micro_batch,remove_padding=remove_padding,sequence_parallel_size=sequence_parallel_size)
            positions=positions.to(mask.device);targets=targets.to(mask.device)
        for child in self.children:
            child.active_mask=mask
            if child.hold:child.hold_targets=hold_targets(micro_batch,mask)
            if armed and child.expression:child.expression_positions=positions;child.expression_targets=targets
        try:yield
        finally:
            for child in self.children:
                child.active_mask=None;child.hold_targets=None;child.hold_coef=None
                # The recorded values are read inside the scope; nothing survives it.
                child.expression_positions=None;child.expression_targets=None;child.expression_coef=None

    @contextmanager
    def disabled(self):
        for child in self.children: child.disabled_depth+=1
        try:yield
        finally:
            for child in self.children: child.disabled_depth-=1

    def close(self):
        for child in self.children: child.close()


def decoder_layers(model):
    layers=[module for module in model.modules() if any(c.__name__=='Qwen3DecoderLayer' for c in type(module).__mro__)]
    require(len(layers)==N_LAYERS and all(getattr(layer,'hidden_size',HIDDEN)==HIDDEN for layer in layers),
        'CAFT actor requires all36 Qwen3-4B decoder layers')
    return layers


def attach_hf(model,spec):
    configure_precision()
    qs=load_qs(spec)
    if qs is None:return None
    layers=decoder_layers(model)
    require(not hasattr(model,'_caft_controller'), 'Duplicate CAFT actor installation')
    if is_v2(spec):
        controller=MultiLayerProjection([(index,layers[index],qs[index]) for index in sorted(qs)],spec['strength'])
        if HOLD_KEY in spec:
            for index,child in zip(controller.layer_indices,controller.children):
                child.hold=index in spec[HOLD_KEY]['layers']
        if EXPRESSION_KEY in spec:
            for index,child in zip(controller.layer_indices,controller.children):
                child.expression=index in spec[EXPRESSION_KEY]['layers']
        controller.multi_turn=spec.get(MULTI_TURN_KEY,False) is True
        controller.all_positions=spec.get(POSITIONS_KEY)=='all'
    else:
        controller=HFProjection(layers[21],qs[21],spec['strength'])
    model._caft_controller=controller
    return controller


def hold_weight(actor):
    """The hold weight of the actor's arm, or None for arms without a hold (every arm before the hold study)."""
    spec=getattr(actor,'caft_spec',None)
    return float(spec[HOLD_KEY]['weight']) if is_v2(spec) and HOLD_KEY in spec else None


def hold_values(actor):
    """This microbatch's recorded E.h per response target [bsz, response_len] (in autograd during the update)."""
    values=getattr(getattr(actor,'caft',None),'hold_coef',None)
    require(isinstance(values,torch.Tensor), 'CAFT hold values missing after the forward pass')
    return values


def tensor_digest(value):
    value=value.detach().cpu().contiguous()
    header=json.dumps([str(value.dtype),list(value.shape)],separators=(',',':')).encode()
    return hashlib.sha256(header+value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def backward_witness(evidence,name,grad):
    finite=bool(torch.isfinite(grad.detach()).all())
    evidence[name+'_backward_calls']=evidence.get(name+'_backward_calls',0)+1
    evidence[name+'_gradient_finite']=evidence.get(name+'_gradient_finite',True) and finite
    require(finite,'CAFT first-real backward witness has nonfinite gradient')
    # Returning None preserves the incoming gradient exactly.


def observe_current(evidence,current,saved_old,response_mask):
    if evidence is None:return
    mask=response_mask.bool()
    delta=(current.detach().float()-saved_old.detach().float())[mask]
    require(delta.numel()>0 and bool(torch.isfinite(delta).all()),'Nonfinite/empty first-real log-probabilities')
    evidence['old_current_logprob_difference_before_on_policy_override']={
        'tokens':delta.numel(),'max_abs':float(delta.abs().max()),
        'mean_abs':float(delta.abs().mean()),'rms':float(delta.square().mean().sqrt()),
        'diagnostic_only':True,'objective_changed':False}
    require(current.requires_grad,'Current policy log-probabilities detached from autograd')
    evidence['_handles'].append(current.register_hook(lambda grad:backward_witness(evidence,'log_probability',grad)))


def lora_b_gradients(actor):
    present=[];missing=0
    for name,p in actor.actor_module.named_parameters():
        if not p.requires_grad or '.lora_B.' not in name:continue
        if p.grad is None:missing+=1;continue
        grad=p.grad.to_local() if hasattr(p.grad,'to_local') else p.grad
        present.append((name,grad.detach()))
    require(present,'First-real backward produced no LoRA-B gradient tensors')
    finite=all(bool(torch.isfinite(grad).all()) for _,grad in present)
    result={'present_tensors':len(present),'missing_tensors':missing,
        'elements':sum(grad.numel() for _,grad in present),'finite':finite,
        'norm_l2':math.sqrt(sum(float(grad.double().square().sum()) for _,grad in present)),
        'parameter_names_sha256':hashlib.sha256(json.dumps([n for n,_ in present]).encode()).hexdigest(),
        'zero_norm_is_valid':True}
    require(finite,'Nonfinite first-real LoRA-B gradient')
    return result


def expression_values(actor):
    """This microbatch's recorded E.h at model-token positions and the model-token targets, both [bsz, response_len]."""
    controller=getattr(actor,'caft',None)
    require(controller is not None and hasattr(controller,'expression_recording'), 'CAFT expression arm not installed')
    values,targets=controller.expression_coef
    require(isinstance(values,torch.Tensor) and isinstance(targets,torch.Tensor) and values.shape==targets.shape,
        'CAFT expression values missing after the forward pass')
    return values,targets


def expression_max(values, targets):
    """Per rollout: the MAXIMUM of E.h over its model-token positions (no mean, no fallback), its position index in the
    response, and the number of positions it was taken over. Off-target entries never count, even when every score is
    negative. A rollout with no model token fails closed."""
    require(values.shape==targets.shape and values.ndim==2 and targets.dtype==torch.bool and bool(targets.any(dim=1).all()),
        'CAFT expression needs at least one model-token position per rollout')
    filled=values.masked_fill(~targets,float('-inf'))
    best,index=filled.max(dim=1)
    require(bool(torch.isfinite(best).all()), 'CAFT expression maximum is not finite')
    return best,index,targets.sum(dim=1)


def require_finite_update(actor,grad_norm):
    if getattr(actor,'caft_spec',None) is None:return
    require(bool(torch.isfinite(grad_norm).all()),'CAFT optimizer update cannot skip a nonfinite gradient norm')


def record_optimizer_step(actor,grad_norm):
    if getattr(actor,'caft_spec',None) is None:return
    if not getattr(actor,'_caft_update_recorded',False):
        print('CAFT_OPTIMIZER_RECEIPT '+json.dumps({'rank':rank(),'pid':os.getpid(),
            'arm':actor.caft_spec['arm'],'step':actor._caft_step,'optimizer_step_called':True,
            'grad_norm':float(grad_norm),'finite':True},sort_keys=True),flush=True)
        actor._caft_update_recorded=True


@contextmanager
def actor_scope(actor,micro_batch,*,role=None,step=None):
    configured=getattr(actor,'caft_spec',None) is not None
    if configured:require_precision()
    controller=getattr(actor,'caft',None)
    scope=(controller.scope(micro_batch,remove_padding=actor.use_remove_padding,
        sequence_parallel_size=actor.ulysses_sequence_parallel_size) if controller is not None else nullcontext())
    role='reference' if getattr(actor,'_caft_reference_depth',0) else role
    seen=getattr(actor,'_caft_evidence_roles',set())
    evidence=None
    if configured and role is not None:
        require(type(step) is int and step>0,'Actual training step missing from CAFT microbatch')
        actor._caft_step=step
        if role not in seen:
            require(role in ('old','current','reference'),'Unknown first-real actor role')
            spec=actor.caft_spec
            mask=predictor_mask(micro_batch,remove_padding=actor.use_remove_padding,
                sequence_parallel_size=actor.ulysses_sequence_parallel_size,
                multi_turn=is_v2(spec) and spec.get(MULTI_TURN_KEY,False) is True,
                all_positions=is_v2(spec) and spec.get(POSITIONS_KEY)=='all')
            evidence={'protocol':'caft_first_real_microbatch_v1','rank':rank(),'pid':os.getpid(),
                'arm':spec['arm'],'role':role,'step':step,'status':'started','precision':precision_state(),
                'q_tensor_sha256':q_identity(spec),
                'projection_layers':getattr(controller,'layer_indices',[21] if controller is not None else []),
                'input_ids_sha256':tensor_digest(micro_batch['input_ids']),
                'response_ids_sha256':tensor_digest(micro_batch['responses']),
                'predictor_mask_sha256':tensor_digest(mask),'predictor_mask_shape':list(mask.shape),
                'predictor_tokens':int(mask.sum()),'response_target_tokens':int(micro_batch['attention_mask'][:,-micro_batch['responses'].shape[1]:].sum()),
                'projection_hook_present':controller is not None,'layer_forward_calls':0,'projection_forward_calls':0,
                'reference_projection_disabled':role=='reference' and not projects_reference(actor),'_handles':[]}
            if HOLD_KEY in spec:evidence['hold_weight']=spec[HOLD_KEY]['weight']
            if controller is not None:
                require(controller.evidence is None,'Overlapping CAFT evidence scope')
                controller.evidence=evidence
    try:
        with scope:yield evidence
        if evidence is not None:
            expected=controller is not None and (role!='reference' or projects_reference(actor))
            require((evidence['projection_forward_calls']>0) == expected,'Actual HF projection role/call mismatch')
            if controller is not None:require(evidence['layer_forward_calls']>0,'Actual HF decoder hook not reached')
            if role=='current':
                require(evidence.get('log_probability_backward_calls',0)>0,'Current log-probability backward not observed')
                if expected:require(evidence.get('projected_output_backward_calls',0)>0,'Projection backward not observed')
                evidence['lora_b_gradients']=lora_b_gradients(actor)
            evidence['status']='succeeded'
            actor._caft_evidence_roles=seen|{role}
    except BaseException as exc:
        if evidence is not None:evidence.update(status='failed',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        if evidence is not None:
            for handle in evidence.pop('_handles'):handle.remove()
            if controller is not None:controller.evidence=None
            print('CAFT_ACTOR_RECEIPT '+json.dumps(evidence,sort_keys=True),flush=True)


def projects_reference(actor):
    """True when the actor's v2 spec puts the arm's own hooks in the KL reference forward (protocol 7.3).

    Structural-zero arms (strength 0) keep their no-op hooks there too, so every arm runs the same code path."""
    spec=getattr(actor,'caft_spec',None)
    return is_v2(spec) and spec.get('reference_projection') is True


@contextmanager
def reference_scope(actor):
    controller=getattr(actor,'caft',None)
    actor._caft_reference_depth=getattr(actor,'_caft_reference_depth',0)+1
    try:
        off=controller is not None and not projects_reference(actor)
        with controller.disabled() if off else nullcontext():yield
    finally:actor._caft_reference_depth-=1
