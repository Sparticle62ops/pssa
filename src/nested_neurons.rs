//! Nested-neuron experiment ("neuron as a network"): every hidden-layer
//! neuron is its own independent gated recurrent mini network with private
//! weights, private hidden layers and private state. Neurons exchange
//! fixed-width vector packets through scalar edge weights; no scalar neuron
//! exists anywhere in the hidden layers. Opt-in research module: the normal
//! PSSA training path is untouched. Protocol and results live in
//! docs/experiments.md ("Nested neurons").
//!
//! Depth-1 neuron contract (modes 2, 3 and soft 4), for neuron `(l, i)` at
//! step `t`:
//!
//! 1. `u = sum_j w_{l,i,j} * m_{l-1,j,t}` (scalar edge weights on vector
//!    packets, no activation),
//! 2. `s_read = RMSNorm(s_{l,i,t-1})` (resting state stays untouched),
//! 3. `g = sigmoid(w_g . [u, s_read] + b_g)` with `b_g` initialized `-1.0`,
//! 4. unique private inner MLP `h = silu(W1 . [u, s_read] + b1)`,
//!    `s_cand = tanh(W2 . h + b2)` (inner layer count and widths are
//!    configurable),
//! 5. convex memory-preserving update `s_t = (1 - g) s_{t-1} + g s_cand`,
//! 6. delta vector-packet output `m = g * RMSNorm(P . (s_cand - s_{t-1}))`.
//!
//! With `inner_depth2` the first inner layer becomes a bank of gated
//! micro-nets with their own private state (depth-2 recursion, sanity-test
//! scale only). With `lateral` the gate and inner input also see a learned
//! scalar mix of the layer's own previous-step packets.

use crate::linalg::{dot_slice, rms_norm_slice, sigmoid, SimpleRng};
use crate::dataset::Tokenizer;
use crate::pssa::{ParamMatrix, ParamVector, PSSAConfigV2, PSSALayerV2};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct NestedConfig {
    pub d_vocab: usize,
    /// Layer-0 packet count: the embedding is `n_input * d_msg` wide and is
    /// read as `n_input` vector packets.
    pub n_input: usize,
    /// Independent nested neurons per hidden layer, bottom to top.
    pub layer_neurons: Vec<usize>,
    /// Packet width `d_msg`, shared by every layer.
    pub d_msg: usize,
    /// Widths of the silu hidden layers inside every neuron; the final inner
    /// layer always maps to `d_msg` and ends in tanh.
    pub inner_hidden: Vec<usize>,
    /// Bonus toggle: mix the layer's own previous-step packets into the gate
    /// and inner input through learned per-neuron scalar weights.
    pub lateral: bool,
    /// Depth-2 recursion width `d2`; `Some(d2)` turns the first inner layer
    /// into `inner_hidden[0]` gated micro-nets of width `d2` with private
    /// state. Requires `inner_hidden.len() >= 2`.
    pub inner_depth2: Option<usize>,
    pub chunk_len: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
    pub eps: f32,
}

impl NestedConfig {
    pub fn embed_width(&self) -> usize {
        self.n_input * self.d_msg
    }

    pub fn head_width(&self) -> usize {
        self.layer_neurons[self.layer_neurons.len() - 1] * self.d_msg
    }

    pub fn validate(&self) {
        assert!(self.d_vocab > 0 && self.n_input > 0 && self.d_msg > 0, "d_vocab, n_input, and d_msg must be positive");
        assert!(!self.layer_neurons.is_empty(), "at least one hidden layer is required");
        assert!(self.layer_neurons.iter().all(|&n| n > 0), "every layer needs at least one neuron");
        assert!(!self.inner_hidden.is_empty(), "at least one inner silu layer is required");
        assert!(self.inner_hidden.iter().all(|&w| w > 0), "inner widths must be positive");
        assert!(self.chunk_len > 0, "chunk_len must be positive");
        if self.inner_depth2.is_some() {
            assert!(self.inner_hidden.len() >= 2, "inner_depth2 requires at least two inner_hidden entries");
        }
        assert!(
            self.lr.is_finite() && self.lr > 0.0 && self.eps.is_finite() && self.eps > 0.0,
            "lr and eps must be finite and positive"
        );
        assert!(
            self.beta1 >= 0.0 && self.beta1 < 1.0 && self.beta2 >= 0.0 && self.beta2 < 1.0,
            "Adam betas must be in [0, 1)"
        );
        assert!(self.weight_decay.is_finite() && self.weight_decay >= 0.0, "weight_decay must be nonnegative");
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Derivative of silu at its pre-activation `p`.
#[inline(always)]
fn silu_grad(p: f32) -> f32 {
    let s = sigmoid(p);
    s * (1.0 + p * (1.0 - s))
}

/// Uniform Xavier-style fill matching `ParamMatrix::random_xavier`.
fn fill_xavier(data: &mut [f32], fan_in: usize, fan_out: usize, rng: &mut SimpleRng) {
    let limit = (6.0 / (fan_in + fan_out) as f32).sqrt();
    for v in data.iter_mut() {
        *v = rng.gen_range_f32(-limit, limit);
    }
}

/// VJP of `rms_norm_slice` given the input `x` and the inverse RMS it returned.
fn rms_norm_backward(x: &[f32], dout: &[f32], inv: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let ddot = dot_slice(dout, x);
    let coef = inv * inv * inv * ddot / n;
    for (o, (&d, &x)) in out.iter_mut().zip(dout.iter().zip(x.iter())) {
        *o = d * inv - x * coef;
    }
}

/// (input_width, output_width) for each plain inner layer, bottom to top. The
/// first input is `[u, s_read]` (plus a lateral slot when enabled) unless
/// depth-2 micro-nets sit below, whose packed outputs feed the first plain
/// layer. The final entry always maps to `d_msg`.
pub fn plain_inner_shapes(cfg: &NestedConfig) -> Vec<(usize, usize)> {
    let d = cfg.d_msg;
    let mut list = Vec::new();
    let mut prev = 2 * d + usize::from(cfg.lateral) * d;
    let rest: &[usize] = if cfg.inner_depth2.is_some() {
        prev = cfg.inner_hidden[0] * cfg.inner_depth2.unwrap();
        &cfg.inner_hidden[1..]
    } else {
        &cfg.inner_hidden[..]
    };
    for &w in rest {
        list.push((prev, w));
        prev = w;
    }
    list.push((prev, d));
    list
}

fn inner_plain_total(shapes: &[(usize, usize)]) -> (usize, usize) {
    let mut w = 0;
    let mut b = 0;
    for &(in_w, out_w) in shapes {
        w += in_w * out_w;
        b += out_w;
    }
    (w, b)
}

// =============================================================================
// PARAMETER PACKING: EVERY LAYER'S N_l INDEPENDENT NEURONS IN FLAT BUFFERS
// =============================================================================

/// Depth-2 micro-net parameters for one hidden layer, packed per neuron and
/// per unit as `[wg2 | bg2 | W21 | b21 | P2]`. Every unit owns every number;
/// nothing is shared between neurons or units.
struct MicroParams {
    /// Units per neuron (`inner_hidden[0]`).
    units: usize,
    /// Micro state width `d2`.
    d2: usize,
    /// Micro input width `[u, s_read]` (plus lateral).
    in2: usize,
    w: ParamVector,
}

impl MicroParams {
    fn block(&self) -> usize {
        // wg2 (in_full) + bg2 (1) + W21 (d2 x in_full) + b21 (d2) + P2 (d2 x d2).
        let in_full = self.in2 + self.d2;
        in_full + 1 + self.d2 * in_full + self.d2 + self.d2 * self.d2
    }
    fn new(n_cur: usize, units: usize, d2: usize, in2: usize, rng: &mut SimpleRng) -> Self {
        let in_full = in2 + d2;
        let block = in_full + 1 + d2 * in_full + d2 + d2 * d2;
        let mut w = ParamVector::new(n_cur * units * block, 0.0);
        for i in 0..n_cur {
            for kk in 0..units {
                let base = (i * units + kk) * block;
                fill_xavier(&mut w.data[base..base + in_full], in_full, 1, rng);
                w.data[base + in_full] = -1.0;
                fill_xavier(
                    &mut w.data[base + in_full + 1..base + in_full + 1 + d2 * in_full],
                    in_full,
                    d2,
                    rng,
                );
                // b21 stays zero; P2:
                fill_xavier(
                    &mut w.data[base + in_full + 1 + d2 * in_full + d2..base + block],
                    d2,
                    d2,
                    rng,
                );
            }
        }
        Self { units, d2, in2, w }
    }
}

struct NestedLayerParams {
    /// Scalar edge weights `w_{l,i,j}`, row-major `(N_l, N_{l-1})`.
    edge: ParamVector,
    /// Gate weights `w_g`, row-major `(N_l, gate_in)`.
    gate_w: ParamVector,
    /// Gate biases `b_g`, initialized `-1.0` per the soft-gate contract.
    gate_b: ParamVector,
    /// Bonus lateral weights `a_{l,i,j}` mixing the layer's own previous-step
    /// packets, row-major `(N_l, N_l)`. Empty unless `lateral` is enabled.
    lateral_w: ParamVector,
    /// Plain inner layers, row-major per neuron: `[(N_l, sum out*in), (N_l, sum out)]`.
    inner_w: ParamVector,
    inner_b: ParamVector,
    /// Packet projections `P`, row-major `(N_l, d_msg, d_msg)`.
    proj: ParamVector,
    micro: Option<MicroParams>,
}

impl NestedLayerParams {
    fn zero_grad(&mut self) {
        self.edge.zero_grad();
        self.gate_w.zero_grad();
        self.gate_b.zero_grad();
        self.inner_w.zero_grad();
        self.inner_b.zero_grad();
        self.proj.zero_grad();
        if let Some(m) = self.micro.as_mut() {
            m.w.zero_grad();
        }
    }

    fn grad_norm_sq(&self) -> f64 {
        fn sq(p: &ParamVector) -> f64 {
            p.grad.iter().map(|&g| (g as f64) * (g as f64)).sum()
        }
        let mut total = sq(&self.edge) + sq(&self.gate_w) + sq(&self.gate_b) + sq(&self.inner_w) + sq(&self.inner_b) + sq(&self.proj);
        if let Some(m) = &self.micro {
            total += sq(&m.w);
        }
        total
    }

    fn param_count(&self) -> usize {
        let mut total = self.edge.data.len() + self.gate_w.data.len() + self.gate_b.data.len() + self.inner_w.data.len() + self.inner_b.data.len() + self.proj.data.len();
        if let Some(m) = &self.micro {
            total += m.w.data.len();
        }
        total
    }
}

/// Activation tape for one chunk, sized for `chunk_len` steps, mirroring the
/// zero-allocation TBPTT tape convention of the main model.
struct LayerTape {
    m: Vec<f32>,
    u: Vec<f32>,
    s_prev: Vec<f32>,
    inv_s: Vec<f32>,
    g: Vec<f32>,
    r: Vec<f32>,
    c: Vec<f32>,
    inv_y: Vec<f32>,
    inner_p: Vec<Vec<f32>>,
    micro: Option<MicroTape>,
}

struct MicroTape {
    s_prev: Vec<f32>,
    g: Vec<f32>,
    inv_s: Vec<f32>,
    c: Vec<f32>,
    inv_y: Vec<f32>,
    out: Vec<f32>,
}

/// Full nested-neuron model. Single-sequence forward (the main model's
/// convention); multi-sequence updates accumulate gradients before AdamW.
pub struct NestedNeuronModel {
    pub cfg: NestedConfig,
    pub step_counter: usize,
    pub rng: SimpleRng,
    embed: ParamMatrix,
    unembed: ParamMatrix,
    layers: Vec<NestedLayerParams>,
    shapes: Vec<Vec<(usize, usize)>>,
    /// Private recurrent state per hidden layer, `(N_l, d_msg)`.
    states: Vec<Vec<f32>>,
    /// Depth-2 micro states, `(N_l, units, d2)` per layer when enabled.
    micro_states: Vec<Option<Vec<f32>>>,
    tape_input: Vec<f32>,
    tape: Vec<LayerTape>,
    prev_packets: Vec<f32>,
    logits: Vec<f32>,
    feats: Vec<f32>,
    adj_m: Vec<Vec<f32>>,
    adj_input: Vec<f32>,
    ds: Vec<Vec<f32>>,
    ds_micro: Vec<Option<Vec<f32>>>,
    scratch: Vec<f32>,
    /// Token ids of the last forward, kept for the embedding VJP.
    last_tokens: Vec<usize>,
}

impl NestedNeuronModel {
    pub fn new(cfg: NestedConfig, seed: u64) -> Self {
        cfg.validate();
        let mut rng = SimpleRng::new(seed);
        let e = cfg.embed_width();
        let hw = cfg.head_width();
        let d = cfg.d_msg;
        let gate_in = 2 * d + usize::from(cfg.lateral) * d;
        let shapes: Vec<Vec<(usize, usize)>> = (0..cfg.layer_neurons.len())
            .map(|_| plain_inner_shapes(&cfg))
            .collect();
        let mut layers = Vec::with_capacity(cfg.layer_neurons.len());
        let mut n_prev = cfg.n_input;
        for (l, &n_cur) in cfg.layer_neurons.iter().enumerate() {
            let mut edge = ParamVector::new(n_cur * n_prev, 0.0);
            fill_xavier(&mut edge.data, n_cur, n_prev, &mut rng);
            let mut gate_w = ParamVector::new(n_cur * gate_in, 0.0);
            fill_xavier(&mut gate_w.data, gate_in, 1, &mut rng);
            let mut gate_b = ParamVector::new(n_cur, 0.0);
            for b in gate_b.data.iter_mut() {
                *b = -1.0;
            }
            let mut lateral_w = ParamVector::new(if cfg.lateral { n_cur * n_cur } else { 0 }, 0.0);
            if cfg.lateral {
                fill_xavier(&mut lateral_w.data, n_cur, n_cur, &mut rng);
            }
            let (sw, sb) = inner_plain_total(&shapes[l]);
            let mut inner_w = ParamVector::new(n_cur * sw, 0.0);
            let mut inner_b = ParamVector::new(n_cur * sb, 0.0);
            {
                let mut w_off = 0;
                let mut b_off = 0;
                for &(in_w, out_w) in &shapes[l] {
                    for i in 0..n_cur {
                        fill_xavier(
                            &mut inner_w.data[i * sw + w_off..i * sw + w_off + in_w * out_w],
                            in_w,
                            out_w,
                            &mut rng,
                        );
                    }
                    w_off += in_w * out_w;
                    b_off += out_w;
                }
            }
            let mut proj = ParamVector::new(n_cur * d * d, 0.0);
            for i in 0..n_cur {
                fill_xavier(&mut proj.data[i * d * d..(i + 1) * d * d], d, d, &mut rng);
            }
            let micro = cfg.inner_depth2.map(|d2| {
                MicroParams::new(n_cur, cfg.inner_hidden[0], d2, gate_in, &mut rng)
            });
            layers.push(NestedLayerParams {
                edge,
                gate_w,
                gate_b,
                lateral_w,
                inner_w,
                inner_b,
                proj,
                micro,
            });
            n_prev = n_cur;
        }
        let embed = ParamMatrix::random_xavier(cfg.d_vocab, e, &mut rng);
        let unembed = ParamMatrix::random_xavier(cfg.d_vocab, hw, &mut rng);
        let t = cfg.chunk_len;
        let max_width = cfg
            .layer_neurons
            .iter()
            .copied()
            .chain(std::iter::once(cfg.n_input))
            .max()
            .unwrap();
        let mut tape = Vec::with_capacity(cfg.layer_neurons.len());
        let mut states = Vec::with_capacity(cfg.layer_neurons.len());
        let mut micro_states = Vec::with_capacity(cfg.layer_neurons.len());
        let mut ds = Vec::with_capacity(cfg.layer_neurons.len());
        let mut ds_micro = Vec::with_capacity(cfg.layer_neurons.len());
        let mut adj_m = Vec::with_capacity(cfg.layer_neurons.len());
        for (l, &n_cur) in cfg.layer_neurons.iter().enumerate() {
            let n_cur_t = n_cur * t;
            let full = n_cur_t * d;
            let mut inner_p = Vec::with_capacity(shapes[l].len());
            for &(_, out_w) in &shapes[l] {
                inner_p.push(vec![0.0; n_cur_t * out_w]);
            }
            let micro = cfg.inner_depth2.map(|d2| {
                let u = cfg.inner_hidden[0];
                MicroTape {
                    s_prev: vec![0.0; n_cur_t * u * d2],
                    g: vec![0.0; n_cur_t * u],
                    inv_s: vec![0.0; n_cur_t * u],
                    c: vec![0.0; n_cur_t * u * d2],
                    inv_y: vec![0.0; n_cur_t * u],
                    out: vec![0.0; n_cur_t * u * d2],
                }
            });
            tape.push(LayerTape {
                m: vec![0.0; full],
                u: vec![0.0; full],
                s_prev: vec![0.0; full],
                inv_s: vec![0.0; n_cur_t],
                g: vec![0.0; n_cur_t],
                r: vec![0.0; full],
                c: vec![0.0; full],
                inv_y: vec![0.0; n_cur_t],
                inner_p,
                micro,
            });
            states.push(vec![0.0; n_cur * d]);
            micro_states.push(cfg.inner_depth2.map(|d2| vec![0.0; n_cur * cfg.inner_hidden[0] * d2]));
            ds.push(vec![0.0; n_cur * d]);
            ds_micro
                .push(cfg.inner_depth2.map(|d2| vec![0.0; n_cur * cfg.inner_hidden[0] * d2]));
            adj_m.push(vec![0.0; full]);
        }
        let max_d2 = cfg.inner_depth2.unwrap_or(0);
        let max_out = shapes
            .iter()
            .flatten()
            .map(|&(_, o)| o)
            .max()
            .unwrap_or(d)
            .max(d);
        let micro_max = cfg
            .inner_depth2
            .map_or(0, |d2| cfg.inner_hidden[0] * d2);
        let scratch_len = 8 * (gate_in + max_d2 + max_out + micro_max + 2 * d);
        Self {
            cfg: cfg.clone(),
            step_counter: 0,
            rng: SimpleRng::new(seed ^ 0x9e37_79b9_9f4a_7c15),
            embed,
            unembed,
            layers,
            shapes,
            states,
            micro_states,
            tape_input: vec![0.0; t * cfg.n_input * d],
            tape,
            prev_packets: vec![0.0; t * max_width * d],
            logits: vec![0.0; t * cfg.d_vocab],
            feats: vec![0.0; t * hw],
            adj_m,
            adj_input: vec![0.0; t * cfg.n_input * d],
            ds,
            ds_micro,
            scratch: vec![0.0; scratch_len],
            last_tokens: Vec::new(),
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.embed.data.len()
            + self.unembed.data.len()
            + self.layers.iter().map(NestedLayerParams::param_count).sum::<usize>()
    }

    /// Everything except the shared embedding and output head.
    pub fn core_parameter_count(&self) -> usize {
        self.parameter_count() - self.embed.data.len() - self.unembed.data.len()
    }

    pub fn breakdown(&self) -> Value {
        let per_layer: Vec<Value> = self
            .layers
            .iter()
            .map(|p| {
                json!({
                    "edge": p.edge.data.len(),
                    "gate": p.gate_w.data.len() + p.gate_b.data.len(),
                    "inner": p.inner_w.data.len() + p.inner_b.data.len(),
                    "proj": p.proj.data.len(),
                    "micro": p.micro.as_ref().map_or(0, |m| m.w.data.len()),
                })
            })
            .collect();
        json!({
            "embed": self.embed.data.len(),
            "unembed": self.unembed.data.len(),
            "layers": per_layer,
            "core": self.core_parameter_count(),
            "total": self.parameter_count(),
        })
    }

    pub fn reset_state(&mut self) {
        for s in &mut self.states {
            s.fill(0.0);
        }
        for s in self.micro_states.iter_mut().flatten() {
            s.fill(0.0);
        }
    }

    pub fn zero_gradients(&mut self) {
        self.embed.zero_grad();
        self.unembed.zero_grad();
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }

    pub fn global_grad_norm(&self) -> f32 {
        let mut sq = self.embed.grad.iter().map(|&g| g * g).sum::<f32>()
            + self.unembed.grad.iter().map(|&g| g * g).sum::<f32>();
        for layer in &self.layers {
            sq += layer.grad_norm_sq() as f32;
        }
        sq.sqrt()
    }

    pub fn scale_gradients(&mut self, s: f32) {
        self.embed.grad.iter_mut().for_each(|g| *g *= s);
        self.unembed.grad.iter_mut().for_each(|g| *g *= s);
        for layer in &mut self.layers {
            layer.edge.grad.iter_mut().for_each(|g| *g *= s);
            layer.gate_w.grad.iter_mut().for_each(|g| *g *= s);
            layer.gate_b.grad.iter_mut().for_each(|g| *g *= s);
            if layer.lateral_w.data.len() > 0 {
                layer.lateral_w.grad.iter_mut().for_each(|g| *g *= s);
            }
            layer.inner_w.grad.iter_mut().for_each(|g| *g *= s);
            layer.inner_b.grad.iter_mut().for_each(|g| *g *= s);
            layer.proj.grad.iter_mut().for_each(|g| *g *= s);
            if let Some(m) = layer.micro.as_mut() {
                m.w.grad.iter_mut().for_each(|g| *g *= s);
            }
        }
    }

    /// AdamW over every parameter buffer, following the main model's
    /// integrated-moments convention.
    pub fn apply_adamw(&mut self, lr: f32, max_norm: Option<f32>) {
        if let Some(cap) = max_norm {
            let norm = self.global_grad_norm();
            if norm.is_finite() && norm > cap && norm > 0.0 {
                self.scale_gradients(cap / norm);
            }
        }
        self.step_counter += 1;
        let (b1, b2, wd, eps) = (self.cfg.beta1, self.cfg.beta2, self.cfg.weight_decay, self.cfg.eps);
        self.embed.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
        self.unembed.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
        for layer in &mut self.layers {
            layer.edge.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            layer.gate_w.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            layer.gate_b.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            if layer.lateral_w.data.len() > 0 {
                layer.lateral_w.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            }
            layer.inner_w.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            layer.inner_b.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            layer.proj.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            if let Some(m) = layer.micro.as_mut() {
                m.w.step_adamw(lr, b1, b2, wd, eps, self.step_counter);
            }
        }
    }
}

impl NestedNeuronModel {
    fn forward_layer(&mut self, l: usize, t_len: usize) {
        let n_cur = self.cfg.layer_neurons[l];
        let n_prev = if l == 0 {
            self.cfg.n_input
        } else {
            self.cfg.layer_neurons[l - 1]
        };
        let d = self.cfg.d_msg;
        let gate_in = 2 * d + usize::from(self.cfg.lateral) * d;
        let lateral = self.cfg.lateral;
        let span = t_len * n_prev * d;
        if l == 0 {
            self.prev_packets[..span].copy_from_slice(&self.tape_input[..span]);
        } else {
            self.prev_packets[..span].copy_from_slice(&self.tape[l - 1].m[..span]);
        }
        let shapes = self.shapes[l].clone();
        let (sw, sb) = inner_plain_total(&shapes);
        let params = &self.layers[l];
        let tape = &mut self.tape[l];
        let state = &mut self.states[l];
        let mut micro_state = self.micro_states[l].as_mut();
        let prev = &self.prev_packets;
        let edge = &params.edge.data;
        let gate_w = &params.gate_w.data;
        let gate_b = &params.gate_b.data;
        let lateral_w = &params.lateral_w.data;
        let inner_w = &params.inner_w.data;
        let inner_b = &params.inner_b.data;
        let proj = &params.proj.data;
        let micro = params
            .micro
            .as_ref()
            .map(|m| (&m.w.data, m.units, m.d2, m.in2, m.block()));
        for t in 0..t_len {
            let mb = t * n_prev * d;
            let mself_prev = t.saturating_sub(1) * n_cur * d;
            for i in 0..n_cur {
                let off = (t * n_cur + i) * d;
                // 1. Scalar edges: u = sum_j w_ij * m_{l-1,j}
                let mut u = vec![0.0f32; d];
                for (j, &w) in edge[i * n_prev..(i + 1) * n_prev].iter().enumerate() {
                    if w != 0.0 {
                        let mrow = &prev[mb + j * d..mb + (j + 1) * d];
                        for (dd, &m) in mrow.iter().enumerate() {
                            u[dd] += w * m;
                        }
                    }
                }
                // 2. Pre-norm of the private state; the resting state is untouched.
                tape.s_prev[off..off + d].copy_from_slice(&state[i * d..(i + 1) * d]);
                let mut s_read = vec![0.0f32; d];
                let inv_s = rms_norm_slice(&state[i * d..(i + 1) * d], &mut s_read);
                tape.inv_s[t * n_cur + i] = inv_s;
                let mut inp = vec![0.0f32; gate_in];
                inp[..d].copy_from_slice(&u);
                inp[d..2 * d].copy_from_slice(&s_read);
                if lateral && t > 0 {
                    for (j, &a) in lateral_w[i * n_cur..(i + 1) * n_cur].iter().enumerate() {
                        if a != 0.0 {
                            let mrow = &tape.m[mself_prev + j * d..mself_prev + (j + 1) * d];
                            for (dd, &m) in mrow.iter().enumerate() {
                                inp[2 * d + dd] += a * m;
                            }
                        }
                    }
                }
                // 3. Soft gate.
                let z = dot_slice(&gate_w[i * gate_in..(i + 1) * gate_in], &inp) + gate_b[i];
                let g = sigmoid(z);
                tape.g[t * n_cur + i] = g;
                // 4. Private inner network (optional depth-2 micro-nets, then the
                // plain silu/tanh stack).
                let mut cur: Vec<f32>;
                if let Some((mw, units, d2, in2, block)) = micro {
                    let mstate = micro_state.as_deref_mut().expect("micro state must exist with inner_depth2");
                    let mut out2 = vec![0.0f32; units * d2];
                    for kk in 0..units {
                        let ubase = (i * units + kk) * block;
                        let s2_off = (i * units + kk) * d2;
                        let mtoff = (t * n_cur + i) * units + kk;
                        let s2 = mstate[s2_off..s2_off + d2].to_vec();
                        let mt = tape.micro.as_mut().expect("micro tape");
                        mt.s_prev[mtoff * d2..(mtoff + 1) * d2].copy_from_slice(&s2);
                        let mut s2_read = vec![0.0f32; d2];
                        let inv_s2 = rms_norm_slice(&s2, &mut s2_read);
                        mt.inv_s[mtoff] = inv_s2;
                        let mut in2v = vec![0.0f32; in2 + d2];
                        in2v[..in2].copy_from_slice(&inp);
                        in2v[in2..].copy_from_slice(&s2_read);
                        let in_full = in2 + d2;
                        let wg2 = &mw[ubase..ubase + in_full];
                        let bg2 = mw[ubase + in_full];
                        let w21 = &mw[ubase + in_full + 1..ubase + in_full + 1 + d2 * in_full];
                        let b21 =
                            &mw[ubase + in_full + 1 + d2 * in_full..ubase + in_full + 1 + d2 * in_full + d2];
                        let p2m = &mw[ubase + in_full + 1 + d2 * in_full + d2..ubase + block];
                        let g2 = sigmoid(dot_slice(wg2, &in2v) + bg2);
                        mt.g[mtoff] = g2;
                        let mut c2 = vec![0.0f32; d2];
                        for row in 0..d2 {
                            c2[row] = (dot_slice(&w21[row * in_full..(row + 1) * in_full], &in2v)
                                + b21[row])
                                .tanh();
                        }
                        for (dd, &s_old) in s2.iter().enumerate() {
                            mstate[s2_off + dd] = (1.0 - g2) * s_old + g2 * c2[dd];
                        }
                        let delta2: Vec<f32> = (0..d2).map(|dd| c2[dd] - s2[dd]).collect();
                        let mut y2 = vec![0.0f32; d2];
                        for row in 0..d2 {
                            y2[row] = dot_slice(&p2m[row * d2..(row + 1) * d2], &delta2);
                        }
                        let mut r2 = vec![0.0f32; d2];
                        let inv_y2 = rms_norm_slice(&y2, &mut r2);
                        mt.inv_y[mtoff] = inv_y2;
                        for dd in 0..d2 {
                            let o = g2 * r2[dd];
                            mt.out[mtoff * d2 + dd] = o;
                            out2[kk * d2 + dd] = o;
                        }
                    }
                    cur = out2;
                } else {
                    cur = inp.clone();
                }
                let mut w_cursor = 0usize;
                let mut b_cursor = 0usize;
                for (j, &(in_w, out_w)) in shapes.iter().enumerate() {
                    let wblock = &inner_w[i * sw + w_cursor..i * sw + w_cursor + in_w * out_w];
                    let bblock = &inner_b[i * sb + b_cursor..i * sb + b_cursor + out_w];
                    let mut p = vec![0.0f32; out_w];
                    for row in 0..out_w {
                        p[row] = dot_slice(&wblock[row * in_w..(row + 1) * in_w], &cur) + bblock[row];
                    }
                    let dst = &mut tape.inner_p[j][(t * n_cur + i) * out_w..(t * n_cur + i + 1) * out_w];
                    dst.copy_from_slice(&p);
                    let is_last = j + 1 == shapes.len();
                    cur = p
                        .iter()
                        .map(|&x| if is_last { x.tanh() } else { silu(x) })
                        .collect();
                    w_cursor += in_w * out_w;
                    b_cursor += out_w;
                }
                debug_assert_eq!(cur.len(), d);
                // 5. Convex memory-preserving update.
                for dd in 0..d {
                    let s_old = state[i * d + dd];
                    state[i * d + dd] = (1.0 - g) * s_old + g * cur[dd];
                }
                tape.c[off..off + d].copy_from_slice(&cur);
                // 6. Delta vector packet.
                let delta: Vec<f32> = (0..d).map(|dd| cur[dd] - tape.s_prev[off + dd]).collect();
                let mut y = vec![0.0f32; d];
                for row in 0..d {
                    y[row] = dot_slice(&proj[i * d * d + row * d..i * d * d + (row + 1) * d], &delta);
                }
                let mut r = vec![0.0f32; d];
                let inv_y = rms_norm_slice(&y, &mut r);
                tape.inv_y[t * n_cur + i] = inv_y;
                tape.r[off..off + d].copy_from_slice(&r);
                for dd in 0..d {
                    tape.m[off + dd] = g * r[dd];
                }
            }
        }
    }

    /// Forward pass plus mean cross-entropy loss over the whole sequence and
    /// its gradient with respect to the logits (scaled by `1/len`), matching
    /// the mean-loss convention of the training loop.
    pub fn forward_loss(&mut self, tokens: &[usize], targets: &[usize]) -> (f32, Vec<f32>) {
        let t_len = tokens.len();
        assert!(t_len > 0 && t_len <= self.cfg.chunk_len);
        assert_eq!(targets.len(), t_len);
        for &tok in tokens {
            assert!(tok < self.cfg.d_vocab);
        }
        for &tgt in targets {
            assert!(tgt < self.cfg.d_vocab);
        }
        self.last_tokens = tokens.to_vec();
        let e = self.cfg.embed_width();
        let n0d = self.cfg.n_input * self.cfg.d_msg;
        for (t, &tok) in tokens.iter().enumerate() {
            let src = &self.embed.data[tok * e..(tok + 1) * e];
            self.tape_input[t * n0d..(t + 1) * n0d].copy_from_slice(src);
        }
        for l in 0..self.cfg.layer_neurons.len() {
            self.forward_layer(l, t_len);
        }
        let hw = self.cfg.head_width();
        let v = self.cfg.d_vocab;
        let last = self.cfg.layer_neurons.len() - 1;
        for t in 0..t_len {
            let src = &self.tape[last].m[t * hw..(t + 1) * hw];
            self.feats[t * hw..(t + 1) * hw].copy_from_slice(src);
        }
        for t in 0..t_len {
            let feats = &self.feats[t * hw..(t + 1) * hw];
            for vi in 0..v {
                self.logits[t * v + vi] = dot_slice(&self.unembed.data[vi * hw..(vi + 1) * hw], feats);
            }
        }
        softmax_ce(&self.logits, targets, v, t_len)
    }
}

impl NestedNeuronModel {
    /// Backward pass for one chunk given `dlogits` from `forward_loss`.
    /// Temporal state gradients are detached at the chunk boundary (carry
    /// zeroed), matching the main model's TBPTT convention.
    pub fn backward(&mut self, dlogits: &[f32]) {
        let t_len = self.last_tokens.len();
        assert!(t_len > 0);
        let hw = self.cfg.head_width();
        let v = self.cfg.d_vocab;
        let last = self.cfg.layer_neurons.len() - 1;
        // Unembed VJP.
        for t in 0..t_len {
            for vi in 0..v {
                let dl = dlogits[t * v + vi];
                if dl == 0.0 {
                    continue;
                }
                let wrow = &self.unembed.data[vi * hw..(vi + 1) * hw];
                let grow = &mut self.unembed.grad[vi * hw..(vi + 1) * hw];
                let feats = &self.feats[t * hw..(t + 1) * hw];
                for (f, &w) in wrow.iter().enumerate() {
                    grow[f] += dl * feats[f];
                    self.tape[last].m[t * hw + f] += dl * w;
                }
            }
        }
        for l in (0..self.cfg.layer_neurons.len()).rev() {
            self.backward_layer(l, t_len);
        }
    }

    fn backward_layer(&mut self, l: usize, t_len: usize) {
        let n_cur = self.cfg.layer_neurons[l];
        let n_prev = if l == 0 {
            self.cfg.n_input
        } else {
            self.cfg.layer_neurons[l - 1]
        };
        let d = self.cfg.d_msg;
        let gate_in = 2 * d + usize::from(self.cfg.lateral) * d;
        let lateral = self.cfg.lateral;
        let shapes = self.shapes[l].clone();
        let (sw, sb) = inner_plain_total(&shapes);
        let mut w_offs = Vec::with_capacity(shapes.len());
        let mut b_offs = Vec::with_capacity(shapes.len());
        {
            let mut wc = 0;
            let mut bc = 0;
            for &(in_w, out_w) in &shapes {
                w_offs.push(wc);
                b_offs.push(bc);
                wc += in_w * out_w;
                bc += out_w;
            }
        }
        let mut adj_in = std::mem::take(&mut self.adj_m[l]);
        let adj_out: &mut Vec<f32> = if l == 0 {
            self.adj_input.fill(0.0);
            &mut self.adj_input
        } else {
            self.adj_m[l - 1].fill(0.0);
            &mut self.adj_m[l - 1]
        };
        self.ds[l].fill(0.0);
        if let Some(dm2) = self.ds_micro[l].as_mut() {
            dm2.fill(0.0);
        }
        let shapes_ref = &shapes;
        let params = &mut self.layers[l];
        let tape = &mut self.tape[l];
        let carry = &mut self.ds[l];
        let mut micro_carry = self.ds_micro[l].as_mut();
        let prev = &self.prev_packets;
        let tokens = &self.last_tokens;
        let edge = &mut params.edge;
        let gate_w = &mut params.gate_w;
        let gate_b = &mut params.gate_b;
        let lateral_w = &mut params.lateral_w;
        let inner_w = &mut params.inner_w;
        let inner_b = &mut params.inner_b;
        let proj = &mut params.proj;
        let micro_units = params.micro.as_ref().map_or(0, |m| m.units);
        let micro_d2 = params.micro.as_ref().map_or(0, |m| m.d2);
        let micro_in2 = params.micro.as_ref().map_or(0, |m| m.in2);
        let micro_block = params.micro.as_ref().map_or(0, |m| m.block());
        let has_micro = params.micro.is_some();
        let micro_width = micro_units * micro_d2;
        let mut dinp = vec![0.0f32; gate_in];
        let mut dout = vec![0.0f32; micro_width.max(d)];
        let mut tmp = vec![0.0f32; micro_width.max(d).max(gate_in)];
        let mut dinp2 = vec![0.0f32; micro_in2 + micro_d2];
        for t in (0..t_len).rev() {
            let mb = t * n_prev * d;
            let mself_prev = t.saturating_sub(1) * n_cur * d;
            for i in 0..n_cur {
                let off = (t * n_cur + i) * d;
                let dm = &adj_in[off..off + d];
                let g = tape.g[t * n_cur + i];
                let inv_y = tape.inv_y[t * n_cur + i];
                let c = &tape.c[off..off + d];
                let s_prev = &tape.s_prev[off..off + d];
                // Packet path: m = g * RMSNorm(P * (c - s_prev)).
                let delta: Vec<f32> = c.iter().zip(s_prev.iter()).map(|(&a, &b)| a - b).collect();
                let dg1 = dot_slice(dm, &tape.r[off..off + d]);
                let mut dr = vec![0.0f32; d];
                for (dr_v, &dm_v) in dr.iter_mut().zip(dm.iter()) {
                    *dr_v = g * dm_v;
                }
                let mut y = vec![0.0f32; d];
                for row in 0..d {
                    y[row] = dot_slice(
                        &proj.data[i * d * d + row * d..i * d * d + (row + 1) * d],
                        &delta,
                    );
                }
                let mut dy = vec![0.0f32; d];
                rms_norm_backward(&y, &dr, inv_y, &mut dy);
                {
                    let gproj = &mut proj.grad[i * d * d..(i + 1) * d * d];
                    for row in 0..d {
                        for col in 0..d {
                            gproj[row * d + col] += dy[row] * delta[col];
                        }
                    }
                }
                let mut ddelta = vec![0.0f32; d];
                for col in 0..d {
                    let mut acc = 0.0;
                    for row in 0..d {
                        acc += proj.data[i * d * d + row * d + col] * dy[row];
                    }
                    ddelta[col] = acc;
                }
                // State path: s_t = (1 - g) s_{t-1} + g * c.
                let ds_new = &carry[i * d..(i + 1) * d];
                let dg2 = dot_slice(ds_new, &delta);
                let mut ds_direct = vec![0.0f32; d];
                let mut dc = vec![0.0f32; d];
                for dd in 0..d {
                    ds_direct[dd] = (1.0 - g) * ds_new[dd];
                    dc[dd] = g * ds_new[dd];
                }
                for (dc_v, &dd_v) in dc.iter_mut().zip(ddelta.iter()) {
                    *dc_v += dd_v;
                }
                // Inner stack backward: d_out for the last plain layer is the
                // tanh derivative of `c`.
                for (dd, &c_v) in dout.iter_mut().zip(dc.iter()).take(d) {
                    *dd = c_v * (1.0 - c_v * c_v);
                }
                // dinp accumulates every inner layer's pull on [u, s_read, lat].
                for v in dinp.iter_mut() {
                    *v = 0.0;
                }
                let mut d_out_next: Vec<f32> = dout[..d].to_vec();
                for j in (0..shapes_ref.len()).rev() {
                    let (in_w, out_w) = shapes_ref[j];
                    let wbase = i * sw + w_offs[j];
                    let bbase = i * sb + b_offs[j];
                    let p = &tape.inner_p[j][(t * n_cur + i) * out_w..(t * n_cur + i + 1) * out_w];
                    let is_last = j + 1 == shapes_ref.len();
                    // Input of layer j.
                    let in_j: Vec<f32> = if j == 0 && has_micro {
                        tape.micro
                            .as_ref()
                            .expect("micro tape")
                            .out[(t * n_cur + i) * micro_width..(t * n_cur + i + 1) * micro_width]
                            .to_vec()
                    } else if j == 0 {
                        inp_rebuild(&tape.u[off..off + d], &tape.s_prev[off..off + d], &tape.inv_s[t * n_cur + i], gate_in, d, lateral, &tape.m[mself_prev..mself_prev + n_cur * d], n_cur, t, &lateral_w.data, i)
                    } else {
                        let pj = &tape.inner_p[j - 1][(t * n_cur + i) * in_w..(t * n_cur + i + 1) * in_w];
                        pj.iter().map(|&x| silu(x)).collect()
                    };
                    let mut d_p = vec![0.0f32; out_w];
                    for (row, &pv) in p.iter().enumerate() {
                        d_p[row] = d_out_next[row]
                            * if is_last { 1.0 - pv * pv } else { silu_grad(pv) };
                    }
                    {
                        let gw = &mut inner_w.grad[wbase..wbase + in_w * out_w];
                        for (row, &dp) in d_p.iter().enumerate() {
                            if dp == 0.0 {
                                continue;
                            }
                            for (col, &iv) in in_j.iter().enumerate() {
                                gw[row * in_w + col] += dp * iv;
                            }
                        }
                        let gb = &mut inner_b.grad[bbase..bbase + out_w];
                        for (row, &dp) in d_p.iter().enumerate() {
                            gb[row] += dp;
                        }
                    }
                    let mut d_in = vec![0.0f32; in_w];
                    for col in 0..in_w {
                        let mut acc = 0.0;
                        for row in 0..out_w {
                            acc += inner_w.data[wbase + row * in_w + col] * d_p[row];
                        }
                        d_in[col] = acc;
                    }
                    d_out_next = d_in;
                }
                // After the loop d_out_next is the gradient w.r.t. the first
                // inner layer's input: micro-net outputs when depth-2, else
                // the gate/inner input itself.
                if has_micro {
                    let (units, d2, in2, block) = (micro_units, micro_d2, micro_in2, micro_block);
                    let mw = params.micro.as_mut().expect("micro params");
                    debug_assert_eq!(d_out_next.len(), units * d2);
                    let mstate = micro_carry.as_deref_mut().expect("micro carry");
                    let mt = tape.micro.as_ref().expect("micro tape");
                    let mut d_out2 = d_out_next.clone();
                    let mut d_in2_acc = vec![0.0f32; in2 + d2];
                    for kk in 0..units {
                        let ubase = (i * units + kk) * block;
                        let s2_off = (i * units + kk) * d2;
                        let mtoff = (t * n_cur + i) * units + kk;
                        let dm2 = &d_out2[kk * d2..(kk + 1) * d2];
                        let g2 = mt.g[mtoff];
                        let inv_s2 = mt.inv_s[mtoff];
                        let inv_y2 = mt.inv_y[mtoff];
                        let c2 = &mt.c[mtoff * d2..(mtoff + 1) * d2];
                        let s2_prev = &mt.s_prev[mtoff * d2..(mtoff + 1) * d2];
                        let delta2: Vec<f32> =
                            c2.iter().zip(s2_prev.iter()).map(|(&a, &b)| a - b).collect();
                        // Rebuild r2 = y2 * inv_y2 (out is stored post-gate).
                        let in_full = in2 + d2;
                        let wg2 = &mw.w.data[ubase..ubase + in_full];
                        let w21 = &mw.w.data[ubase + in_full + 1..ubase + in_full + 1 + d2 * in_full];
                        let p2m = &mw.w.data[ubase + in_full + 1 + d2 * in_full + d2..ubase + block];
                        let mut y2 = vec![0.0f32; d2];
                        for row in 0..d2 {
                            y2[row] = dot_slice(&p2m[row * d2..(row + 1) * d2], &delta2);
                        }
                        let mut r2 = vec![0.0f32; d2];
                        for (r_v, &y_v) in r2.iter_mut().zip(y2.iter()) {
                            *r_v = y_v * inv_y2;
                        }
                        let dg2a = dot_slice(dm2, &r2);
                        let mut dr2 = vec![0.0f32; d2];
                        for (dr_v, &dm_v) in dr2.iter_mut().zip(dm2.iter()) {
                            *dr_v = g2 * dm_v;
                        }
                        let mut dy2 = vec![0.0f32; d2];
                        rms_norm_backward(&y2, &dr2, inv_y2, &mut dy2);
                        {
                            let gw = &mut mw.w.grad[ubase + in2 + 1 + d2 * in2 + d2..ubase + block];
                            for row in 0..d2 {
                                for col in 0..d2 {
                                    gw[row * d2 + col] += dy2[row] * delta2[col];
                                }
                            }
                        }
                        let mut ddelta2 = vec![0.0f32; d2];
                        for col in 0..d2 {
                            let mut acc = 0.0;
                            for row in 0..d2 {
                                acc += p2m[row * d2 + col] * dy2[row];
                            }
                            ddelta2[col] = acc;
                        }
                        let ds2_new = &mstate[s2_off..s2_off + d2];
                        let dg2b = dot_slice(ds2_new, &delta2);
                        let mut ds2_direct = vec![0.0f32; d2];
                        let mut dc2v = vec![0.0f32; d2];
                        for dd in 0..d2 {
                            ds2_direct[dd] = (1.0 - g2) * ds2_new[dd];
                            dc2v[dd] = g2 * ds2_new[dd] + ddelta2[dd];
                        }
                        // in2v rebuild: [u, parent s_read, (lat), micro s2_read].
                        let mut in2v = vec![0.0f32; in2 + d2];
                        {
                            let s2_read: Vec<f32> = s2_prev
                                .iter()
                                .map(|&x| x * inv_s2)
                                .collect();
                            let s_read_parent: Vec<f32> = tape.s_prev[off..off + d]
                                .iter()
                                .map(|&x| x * tape.inv_s[t * n_cur + i])
                                .collect();
                            in2v[..d].copy_from_slice(&tape.u[off..off + d]);
                            in2v[d..2 * d].copy_from_slice(&s_read_parent);
                            if lateral {
                                // The lateral slot lives inside the first
                                // 2d + d entries; rebuilt from the tape.
                                for dd in 0..d {
                                    in2v[2 * d + dd] = if t > 0 {
                                        let mut acc = 0.0;
                                        for (j, &a) in lateral_w.data[i * n_cur..(i + 1) * n_cur].iter().enumerate() {
                                            acc += a * tape.m[mself_prev + j * d + dd];
                                        }
                                        acc
                                    } else {
                                        0.0
                                    };
                                }
                            }
                            in2v[in2..].copy_from_slice(&s2_read);
                        }
                        let mut dq2 = vec![0.0f32; d2];
                        for dd in 0..d2 {
                            dq2[dd] = dc2v[dd] * (1.0 - c2[dd] * c2[dd]);
                        }
                        {
                            let gw = &mut mw.w.grad[ubase + in_full + 1..ubase + in_full + 1 + d2 * in_full];
                            for (row, &dp) in dq2.iter().enumerate() {
                                for (col, &iv) in in2v[..in_full].iter().enumerate() {
                                    gw[row * in_full + col] += dp * iv;
                                }
                            }
                            let gb = &mut mw.w.grad[ubase + in_full + 1 + d2 * in_full..ubase + in_full + 1 + d2 * in_full + d2];
                            for (row, &dp) in dq2.iter().enumerate() {
                                gb[row] += dp;
                            }
                        }
                        let mut d_in2v = vec![0.0f32; in2 + d2];
                        for col in 0..in_full {
                            let mut acc = 0.0;
                            for row in 0..d2 {
                                acc += w21[row * in_full + col] * dq2[row];
                            }
                            d_in2v[col] = acc;
                        }
                        let dz2 = (dg2a + dg2b) * g2 * (1.0 - g2);
                        {
                            let gw = &mut mw.w.grad[ubase..ubase + in_full];
                            for (k, &iv) in in2v[..in_full].iter().enumerate() {
                                gw[k] += dz2 * iv;
                            }
                            mw.w.grad[ubase + in_full] += dz2;
                            for k in 0..in_full {
                                d_in2v[k] += dz2 * wg2[k];
                            }
                        }
                        let mut ds2_norm = vec![0.0f32; d2];
                        rms_norm_backward(s2_prev, &d_in2v[in2..in2 + d2], inv_s2, &mut ds2_norm);
                        for dd in 0..d2 {
                            mstate[s2_off + dd] =
                                ds2_direct[dd] - ddelta2[dd] + ds2_norm[dd];
                        }
                        for k in 0..in2 {
                            d_in2_acc[k] += d_in2v[k];
                        }
                    }
                    for k in 0..gate_in {
                        dinp[k] += d_in2_acc[k];
                    }
                } else {
                    for k in 0..gate_in {
                        dinp[k] += d_out_next[k];
                    }
                }
                // Gate backward.
                let dg_total = dg1 + dg2;
                let dz = dg_total * g * (1.0 - g);
                let inp_now = inp_rebuild(
                    &tape.u[off..off + d],
                    s_prev,
                    &tape.inv_s[t * n_cur + i],
                    gate_in,
                    d,
                    lateral,
                    &tape.m[mself_prev..mself_prev + n_cur * d],
                    n_cur,
                    t,
                    &lateral_w.data,
                    i,
                );
                {
                    let gw = &mut gate_w.grad[i * gate_in..(i + 1) * gate_in];
                    for (k, &iv) in inp_now.iter().enumerate() {
                        gw[k] += dz * iv;
                        dinp[k] += dz * gate_w.data[i * gate_in + k];
                    }
                    gate_b.grad[i] += dz;
                }
                // State carry for step t - 1.
                let mut ds_norm = vec![0.0f32; d];
                rms_norm_backward(s_prev, &dinp[d..2 * d], tape.inv_s[t * n_cur + i], &mut ds_norm);
                for dd in 0..d {
                    carry[i * d + dd] = ds_direct[dd] - ddelta[dd] + ds_norm[dd];
                }
                // Scalar edges.
                let du = &dinp[..d];
                for j in 0..n_prev {
                    let mut acc = 0.0;
                    for dd in 0..d {
                        acc += du[dd] * prev[mb + j * d + dd];
                    }
                    edge.grad[i * n_prev + j] += acc;
                    let w = edge.data[i * n_prev + j];
                    if w != 0.0 {
                        for dd in 0..d {
                            adj_out[t * n_prev * d + j * d + dd] += w * du[dd];
                        }
                    }
                }
                // Lateral feedback: gradients flow to the layer's own packets
                // at step t - 1.
                if lateral && t > 0 {
                    let dlat = &dinp[2 * d..3 * d];
                    for j in 0..n_cur {
                        let mut acc = 0.0;
                        for dd in 0..d {
                            acc += dlat[dd] * tape.m[mself_prev + j * d + dd];
                        }
                        lateral_w.grad[i * n_cur + j] += acc;
                        let a = lateral_w.data[i * n_cur + j];
                        if a != 0.0 {
                            for dd in 0..d {
                                adj_in[(t - 1) * n_cur * d + j * d + dd] += a * dlat[dd];
                            }
                        }
                    }
                }
                // Embedding VJP for layer 0.
                if l == 0 {
                    let e = self.cfg.embed_width();
                    let row = tokens[t] * e;
                    for j in 0..n_prev {
                        for dd in 0..d {
                            self.embed.grad[row + j * d + dd] +=
                                adj_out[t * n_prev * d + j * d + dd];
                        }
                    }
                }
            }
        }
        self.adj_m[l] = adj_in;
    }
}

/// Rebuild `[u, s_read, (lateral)]` from the tape for the backward pass.
#[allow(clippy::too_many_arguments)]
fn inp_rebuild(
    u: &[f32],
    s_prev: &[f32],
    inv_s: &f32,
    gate_in: usize,
    d: usize,
    lateral: bool,
    m_self_prev: &[f32],
    n_cur: usize,
    t: usize,
    lateral_w: &[f32],
    i: usize,
) -> Vec<f32> {
    let mut inp = vec![0.0f32; gate_in];
    inp[..d].copy_from_slice(u);
    for (dd, &s) in s_prev.iter().enumerate() {
        inp[d + dd] = s * inv_s;
    }
    if lateral && t > 0 {
        for j in 0..n_cur {
            let a = lateral_w[i * n_cur + j];
            if a != 0.0 {
                for dd in 0..d {
                    inp[2 * d + dd] += a * m_self_prev[j * d + dd];
                }
            }
        }
    }
    inp
}

// =============================================================================
// SHARED LOSS
// =============================================================================

/// Mean cross-entropy over `t_len` positions with the mean-loss gradient
/// convention. Returns `(loss, dlogits)` where `dlogits` is row-major
/// `(t_len, d_vocab)`.
pub fn softmax_ce(logits: &[f32], targets: &[usize], d_vocab: usize, t_len: usize) -> (f32, Vec<f32>) {
    assert_eq!(logits.len(), t_len * d_vocab);
    let mut loss = 0.0f64;
    let mut dlogits = vec![0.0f32; t_len * d_vocab];
    for t in 0..t_len {
        let row = &logits[t * d_vocab..(t + 1) * d_vocab];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        let mut exps = vec![0.0f32; d_vocab];
        for (vi, &x) in row.iter().enumerate() {
            let ex = (x - max).exp();
            exps[vi] = ex;
            sum += ex;
        }
        let inv = 1.0 / sum;
        let tgt = targets[t];
        loss += (-(exps[tgt] * inv).max(1e-12f32).ln()) as f64;
        for vi in 0..d_vocab {
            dlogits[t * d_vocab + vi] =
                (exps[vi] * inv - if vi == tgt { 1.0 } else { 0.0 }) / t_len as f32;
        }
    }
    ((loss / t_len as f64) as f32, dlogits)
}

// =============================================================================
// PARAMETER-MATCHED GRU BASELINE
// =============================================================================

/// Stacked scalar-neuron GRU baseline: every hidden unit is a scalar neuron
/// with the standard reset/update/new gates. Same surface as the nested model
/// (single-sequence forward, mean CE, AdamW) so the ablation isolates the
/// architecture, not the trainer.
#[derive(Clone, Debug)]
pub struct GruConfig {
    pub d_vocab: usize,
    pub embed_width: usize,
    pub hidden: Vec<usize>,
    pub chunk_len: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
    pub eps: f32,
}

impl GruConfig {
    pub fn validate(&self) {
        assert!(self.d_vocab > 0 && self.embed_width > 0 && self.chunk_len > 0);
        assert!(!self.hidden.is_empty() && self.hidden.iter().all(|&h| h > 0));
        assert!(self.lr.is_finite() && self.lr > 0.0 && self.eps.is_finite() && self.eps > 0.0);
        assert!(self.beta1 >= 0.0 && self.beta1 < 1.0 && self.beta2 >= 0.0 && self.beta2 < 1.0);
        assert!(self.weight_decay.is_finite() && self.weight_decay >= 0.0);
    }

    pub fn head_width(&self) -> usize {
        self.hidden[self.hidden.len() - 1]
    }
}

pub struct GruLayerParams {
    /// Input-side weights, row-major `(3H, in)`, gate order reset, update, new.
    pub w_x: ParamMatrix,
    /// Hidden-side weights, row-major `(3H, H)`.
    pub w_h: ParamMatrix,
    pub b_x: ParamVector,
    pub b_h: ParamVector,
}

struct GruTape {
    h_prev: Vec<f32>,
    r: Vec<f32>,
    z: Vec<f32>,
    n: Vec<f32>,
    hn: Vec<f32>,
    h: Vec<f32>,
}

pub struct GruModel {
    pub cfg: GruConfig,
    pub step_counter: usize,
    embed: ParamMatrix,
    unembed: ParamMatrix,
    layers: Vec<GruLayerParams>,
    states: Vec<Vec<f32>>,
    tapes: Vec<GruTape>,
    prev_h: Vec<f32>,
    logits: Vec<f32>,
    feats: Vec<f32>,
    adj_h: Vec<Vec<f32>>,
    adj_input: Vec<f32>,
    carry: Vec<Vec<f32>>,
    last_tokens: Vec<usize>,
}

impl GruModel {
    pub fn new(cfg: GruConfig, seed: u64) -> Self {
        cfg.validate();
        let mut rng = SimpleRng::new(seed ^ 0x9e37_79b9_9f4a_7c15);
        let mut layers = Vec::with_capacity(cfg.hidden.len());
        let mut in_w = cfg.embed_width;
        for &h in &cfg.hidden {
            let w_x = ParamMatrix::random_xavier(3 * h, in_w, &mut rng);
            let w_h = ParamMatrix::random_xavier(3 * h, h, &mut rng);
            layers.push(GruLayerParams {
                w_x,
                w_h,
                b_x: ParamVector::new(3 * h, 0.0),
                b_h: ParamVector::new(3 * h, 0.0),
            });
            in_w = h;
        }
        let embed = ParamMatrix::random_xavier(cfg.d_vocab, cfg.embed_width, &mut rng);
        let top = cfg.head_width();
        let unembed = ParamMatrix::random_xavier(cfg.d_vocab, top, &mut rng);
        let t = cfg.chunk_len;
        let mut tapes = Vec::with_capacity(cfg.hidden.len());
        let mut states = Vec::with_capacity(cfg.hidden.len());
        let mut carry = Vec::with_capacity(cfg.hidden.len());
        let mut adj_h = Vec::with_capacity(cfg.hidden.len());
        for &h in &cfg.hidden {
            let th = t * h;
            tapes.push(GruTape {
                h_prev: vec![0.0; th],
                r: vec![0.0; th],
                z: vec![0.0; th],
                n: vec![0.0; th],
                hn: vec![0.0; th],
                h: vec![0.0; th],
            });
            states.push(vec![0.0; h]);
            carry.push(vec![0.0; h]);
            adj_h.push(vec![0.0; th]);
        }
        let max_in = cfg
            .hidden
            .iter()
            .copied()
            .chain(std::iter::once(cfg.embed_width))
            .max()
            .unwrap();
        Self {
            step_counter: 0,
            embed,
            unembed,
            layers,
            states,
            tapes,
            prev_h: vec![0.0; t * max_in],
            logits: vec![0.0; t * cfg.d_vocab],
            feats: vec![0.0; t * top],
            adj_h,
            adj_input: vec![0.0; t * cfg.embed_width],
            carry,
            last_tokens: Vec::new(),
            cfg,
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.embed.data.len()
            + self.unembed.data.len()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.w_x.data.len() + l.w_h.data.len() + l.b_x.data.len() + l.b_h.data.len()
                })
                .sum::<usize>()
    }

    pub fn core_parameter_count(&self) -> usize {
        self.parameter_count() - self.embed.data.len() - self.unembed.data.len()
    }

    pub fn breakdown(&self) -> Value {
        let per_layer: Vec<Value> = self
            .layers
            .iter()
            .map(|l| {
                json!({
                    "w_x": l.w_x.data.len(),
                    "w_h": l.w_h.data.len(),
                    "biases": l.b_x.data.len() + l.b_h.data.len(),
                })
            })
            .collect();
        json!({
            "embed": self.embed.data.len(),
            "unembed": self.unembed.data.len(),
            "layers": per_layer,
            "core": self.core_parameter_count(),
            "total": self.parameter_count(),
        })
    }

    pub fn reset_state(&mut self) {
        for s in &mut self.states {
            s.fill(0.0);
        }
    }

    pub fn zero_gradients(&mut self) {
        self.embed.zero_grad();
        self.unembed.zero_grad();
        for l in &mut self.layers {
            l.w_x.zero_grad();
            l.w_h.zero_grad();
            l.b_x.zero_grad();
            l.b_h.zero_grad();
        }
    }

    pub fn global_grad_norm(&self) -> f32 {
        let mut sq = self.embed.grad.iter().map(|&g| g * g).sum::<f32>()
            + self.unembed.grad.iter().map(|&g| g * g).sum::<f32>();
        for l in &self.layers {
            for p in [&l.w_x, &l.w_h] {
                sq += p.grad.iter().map(|&g| g * g).sum::<f32>();
            }
            for p in [&l.b_x, &l.b_h] {
                sq += p.grad.iter().map(|&g| g * g).sum::<f32>();
            }
        }
        sq.sqrt()
    }

    pub fn scale_gradients(&mut self, s: f32) {
        self.embed.grad.iter_mut().for_each(|g| *g *= s);
        self.unembed.grad.iter_mut().for_each(|g| *g *= s);
        for l in &mut self.layers {
            l.w_x.grad.iter_mut().for_each(|g| *g *= s);
            l.w_h.grad.iter_mut().for_each(|g| *g *= s);
            l.b_x.grad.iter_mut().for_each(|g| *g *= s);
            l.b_h.grad.iter_mut().for_each(|g| *g *= s);
        }
    }

    pub fn apply_adamw(&mut self, lr: f32, max_norm: Option<f32>) {
        if let Some(cap) = max_norm {
            let norm = self.global_grad_norm();
            if norm.is_finite() && norm > cap && norm > 0.0 {
                self.scale_gradients(cap / norm);
            }
        }
        self.step_counter += 1;
        let (b1, b2, wd, eps) = (self.cfg.beta1, self.cfg.beta2, self.cfg.weight_decay, self.cfg.eps);
        let step = self.step_counter;
        self.embed.step_adamw(lr, b1, b2, wd, eps, step);
        self.unembed.step_adamw(lr, b1, b2, wd, eps, step);
        for l in &mut self.layers {
            l.w_x.step_adamw(lr, b1, b2, wd, eps, step);
            l.w_h.step_adamw(lr, b1, b2, wd, eps, step);
            l.b_x.step_adamw(lr, b1, b2, wd, eps, step);
            l.b_h.step_adamw(lr, b1, b2, wd, eps, step);
        }
    }
}


impl GruModel {
    fn forward_layer(&mut self, l: usize, t_len: usize) {
        let h = self.cfg.hidden[l];
        let in_w = if l == 0 {
            self.cfg.embed_width
        } else {
            self.cfg.hidden[l - 1]
        };
        // Snapshot the incoming stream for this layer.
        if l == 0 {
            for (t, &tok) in self.last_tokens.iter().take(t_len).enumerate() {
                let src = &self.embed.data[tok * in_w..(tok + 1) * in_w];
                self.prev_h[t * in_w..(t + 1) * in_w].copy_from_slice(src);
            }
        } else {
            self.prev_h[..t_len * in_w].copy_from_slice(&self.tapes[l - 1].h[..t_len * in_w]);
        }
        let params = &self.layers[l];
        let tape = &mut self.tapes[l];
        let state = &mut self.states[l];
        let prev = &self.prev_h;
        let wx = &params.w_x.data;
        let wh = &params.w_h.data;
        let bx = &params.b_x.data;
        let bh = &params.b_h.data;
        for t in 0..t_len {
            let x = &prev[t * in_w..(t + 1) * in_w];
            let off = t * h;
            tape.h_prev[off..off + h].copy_from_slice(&state[..h]);
            let mut pre3x = vec![0.0f32; 3 * h];
            let mut pre3h = vec![0.0f32; 3 * h];
            for row in 0..3 * h {
                pre3x[row] = dot_slice(&wx[row * in_w..(row + 1) * in_w], x);
            }
            for row in 0..3 * h {
                pre3h[row] = dot_slice(&wh[row * h..(row + 1) * h], &state[..h]);
            }
            for i in 0..h {
                let pre_r = pre3x[i] + pre3h[i] + bx[i] + bh[i];
                let pre_z = pre3x[h + i] + pre3h[h + i] + bx[h + i] + bh[h + i];
                let hn_i = pre3h[2 * h + i] + bh[2 * h + i];
                let r_i = sigmoid(pre_r);
                let z_i = sigmoid(pre_z);
                let pre_n = pre3x[2 * h + i] + bx[2 * h + i] + r_i * hn_i;
                let n_i = pre_n.tanh();
                tape.r[off + i] = r_i;
                tape.z[off + i] = z_i;
                tape.n[off + i] = n_i;
                tape.hn[off + i] = hn_i;
                let h_new = (1.0 - z_i) * n_i + z_i * state[i];
                tape.h[off + i] = h_new;
                state[i] = h_new;
            }
        }
    }

    pub fn forward_loss(&mut self, tokens: &[usize], targets: &[usize]) -> (f32, Vec<f32>) {
        let t_len = tokens.len();
        assert!(t_len > 0 && t_len <= self.cfg.chunk_len);
        assert_eq!(targets.len(), t_len);
        self.last_tokens = tokens.to_vec();
        for l in 0..self.cfg.hidden.len() {
            self.forward_layer(l, t_len);
        }
        let top = self.cfg.head_width();
        let v = self.cfg.d_vocab;
        let last = self.cfg.hidden.len() - 1;
        for t in 0..t_len {
            let src = &self.tapes[last].h[t * top..(t + 1) * top];
            self.feats[t * top..(t + 1) * top].copy_from_slice(src);
        }
        for t in 0..t_len {
            let feats = &self.feats[t * top..(t + 1) * top];
            for vi in 0..v {
                self.logits[t * v + vi] =
                    dot_slice(&self.unembed.data[vi * top..(vi + 1) * top], feats);
            }
        }
        softmax_ce(&self.logits, targets, v, t_len)
    }

    pub fn backward(&mut self, dlogits: &[f32]) {
        let t_len = self.last_tokens.len();
        let top = self.cfg.head_width();
        let v = self.cfg.d_vocab;
        let last = self.cfg.hidden.len() - 1;
        for t in 0..t_len {
            for vi in 0..v {
                let dl = dlogits[t * v + vi];
                if dl == 0.0 {
                    continue;
                }
                let feats = &self.feats[t * top..(t + 1) * top];
                for f in 0..top {
                    self.unembed.grad[vi * top + f] += dl * feats[f];
                }
                let w = &self.unembed.data[vi * top..(vi + 1) * top];
                for (f, &wv) in w.iter().enumerate() {
                    self.adj_h[last][t * top + f] += dl * wv;
                }
            }
        }
        for l in (0..self.cfg.hidden.len()).rev() {
            self.backward_layer(l, t_len);
        }
    }

    fn backward_layer(&mut self, l: usize, t_len: usize) {
        let h = self.cfg.hidden[l];
        let in_w = if l == 0 {
            self.cfg.embed_width
        } else {
            self.cfg.hidden[l - 1]
        };
        let mut adj_in = std::mem::take(&mut self.adj_h[l]);
        self.carry[l].fill(0.0);
        let cfg = self.cfg.clone();
        let tokens = self.last_tokens.clone();
        {
            let params = &mut self.layers[l];
            let tape = &self.tapes[l];
            let carry = &mut self.carry[l];
            let adj_out: &mut Vec<f32> = if l == 0 {
                self.adj_input.fill(0.0);
                &mut self.adj_input
            } else {
                self.adj_h[l - 1].fill(0.0);
                &mut self.adj_h[l - 1]
            };
            let wx = &mut params.w_x;
            let wh = &mut params.w_h;
            let bx = &mut params.b_x;
            let bh = &mut params.b_h;
            for t in (0..t_len).rev() {
                let off = t * h;
                let dh = adj_in[off..off + h].to_vec();
                let h_prev = tape.h_prev[off..off + h].to_vec();
                let r = tape.r[off..off + h].to_vec();
                let z = tape.z[off..off + h].to_vec();
                let n = tape.n[off..off + h].to_vec();
                let hn = tape.hn[off..off + h].to_vec();
                // Input snapshot: embedding row for layer 0, previous layer's
                // hidden state otherwise.
                let x: Vec<f32> = if l == 0 {
                    let e = cfg.embed_width;
                    let tok = tokens[t];
                    self.embed.data[tok * e..(tok + 1) * e].to_vec()
                } else {
                    self.tapes[l - 1].h[t * in_w..(t + 1) * in_w].to_vec()
                };
                // Gradients through h' = (1 - z) * n + z * h_prev.
                let mut dz = vec![0.0f32; h];
                let mut dn = vec![0.0f32; h];
                for i in 0..h {
                    dz[i] = dh[i] * (h_prev[i] - n[i]);
                    dn[i] = dh[i] * (1.0 - z[i]);
                }
                let mut dn_pre = vec![0.0f32; h];
                let mut dr = vec![0.0f32; h];
                for i in 0..h {
                    dn_pre[i] = dn[i] * (1.0 - n[i] * n[i]);
                    dr[i] = dn_pre[i] * hn[i];
                }
                let mut dz_pre = vec![0.0f32; h];
                let mut dr_pre = vec![0.0f32; h];
                for i in 0..h {
                    dz_pre[i] = dz[i] * z[i] * (1.0 - z[i]);
                    dr_pre[i] = dr[i] * r[i] * (1.0 - r[i]);
                }
                // Weight gradients. Rows of w_x / w_h: r block [0..H),
                // z block [H..2H), n block [2H..3H).
                for i in 0..h {
                    for c in 0..in_w {
                        let xv = x[c];
                        wx.grad[(0 * h + i) * in_w + c] += dr_pre[i] * xv;
                        wx.grad[(1 * h + i) * in_w + c] += dz_pre[i] * xv;
                        wx.grad[(2 * h + i) * in_w + c] += dn_pre[i] * xv;
                    }
                    for c in 0..h {
                        let hv = h_prev[c];
                        wh.grad[(0 * h + i) * h + c] += dr_pre[i] * hv;
                        wh.grad[(1 * h + i) * h + c] += dz_pre[i] * hv;
                        wh.grad[(2 * h + i) * h + c] += dn_pre[i] * r[i] * hv;
                    }
                    bx.grad[i] += dr_pre[i];
                    bx.grad[h + i] += dz_pre[i];
                    bx.grad[2 * h + i] += dn_pre[i];
                    bh.grad[i] += dr_pre[i];
                    bh.grad[h + i] += dz_pre[i];
                    bh.grad[2 * h + i] += dn_pre[i] * r[i];
                }
                // Backprop into the input and the previous hidden state.
                let mut dx = vec![0.0f32; in_w];
                for i in 0..h {
                    let drz = dr_pre[i] + dz_pre[i];
                    for c in 0..in_w {
                        dx[c] += wx.data[(0 * h + i) * in_w + c] * drz
                            + wx.data[(2 * h + i) * in_w + c] * dn_pre[i];
                    }
                    for c in 0..h {
                        carry[c] += wh.data[(0 * h + i) * h + c] * drz
                            + wh.data[(2 * h + i) * h + c] * dn_pre[i] * r[i];
                    }
                    carry[i] += dh[i] * z[i];
                }
                if l == 0 {
                    let e = cfg.embed_width;
                    let tok = tokens[t];
                    for c in 0..in_w {
                        self.embed.grad[tok * e + c] += dx[c];
                    }
                } else {
                    for c in 0..in_w {
                        adj_out[t * in_w + c] += dx[c];
                    }
                }
                // Propagate the h_prev gradient into step t - 1 (BPTT carry).
                if t > 0 {
                    for c in 0..h {
                        adj_in[(t - 1) * h + c] += carry[c];
                        carry[c] = 0.0;
                    }
                }
            }
        }
        self.adj_h[l] = adj_in;
    }
}

// =============================================================================
// DIAGNOSTICS
// =============================================================================

fn mean_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// Mean pairwise cosine similarity across neurons within a layer, averaged
/// over time, for `(rows, cols, width)` flat buffers: rows are time steps,
/// cols are neurons, `width` is the vector width per neuron.
fn mean_pairwise_cosine(buf: &[f32], t_len: usize, n_cur: usize, width: usize) -> f64 {
    if n_cur < 2 || t_len == 0 {
        return 1.0;
    }
    let mut total = 0.0f64;
    let mut count = 0.0f64;
    for t in 0..t_len {
        for i in 0..n_cur {
            for j in (i + 1)..n_cur {
                let a = &buf[(t * n_cur + i) * width..(t * n_cur + i + 1) * width];
                let b = &buf[(t * n_cur + j) * width..(t * n_cur + j + 1) * width];
                total += cosine(a, b);
                count += 1.0;
            }
        }
    }
    if count == 0.0 {
        1.0
    } else {
        total / count
    }
}

impl NestedNeuronModel {
    /// Per-layer gate statistics from the last forward pass.
    pub fn gate_diagnostics(&self) -> Value {
        let t_len = self.last_tokens.len().max(1);
        let layers: Vec<Value> = self
            .cfg
            .layer_neurons
            .iter()
            .enumerate()
            .map(|(l, &n_cur)| {
                let g: Vec<f64> = self.tape[l].g[..t_len * n_cur]
                    .iter()
                    .map(|&x| x as f64)
                    .collect();
                let (mean, std) = mean_std(&g);
                json!({ "g_mean": mean, "g_std": std })
            })
            .collect();
        json!({ "layers": layers })
    }

    /// Mean pairwise cosine similarity of private states and outgoing packets,
    /// per layer, from the last forward pass (specialization check).
    pub fn cosines(&self) -> Value {
        let t_len = self.last_tokens.len().max(1);
        let d = self.cfg.d_msg;
        let layers: Vec<Value> = self
            .cfg
            .layer_neurons
            .iter()
            .enumerate()
            .map(|(l, &n_cur)| {
                let s_cos = mean_pairwise_cosine(&self.tape[l].s_prev, t_len, n_cur, d);
                let m_cos = mean_pairwise_cosine(&self.tape[l].m, t_len, n_cur, d);
                json!({ "s_cos": s_cos, "m_cos": m_cos })
            })
            .collect();
        json!({ "layers": layers })
    }

    /// L2 gradient norm per layer plus the embedding and head contributions.
    pub fn layer_grad_norms(&self) -> Value {
        let layers: Vec<Value> = self
            .layers
            .iter()
            .map(|p| json!({ "grad_norm": p.grad_norm_sq().sqrt() }))
            .collect();
        let embed = self.embed.grad.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt();
        let unembed = self
            .unembed
            .grad
            .iter()
            .map(|&g| (g as f64) * (g as f64))
            .sum::<f64>()
            .sqrt();
        json!({ "layers": layers, "embed": embed, "unembed": unembed })
    }
}

impl GruModel {
    /// Update-gate statistics per layer: the GRU analog of the nested gate.
    pub fn gate_diagnostics(&self) -> Value {
        let t_len = self.last_tokens.len().max(1);
        let layers: Vec<Value> = self
            .cfg
            .hidden
            .iter()
            .enumerate()
            .map(|(l, &h)| {
                let g: Vec<f64> = self.tapes[l].z[..t_len * h]
                    .iter()
                    .map(|&x| x as f64)
                    .collect();
                let (mean, std) = mean_std(&g);
                json!({ "g_mean": mean, "g_std": std, "gate": "gru_update_z" })
            })
            .collect();
        json!({ "layers": layers })
    }

    pub fn cosines(&self) -> Value {
        let t_len = self.last_tokens.len().max(1);
        let layers: Vec<Value> = self
            .cfg
            .hidden
            .iter()
            .enumerate()
            .map(|(l, &h)| {
                let s_cos = mean_pairwise_cosine(&self.tapes[l].h_prev, t_len, h, 1);
                let m_cos = mean_pairwise_cosine(&self.tapes[l].h, t_len, h, 1);
                json!({ "s_cos": s_cos, "m_cos": m_cos, "note": "scalar units, per-unit value cosine" })
            })
            .collect();
        json!({ "layers": layers })
    }

    pub fn layer_grad_norms(&self) -> Value {
        let layers: Vec<Value> = self
            .layers
            .iter()
            .map(|l| {
                let sq: f64 = l
                    .w_x
                    .grad
                    .iter()
                    .chain(l.w_h.grad.iter())
                    .chain(l.b_x.grad.iter())
                    .chain(l.b_h.grad.iter())
                    .map(|&g| (g as f64) * (g as f64))
                    .sum();
                json!({ "grad_norm": sq.sqrt() })
            })
            .collect();
        let embed = self.embed.grad.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt();
        let unembed = self
            .unembed
            .grad
            .iter()
            .map(|&g| (g as f64) * (g as f64))
            .sum::<f64>()
            .sqrt();
        json!({ "layers": layers, "embed": embed, "unembed": unembed })
    }
}

// =============================================================================
// PARAMETER-MATCHED BASELINE SOLVER
// =============================================================================

/// Grid-search a two-layer GRU `(H1, H2)` whose total parameters (embedding,
/// head, core) match `target_total` within `tolerance`. Returns the config and
/// the achieved relative deviation.
pub fn gru_config_matching(
    target_total: usize,
    d_vocab: usize,
    embed_width: usize,
    chunk_len: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
    eps: f32,
) -> (GruConfig, f64) {
    let v = d_vocab as f64;
    let e = embed_width as f64;
    let embed = v * e;
    let mut best: Option<(f64, usize, usize)> = None;
    for h1 in (8..=512).step_by(8) {
        for h2 in (8..=512).step_by(8) {
            let h1f = h1 as f64;
            let h2f = h2 as f64;
            let core = 3.0 * h1f * e + 3.0 * h1f * h1f + 6.0 * h1f
                + 3.0 * h2f * h1f + 3.0 * h2f * h2f + 6.0 * h2f;
            let total = embed + v * h2f + core;
            let diff = (total - target_total as f64).abs();
            if best.map_or(true, |(bd, _, _)| diff < bd) {
                best = Some((diff, h1, h2));
            }
        }
    }
    let (_, h1, h2) = best.expect("grid search always produces a candidate");
    let cfg = GruConfig {
        d_vocab,
        embed_width,
        hidden: vec![h1, h2],
        chunk_len,
        lr,
        beta1,
        beta2,
        weight_decay,
        eps,
    };
    let diff = best.unwrap().0 / target_total as f64;
    (cfg, diff)
}

// =============================================================================
// BENCH A: MULTI-VARIABLE INTERFERENCE / DELAYED SELECTIVE COPY
// =============================================================================

/// Multi-variable interference task. A sequence stores `(var_i, val_i)` pairs
/// for `n_vars` variables, runs a random-symbol delay, then queries the
/// variables in a scrambled order; right after `query_i` the model must emit
/// `val_i`. Full-sequence cross-entropy trains every arm; accuracy is measured
/// only at the answer positions.
#[derive(Clone, Debug)]
pub struct TaskSpec {
    pub n_sym: usize,
    pub n_vars: usize,
    pub t_total: usize,
    pub store_end: usize,
    pub recall_start: usize,
}

impl TaskSpec {
    pub fn vocab(&self) -> usize {
        3 * self.n_sym + 1
    }

    pub fn pad(&self) -> usize {
        3 * self.n_sym
    }

    /// The default 8-variable, 48-step task.
    pub fn multi() -> Self {
        Self {
            n_sym: 8,
            n_vars: 8,
            t_total: 48,
            store_end: 22,
            recall_start: 30,
        }
    }

    /// Tiny variant for unit tests and the depth-2 sanity run.
    pub fn tiny() -> Self {
        Self {
            n_sym: 4,
            n_vars: 2,
            t_total: 16,
            store_end: 6,
            recall_start: 10,
        }
    }
}

fn fisher_yates(xs: &mut [usize], rng: &mut SimpleRng) {
    for i in (1..xs.len()).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        xs.swap(i, j);
    }
}

/// One task sequence: `(inputs, targets, answer positions with values)`.
/// `n` positions in `[lo, hi]` (inclusive) with pairwise gap >= 2, drawn by
/// distributing the window's slack across gap widths plus a random start.
/// Constructive, so generation never stalls on rejection sampling.
fn spaced_positions(rng: &mut SimpleRng, lo: usize, hi: usize, n: usize) -> Vec<usize> {
    let span_avail = hi - lo;
    let min_span = 2 * (n - 1);
    assert!(span_avail >= min_span, "window too small for {} spaced slots", n);
    let extra = span_avail - min_span;
    let start_off = (rng.next_u32() as usize) % (extra + 1);
    let mut rem = extra - start_off;
    let mut gaps = vec![2usize; n - 1];
    for g in gaps.iter_mut() {
        if rem == 0 {
            break;
        }
        let take = (rng.next_u32() as usize) % (rem + 1);
        *g += take;
        rem -= take;
    }
    let mut pos = Vec::with_capacity(n);
    let mut p = lo + start_off;
    pos.push(p);
    for g in gaps {
        p += g;
        pos.push(p);
    }
    pos
}

pub fn gen_task_seq(rng: &mut SimpleRng, spec: &TaskSpec) -> (Vec<usize>, Vec<usize>, Vec<(usize, usize)>) {
    let pad = spec.pad();
    let mut inputs = vec![0usize; spec.t_total];
    for t in 0..spec.t_total {
        inputs[t] = (rng.next_u32() as usize) % spec.n_sym;
    }
    // Store phase: `var_i` at p, `val_i` at p+1, non-overlapping pairs.
    let store_pos = spaced_positions(rng, 0, spec.store_end - 2, spec.n_vars);
    let mut order: Vec<usize> = (0..spec.n_vars).collect();
    fisher_yates(&mut order, rng);
    let mut vals = vec![0usize; spec.n_vars];
    for (idx, &p) in store_pos.iter().enumerate() {
        let var = order[idx];
        let val = (rng.next_u32() as usize) % spec.n_sym;
        inputs[p] = spec.n_sym + var;
        inputs[p + 1] = val;
        vals[var] = val;
    }
    // Recall phase: `query_i` at q, answer `val_i` at q+1; gap >= 2 so an
    // answer token never collides with the next query token.
    let query_pos = spaced_positions(rng, spec.recall_start, spec.t_total - 2, spec.n_vars);
    let mut qorder: Vec<usize> = (0..spec.n_vars).collect();
    fisher_yates(&mut qorder, rng);
    let mut answers = Vec::with_capacity(spec.n_vars);
    for (idx, &q) in query_pos.iter().enumerate() {
        let var = qorder[idx];
        inputs[q] = 2 * spec.n_sym + var;
        answers.push((q, vals[var]));
    }
    // Next-token targets everywhere except the answer positions, which carry
    // the recalled value.
    let mut targets = vec![pad; spec.t_total];
    for t in 0..spec.t_total - 1 {
        targets[t] = inputs[t + 1];
    }
    for &(q, val) in &answers {
        targets[q] = val;
    }
    (inputs, targets, answers)
}

pub struct TaskDataset {
    pub train: Vec<(Vec<usize>, Vec<usize>, Vec<(usize, usize)>)>,
    pub val: Vec<(Vec<usize>, Vec<usize>, Vec<(usize, usize)>)>,
    pub spec: TaskSpec,
}

pub fn gen_task_dataset(seed: u64, n_train: usize, n_val: usize, spec: &TaskSpec) -> TaskDataset {
    let mut rng = SimpleRng::new(seed);
    let mut train = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        train.push(gen_task_seq(&mut rng, spec));
    }
    let mut val = Vec::with_capacity(n_val);
    for _ in 0..n_val {
        val.push(gen_task_seq(&mut rng, spec));
    }
    TaskDataset { train, val, spec: spec.clone() }
}

// =============================================================================
// BENCH HARNESS
// =============================================================================

/// One evaluation/training sequence: token inputs, next-token targets plus
/// any answer positions `(position, value)` used for accuracy scoring.
#[derive(Clone, Debug)]
pub struct Seq {
    pub inputs: Vec<usize>,
    pub targets: Vec<usize>,
    pub answers: Vec<(usize, usize)>,
}

impl Seq {
    pub fn from_task(inputs: Vec<usize>, targets: Vec<usize>, answers: Vec<(usize, usize)>) -> Seq {
        assert_eq!(inputs.len(), targets.len());
        Seq { inputs, targets, answers }
    }

    /// Chunk a raw token stream into non-overlapping next-token windows.
    pub fn chunk_lm(tokens: &[usize], chunk_len: usize) -> Vec<Seq> {
        assert!(chunk_len >= 2);
        let mut seqs = Vec::new();
        let mut i = 0;
        while i + chunk_len + 1 <= tokens.len() {
            seqs.push(Seq {
                inputs: tokens[i..i + chunk_len].to_vec(),
                targets: tokens[i + 1..i + 1 + chunk_len].to_vec(),
                answers: Vec::new(),
            });
            i += chunk_len;
        }
        seqs
    }

    pub fn vocab_bound(&self) -> usize {
        self.inputs
            .iter()
            .chain(self.targets.iter())
            .chain(self.answers.iter().map(|(p, v)| { let _ = p; v }))
            .copied()
            .max()
            .unwrap_or(0)
            + 1
    }
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in xs.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Uniform bench interface over the three arms so the training schedule,
/// evaluation protocol and reporting are bit-identical across the comparison.
pub trait BenchArm {
    fn parameter_count(&self) -> usize;
    /// Accumulate gradients over the batch, then apply one AdamW update.
    fn train_step(&mut self, batch: &[Seq], lr: f32, clip: Option<f32>) -> f32;
    /// Reset the recurrent state per sequence and score loss + answer accuracy.
    fn eval(&mut self, seqs: &[Seq]) -> Value;
    /// Snapshot of gate statistics, cosine similarities and gradient norms.
    fn diagnostics(&self) -> Value;
}

impl BenchArm for NestedNeuronModel {
    fn parameter_count(&self) -> usize {
        self.parameter_count()
    }

    fn train_step(&mut self, batch: &[Seq], lr: f32, clip: Option<f32>) -> f32 {
        self.zero_gradients();
        let mut total = 0.0f64;
        for seq in batch {
            self.reset_state();
            let (loss, dlogits) = self.forward_loss(&seq.inputs, &seq.targets);
            self.backward(&dlogits);
            total += loss as f64;
        }
        self.apply_adamw(lr, clip);
        (total / batch.len() as f64) as f32
    }

    fn eval(&mut self, seqs: &[Seq]) -> Value {
        let mut loss = 0.0f64;
        let mut correct = 0usize;
        let mut total_answers = 0usize;
        let v = self.cfg.d_vocab;
        for seq in seqs {
            self.reset_state();
            let (l, _) = self.forward_loss(&seq.inputs, &seq.targets);
            loss += l as f64;
            for &(pos, val) in &seq.answers {
                let pred = argmax(&self.logits[pos * v..(pos + 1) * v]);
                if pred == val {
                    correct += 1;
                }
                total_answers += 1;
            }
        }
        let acc_v = if total_answers > 0 {
            json!(correct as f64 / total_answers as f64)
        } else {
            Value::Null
        };
        json!({
            "loss": loss / seqs.len().max(1) as f64,
            "acc": acc_v,
            "n_answers": total_answers,
        })
    }

    fn diagnostics(&self) -> Value {
        json!({
            "gates": self.gate_diagnostics(),
            "cosines": self.cosines(),
            "grad_norms": self.layer_grad_norms(),
            "global_grad_norm": self.global_grad_norm(),
        })
    }
}

impl BenchArm for GruModel {
    fn parameter_count(&self) -> usize {
        self.parameter_count()
    }

    fn train_step(&mut self, batch: &[Seq], lr: f32, clip: Option<f32>) -> f32 {
        self.zero_gradients();
        let mut total = 0.0f64;
        for seq in batch {
            self.reset_state();
            let (loss, dlogits) = self.forward_loss(&seq.inputs, &seq.targets);
            self.backward(&dlogits);
            total += loss as f64;
        }
        self.apply_adamw(lr, clip);
        (total / batch.len() as f64) as f32
    }

    fn eval(&mut self, seqs: &[Seq]) -> Value {
        let mut loss = 0.0f64;
        let mut correct = 0usize;
        let mut total_answers = 0usize;
        let v = self.cfg.d_vocab;
        for seq in seqs {
            self.reset_state();
            let (l, _) = self.forward_loss(&seq.inputs, &seq.targets);
            loss += l as f64;
            for &(pos, val) in &seq.answers {
                let pred = argmax(&self.logits[pos * v..(pos + 1) * v]);
                if pred == val {
                    correct += 1;
                }
                total_answers += 1;
            }
        }
        let acc_v = if total_answers > 0 {
            json!(correct as f64 / total_answers as f64)
        } else {
            Value::Null
        };
        json!({
            "loss": loss / seqs.len().max(1) as f64,
            "acc": acc_v,
            "n_answers": total_answers,
        })
    }

    fn diagnostics(&self) -> Value {
        json!({
            "gates": self.gate_diagnostics(),
            "cosines": self.cosines(),
            "grad_norms": self.layer_grad_norms(),
            "global_grad_norm": self.global_grad_norm(),
        })
    }
}

impl BenchArm for PSSALayerV2 {
    fn parameter_count(&self) -> usize {
        self.parameter_count()
    }

    fn train_step(&mut self, batch: &[Seq], _lr: f32, _clip: Option<f32>) -> f32 {
        // Mirrors the production/feature-benchmark loop: per-chunk forward,
        // zero, backward (scale 1.0), episodic memory insert, one AdamW at
        // the model's configured learning rate.
        let mut total = 0.0f64;
        for seq in batch {
            self.reset_recurrent_state();
            let loss = self.forward_train_chunk(&seq.inputs, &seq.targets);
            self.zero_gradients();
            self.backward_chunk(seq.inputs.len(), 1.0);
            self.insert_training_memory(loss, seq.inputs.len());
            self.apply_adamw(self.cfg.lr);
            total += loss as f64;
        }
        (total / batch.len() as f64) as f32
    }

    fn eval(&mut self, seqs: &[Seq]) -> Value {
        let mut loss = 0.0f64;
        let mut correct = 0usize;
        let mut total_answers = 0usize;
        let v = self.cfg.d_vocab;
        for seq in seqs {
            // Save the training carry, score from a clean boundary, restore
            // (the feature-benchmark evaluation convention).
            let mut carries = Vec::with_capacity(1 + self.extra_blocks.len());
            for block in std::iter::once(&self.block).chain(&self.extra_blocks) {
                carries.push(block.h_persistent.clone());
            }
            self.reset_recurrent_state();
            let l = self.forward_train_chunk(&seq.inputs, &seq.targets);
            loss += l as f64;
            for &(pos, val) in &seq.answers {
                let probs = &self.block.tape.probs[pos * v..(pos + 1) * v];
                let pred = argmax(probs);
                if pred == val {
                    correct += 1;
                }
                total_answers += 1;
            }
            for (block, carry) in std::iter::once(&mut self.block)
                .chain(&mut self.extra_blocks)
                .zip(carries)
            {
                block.h_persistent = carry;
            }
        }
        let acc_v = if total_answers > 0 {
            json!(correct as f64 / total_answers as f64)
        } else {
            Value::Null
        };
        json!({
            "loss": loss / seqs.len().max(1) as f64,
            "acc": acc_v,
            "n_answers": total_answers,
        })
    }

    fn diagnostics(&self) -> Value {
        json!({
            "note": "pssa arm reports loss/accuracy/timing only; its gate and cosine analogs live in the training_diagnostics module and are not directly comparable across architectures"
        })
    }
}

pub struct RunParams {
    pub steps: usize,
    pub batch_seqs: usize,
    pub lr: f32,
    pub grad_clip: Option<f32>,
    pub val_every: usize,
    pub seed: u64,
}

/// Shared training schedule: reshuffled sequence sampling, one AdamW update
/// per step over `batch_seqs` sequences, periodic validation, and diagnostics
/// snapshots at start, mid and end.
pub fn train_loop(arm: &mut dyn BenchArm, train: &[Seq], val: &[Seq], params: &RunParams) -> Value {
    let mut rng = SimpleRng::new(params.seed);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut cursor = 0usize;
    let mut ms_ewma = 0.0f64;
    let mut tokens_seen = 0usize;
    let wall = Instant::now();
    let mut val_curve = Vec::new();
    let mut diag = Vec::new();
    let mid = params.steps / 2;
    for step in 0..params.steps {
        let mut batch = Vec::with_capacity(params.batch_seqs);
        for _ in 0..params.batch_seqs {
            if cursor >= order.len() {
                fisher_yates(&mut order, &mut rng);
                cursor = 0;
            }
            batch.push(train[order[cursor]].clone());
            cursor += 1;
        }
        let t0 = Instant::now();
        let train_loss = arm.train_step(&batch, params.lr, params.grad_clip);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        ms_ewma = if step == 0 { dt_ms } else { 0.9 * ms_ewma + 0.1 * dt_ms };
        tokens_seen += batch.iter().map(|s| s.inputs.len()).sum::<usize>();
        if step == 0
            || step + 1 == mid
            || step + 1 == params.steps
            || (params.val_every > 0 && (step + 1) % params.val_every == 0)
        {
            let v = arm.eval(val);
            if step == 0 || step + 1 == mid || step + 1 == params.steps {
                diag.push(json!({ "step": step + 1, "diagnostics": arm.diagnostics() }));
            }
            val_curve.push(json!({ "step": step + 1, "train_loss": train_loss, "val": v }));
        }
    }
    let elapsed = wall.elapsed().as_secs_f64();
    json!({
        "steps": params.steps,
        "batch_seqs": params.batch_seqs,
        "lr": params.lr,
        "grad_clip": params.grad_clip,
        "ms_per_step_ewma": ms_ewma,
        "tokens_per_sec": tokens_seen as f64 / elapsed,
        "wall_seconds": elapsed,
        "val_curve": val_curve,
        "diagnostics": diag,
        "final_val": val_curve.last().cloned().unwrap_or(Value::Null),
    })
}

// =============================================================================
// PSSA BASELINE SOLVER AND BENCH ENTRY POINTS
// =============================================================================

/// Grid-search the PSSA baseline's `d_latent` (production style: depth 2,
/// the default state/memory widths) so its total parameters match
/// `target_total` within tolerance.
pub fn pssa_config_matching(
    target_total: usize,
    d_vocab: usize,
    chunk_len: usize,
    lr: f32,
) -> (PSSAConfigV2, f64) {
    let mut best: Option<(f64, usize, usize)> = None;
    for d_latent in (8..=384).step_by(2) {
        for d_state in [4usize, 8] {
            let cfg = PSSAConfigV2 {
                depth: 2,
                d_vocab,
                d_latent,
                d_state,
                d_mem_key: 16,
                mem_capacity: 128,
                chunk_len,
                lr,
                ..PSSAConfigV2::default()
            };
            let count = PSSALayerV2::new(cfg.clone(), 1).parameter_count();
            let diff = (count as f64 - target_total as f64).abs();
            if best.map_or(true, |(bd, _, _)| diff < bd) {
                best = Some((diff, d_latent, d_state));
            }
        }
    }
    let (diff, d_latent, d_state) = best.expect("d_latent sweep is non-empty");
    let cfg = PSSAConfigV2 {
        depth: 2,
        d_vocab,
        d_latent,
        d_state,
        d_mem_key: 16,
        mem_capacity: 128,
        chunk_len,
        lr,
        ..PSSAConfigV2::default()
    };
    let model = PSSALayerV2::new(cfg.clone(), 1);
    let diff = (model.parameter_count() as f64 - target_total as f64).abs()
        / target_total as f64;
    (cfg, diff)
}

/// Build the nested/gru/pssa Bench A comparison and run it. Returns the full
/// JSON record.
pub fn run_bench_a(
    steps: usize,
    batch_seqs: usize,
    lr: f32,
    val_every: usize,
    n_val: usize,
    with_depth2: bool,
    with_lateral: bool,
) -> Result<Value, String> {
    let spec = TaskSpec::multi();
    let t_gen = std::time::Instant::now();
    let dataset = gen_task_dataset(12345, 4000, n_val, &spec);
    let d_vocab = spec.vocab();
    let nested_cfg = NestedConfig {
        d_vocab,
        n_input: 8,
        layer_neurons: vec![16, 16],
        d_msg: 24,
        inner_hidden: vec![24],
        lateral: with_lateral,
        inner_depth2: if with_depth2 { Some(4) } else { None },
        chunk_len: spec.t_total,
        lr,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1e-8,
    };
    let target = NestedNeuronModel::new(nested_cfg.clone(), 1).parameter_count();
    let (gru_cfg, gru_diff) = gru_config_matching(
        target,
        d_vocab,
        nested_cfg.embed_width(),
        spec.t_total,
        lr,
        0.9,
        0.999,
        0.0,
        1e-8,
    );
    if gru_diff > 0.02 {
        return Err(format!(
            "GRU parameter match exceeded tolerance: {:.1}% off target {}",
            gru_diff * 100.0,
            target
        ));
    }
    let t_pm = std::time::Instant::now();
    let (pssa_cfg, pssa_diff) = pssa_config_matching(target, d_vocab, spec.t_total, lr);
    if pssa_diff > 0.02 {
        return Err(format!(
            "PSSA parameter match exceeded tolerance: {:.1}% off target {}",
            pssa_diff * 100.0,
            target
        ));
    }
    let params = RunParams {
        steps,
        batch_seqs,
        lr,
        grad_clip: Some(1.0),
        val_every,
        seed: 777,
    };
    let train: Vec<Seq> = dataset
        .train
        .iter()
        .map(|(i, t, a)| Seq::from_task(i.clone(), t.clone(), a.clone()))
        .collect();
    let val: Vec<Seq> = dataset
        .val
        .iter()
        .map(|(i, t, a)| Seq::from_task(i.clone(), t.clone(), a.clone()))
        .collect();
    let mut nested = NestedNeuronModel::new(nested_cfg.clone(), 20261223);
    let nested_core = nested.core_parameter_count();
    let nested_count = nested.parameter_count();
    let nested_out = train_loop(&mut nested, &train, &val, &params);
    let mut gru = GruModel::new(gru_cfg.clone(), 20261223);
    let gru_out = train_loop(&mut gru, &train, &val, &params);
    let mut pssa = PSSALayerV2::new(pssa_cfg.clone(), 20261223);
    pssa.cfg.lr = lr;
    let pssa_out = train_loop(&mut pssa, &train, &val, &params);
    Ok(json!({
        "bench": "A",
        "task": {
            "name": "multi-variable interference / delayed selective copy",
            "spec": {
                "n_sym": spec.n_sym,
                "n_vars": spec.n_vars,
                "t_total": spec.t_total,
                "store_end": spec.store_end,
                "recall_start": spec.recall_start,
                "vocab": spec.vocab(),
            },
            "n_train": train.len(),
            "n_val": val.len(),
        },
        "lateral_enabled": with_lateral,
        "depth2_enabled": with_depth2,
        "target_total_params": target,
        "arms": {
            "nested": {
                "config": {
                    "layer_neurons": nested_cfg.layer_neurons,
                    "d_msg": nested_cfg.d_msg,
                    "inner_hidden": nested_cfg.inner_hidden,
                    "lateral": nested_cfg.lateral,
                    "inner_depth2": nested_cfg.inner_depth2,
                },
                "core_params": nested_core,
                "total_params": nested_count,
                "result": nested_out,
            },
            "gru": {
                "config": { "hidden": gru_cfg.hidden, "embed_width": gru_cfg.embed_width },
                "total_params": GruModel::new(gru_cfg.clone(), 1).parameter_count(),
                "param_match_deviation": gru_diff,
                "result": gru_out,
            },
            "pssa": {
                "config": {
                    "depth": pssa_cfg.depth,
                    "d_latent": pssa_cfg.d_latent,
                    "d_state": pssa_cfg.d_state,
                    "d_mem_key": pssa_cfg.d_mem_key,
                    "mem_capacity": pssa_cfg.mem_capacity,
                },
                "total_params": pssa.parameter_count(),
                "param_match_deviation": pssa_diff,
                "result": pssa_out,
            },
        },
    }))
}

/// Bench B: bounded next-token LM run on a real corpus file. The tokenizer is
/// the crate's own word-level tokenizer built from the same corpus, and the
/// vocabulary bound is the max token id plus one so every arm sees the same
/// stream and head size.
pub fn run_bench_b(
    corpus_path: &str,
    steps: usize,
    batch_seqs: usize,
    lr: f32,
    val_every: usize,
) -> Result<Value, String> {
    let text = std::fs::read_to_string(corpus_path)
        .map_err(|e| format!("could not read corpus {}: {}", corpus_path, e))?;
    let tokenizer = Tokenizer::from_corpus(&text, true)
        .map_err(|e| format!("tokenizer build failed: {}", e))?;
    let tokens = tokenizer.encode(&text, true);
    if tokens.len() < 2000 {
        return Err(format!(
            "corpus too small: {} tokens; need at least 2000",
            tokens.len()
        ));
    }
    let chunk_len = 64usize;
    let split = tokens.len() * 95 / 100;
    let train = Seq::chunk_lm(&tokens[..split], chunk_len);
    let val = Seq::chunk_lm(&tokens[split..], chunk_len);
    if val.is_empty() {
        return Err("validation split is empty; corpus needs at least a few thousand tokens".into());
    }
    let d_vocab = train
        .iter()
        .chain(val.iter())
        .map(Seq::vocab_bound)
        .max()
        .expect("non-empty train set");
    let nested_cfg = NestedConfig {
        d_vocab,
        n_input: 8,
        layer_neurons: vec![16, 16],
        d_msg: 24,
        inner_hidden: vec![24],
        lateral: false,
        inner_depth2: None,
        chunk_len,
        lr,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1e-8,
    };
    let target = NestedNeuronModel::new(nested_cfg.clone(), 1).parameter_count();
    let (gru_cfg, gru_diff) = gru_config_matching(
        target,
        d_vocab,
        nested_cfg.embed_width(),
        chunk_len,
        lr,
        0.9,
        0.999,
        0.0,
        1e-8,
    );
    if gru_diff > 0.02 {
        return Err(format!(
            "GRU parameter match exceeded tolerance: {:.1}% off target {}",
            gru_diff * 100.0,
            target
        ));
    }
    let (pssa_cfg, pssa_diff) = pssa_config_matching(target, d_vocab, chunk_len, lr);
    if pssa_diff > 0.02 {
        return Err(format!(
            "PSSA parameter match exceeded tolerance: {:.1}% off target {}",
            pssa_diff * 100.0,
            target
        ));
    }
    let params = RunParams {
        steps,
        batch_seqs,
        lr,
        grad_clip: Some(1.0),
        val_every,
        seed: 777,
    };
    let mut nested = NestedNeuronModel::new(nested_cfg.clone(), 20261223);
    let nested_out = train_loop(&mut nested, &train, &val, &params);
    let mut gru = GruModel::new(gru_cfg.clone(), 20261223);
    let gru_out = train_loop(&mut gru, &train, &val, &params);
    let mut pssa = PSSALayerV2::new(pssa_cfg.clone(), 20261223);
    pssa.cfg.lr = lr;
    let pssa_out = train_loop(&mut pssa, &train, &val, &params);
    Ok(json!({
        "bench": "B",
        "corpus": corpus_path,
        "tokens_total": tokens.len(),
        "tokenizer": "word-level (crate Tokenizer::from_corpus)",
        "d_vocab": d_vocab,
        "chunk_len": chunk_len,
        "n_train_chunks": train.len(),
        "n_val_chunks": val.len(),
        "target_total_params": target,
        "arms": {
            "nested": {
                "config": {
                    "layer_neurons": nested_cfg.layer_neurons,
                    "d_msg": nested_cfg.d_msg,
                    "inner_hidden": nested_cfg.inner_hidden,
                },
                "total_params": nested.parameter_count(),
                "result": nested_out,
            },
            "gru": {
                "config": { "hidden": gru_cfg.hidden, "embed_width": gru_cfg.embed_width },
                "total_params": GruModel::new(gru_cfg.clone(), 1).parameter_count(),
                "param_match_deviation": gru_diff,
                "result": gru_out,
            },
            "pssa": {
                "config": {
                    "depth": pssa_cfg.depth,
                    "d_latent": pssa_cfg.d_latent,
                    "d_state": pssa_cfg.d_state,
                    "d_mem_key": pssa_cfg.d_mem_key,
                    "mem_capacity": pssa_cfg.mem_capacity,
                },
                "total_params": pssa.parameter_count(),
                "param_match_deviation": pssa_diff,
                "result": pssa_out,
            },
        },
    }))
}

/// CLI entry point for the `nested-bench` command.
#[allow(clippy::too_many_arguments)]
pub fn run_cli(
    bench: &str,
    out: Option<&str>,
    corpus: Option<&str>,
    steps: usize,
    batch_seqs: usize,
    lr: f32,
    val_every: usize,
    depth2: bool,
    lateral: bool,
) -> Result<(), String> {
    let record = match bench {
        "a" => run_bench_a(steps, batch_seqs, lr, val_every, 96, depth2, lateral)?,
        "b" => {
            let corpus =
                corpus.ok_or("bench B requires --corpus with a plain-text file")?;
            run_bench_b(corpus, steps, batch_seqs, lr, val_every)?
        }
        "both" => {
            let a = run_bench_a(steps, batch_seqs, lr, val_every, 96, depth2, lateral)?;
            let corpus =
                corpus.ok_or("bench both requires --corpus for bench B")?;
            let b = run_bench_b(corpus, steps, batch_seqs, lr, val_every)?;
            json!({ "bench_a": a, "bench_b": b })
        }
        other => return Err(format!("unknown --bench '{}'; use a, b or both", other)),
    };
    let text = serde_json::to_string_pretty(&record).expect("bench record serializes");
    match out {
        Some(path) => {
            std::fs::write(path, &text)
                .map_err(|e| format!("could not write {}: {}", path, e))?;
            println!("nested_bench_written {}", path);
        }
        None => println!("{}", text),
    }
    Ok(())
}

#[cfg(test)]
#[path = "nested_neurons_tests.rs"]
mod nested_neurons_tests;
