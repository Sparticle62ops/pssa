//! Verification tests for the nested-neuron experiment (`exp/nested-neurons`):
//! finite-difference gradients across every parameter class, weight
//! independence, exact zero-gate semantics, reset/determinism, NaN/Inf
//! sweeps, the depth-2 + lateral toggles, GRU finite differences, the
//! parameter-matching solvers, and a Bench A smoke run.
use super::*;

const SEED: u64 = 20_261_223;

fn tiny_cfg() -> NestedConfig {
    NestedConfig {
        d_vocab: 16,
        n_input: 2,
        layer_neurons: vec![4, 5, 4],
        d_msg: 8,
        inner_hidden: vec![8],
        lateral: false,
        inner_depth2: None,
        chunk_len: 8,
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1.0e-8,
    }
}

#[derive(Clone, Copy, Debug)]
enum Sel {
    Embed(usize),
    Unembed(usize),
    Edge { l: usize, i: usize, j: usize },
    GateW { l: usize, i: usize, k: usize },
    GateB { l: usize, i: usize },
    InnerW { l: usize, i: usize, k: usize },
    InnerB { l: usize, i: usize, k: usize },
    Proj { l: usize, i: usize, r: usize, c: usize },
    LatW { l: usize, i: usize, j: usize },
    Micro { l: usize, i: usize, unit: usize, part: usize },
}

fn gate_in(c: &NestedConfig) -> usize {
    2 * c.d_msg + usize::from(c.lateral) * c.d_msg
}

/// Flat index of a probe inside its parameter buffer, matching the packing
/// used by `NestedNeuronModel::new` and the forward/backward passes.
fn probe_index(model: &NestedNeuronModel, sel: Sel) -> usize {
    let c = &model.cfg;
    match sel {
        Sel::Embed(idx) | Sel::Unembed(idx) => idx,
        Sel::Edge { l, i, j } => {
            let stride = c.layer_neurons[l - 1];
            i * stride + j
        }
        Sel::GateW { l, i, k } => i * gate_in(c) + k,
        Sel::GateB { l, i } => {
            let _ = l;
            i
        }
        Sel::InnerW { l, i, k } => {
            let shapes = plain_inner_shapes(c);
            let sw: usize = shapes.iter().map(|(a, b)| a * b).sum();
            let mut left = k;
            let mut w_off = 0usize;
            for (in_w, out_w) in &shapes {
                let n = in_w * out_w;
                if left < n {
                    return i * sw + w_off + left;
                }
                left -= n;
                w_off += n;
            }
            panic!("inner W probe index out of range");
        }
        Sel::InnerB { l, i, k } => {
            let shapes = plain_inner_shapes(c);
            let sb: usize = shapes.iter().map(|(_, b)| b).sum();
            let mut left = k;
            let mut b_off = 0usize;
            for (_, out_w) in &shapes {
                if left < *out_w {
                    return i * sb + b_off + left;
                }
                left -= out_w;
                b_off += out_w;
            }
            panic!("inner b probe index out of range");
        }
        Sel::Proj { l, i, r, c: cc } => {
            let _ = l;
            i * c.d_msg * c.d_msg + r * c.d_msg + cc
        }
        Sel::LatW { l, i, j } => {
            let n_cur = c.layer_neurons[l];
            i * n_cur + j
        }
        Sel::Micro { l, i, unit, part } => {
            let mp = model.layers[l].micro.as_ref().expect("micro");
            let block = mp.block();
            (i * mp.units + unit) * block + part
        }
    }
}

fn read_grad(model: &NestedNeuronModel, sel: Sel, idx: usize) -> f32 {
    let l;
    match sel {
        Sel::Embed(_) => return model.embed.grad[idx],
        Sel::Unembed(_) => return model.unembed.grad[idx],
        Sel::Edge { l: ll, .. } => l = ll,
        Sel::GateW { l: ll, .. } => l = ll,
        Sel::GateB { l: ll, .. } => l = ll,
        Sel::InnerW { l: ll, .. } | Sel::InnerB { l: ll, .. } => l = ll,
        Sel::Proj { l: ll, .. } => l = ll,
        Sel::LatW { l: ll, .. } => l = ll,
        Sel::Micro { l: ll, .. } => l = ll,
    }
    let p = &model.layers[l];
    match sel {
        Sel::Edge { .. } => p.edge.grad[idx],
        Sel::GateW { .. } => p.gate_w.grad[idx],
        Sel::GateB { .. } => p.gate_b.grad[idx],
        Sel::InnerW { .. } => p.inner_w.grad[idx],
        Sel::InnerB { .. } => p.inner_b.grad[idx],
        Sel::Proj { .. } => p.proj.grad[idx],
        Sel::LatW { .. } => p.lateral_w.grad[idx],
        Sel::Micro { .. } => p.micro.as_ref().expect("micro").w.grad[idx],
        _ => unreachable!(),
    }
}

fn write_scalar(model: &mut NestedNeuronModel, sel: Sel, idx: usize, delta: f32) {
    let l;
    match sel {
        Sel::Embed(_) => return model.embed.data[idx] += delta,
        Sel::Unembed(_) => return model.unembed.data[idx] += delta,
        Sel::Edge { l: ll, .. } => l = ll,
        Sel::GateW { l: ll, .. } => l = ll,
        Sel::GateB { l: ll, .. } => l = ll,
        Sel::InnerW { l: ll, .. } | Sel::InnerB { l: ll, .. } => l = ll,
        Sel::Proj { l: ll, .. } => l = ll,
        Sel::LatW { l: ll, .. } => l = ll,
        Sel::Micro { l: ll, .. } => l = ll,
    }
    let p = &mut model.layers[l];
    match sel {
        Sel::Edge { .. } => p.edge.data[idx] += delta,
        Sel::GateW { .. } => p.gate_w.data[idx] += delta,
        Sel::GateB { .. } => p.gate_b.data[idx] += delta,
        Sel::InnerW { .. } => p.inner_w.data[idx] += delta,
        Sel::InnerB { .. } => p.inner_b.data[idx] += delta,
        Sel::Proj { .. } => p.proj.data[idx] += delta,
        Sel::LatW { .. } => p.lateral_w.data[idx] += delta,
        Sel::Micro { .. } => p.micro.as_mut().expect("micro").w.data[idx] += delta,
        _ => unreachable!(),
    }
}

/// One finite-difference case: analytic gradient from forward+backward,
/// numeric gradient from two forward-only passes around the probe.
fn fd_case(model: &mut NestedNeuronModel, sel: Sel, h: f32) {
    let idx = probe_index(model, sel);
    let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6];
    let targets = [5usize, 9, 2, 6, 5, 3, 5, 8];
    model.reset_state();
    model.zero_gradients();
    let (_, dl) = model.forward_loss(&tokens, &targets);
    model.backward(&dl);
    let analytic = read_grad(model, sel, idx);
    if analytic.abs() < 1.0e-6 {
        return; // near-zero gradients are noise-dominated; skip
    }
    model.reset_state();
    write_scalar(model, sel, idx, h);
    let loss_plus = model.forward_loss(&tokens, &targets).0;
    write_scalar(model, sel, idx, -2.0 * h);
    model.reset_state();
    let loss_minus = model.forward_loss(&tokens, &targets).0;
    write_scalar(model, sel, idx, h);
    model.reset_state();
    let numeric = (loss_plus - loss_minus) / (2.0 * h);
    let rel = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1.0e-6);
    assert!(
        rel < 5.0e-2,
        "gradient mismatch for {:?}: analytic {} numeric {} rel {:.4}",
        sel,
        analytic,
        numeric,
        rel
    );
}

#[test]
fn fd_gradient_check_depth1() {
    let mut model = NestedNeuronModel::new(tiny_cfg(), SEED);
    let v = model.cfg.d_vocab;
    let probes = vec![
        Sel::Embed(3 * v + 2),
        Sel::Unembed(0),
        Sel::Edge { l: 1, i: 2, j: 1 },
        Sel::Edge { l: 2, i: 0, j: 3 },
        Sel::GateW { l: 2, i: 1, k: 0 },
        Sel::GateW { l: 1, i: 0, k: 9 },
        Sel::GateB { l: 2, i: 0 },
        Sel::GateB { l: 1, i: 3 },
        Sel::InnerW { l: 1, i: 0, k: 0 },
        Sel::InnerW { l: 2, i: 2, k: 100 },
        Sel::InnerB { l: 1, i: 1, k: 0 },
        Sel::InnerB { l: 2, i: 0, k: 5 },
        Sel::Proj { l: 2, i: 1, r: 0, c: 0 },
        Sel::Proj { l: 1, i: 2, r: 3, c: 5 },
    ];
    for sel in probes {
        fd_case(&mut model, sel, 2.0e-3);
    }
}

#[test]
fn fd_gradient_check_depth2_lateral() {
    let cfg = NestedConfig {
        d_vocab: 16,
        n_input: 2,
        layer_neurons: vec![3, 3],
        d_msg: 6,
        inner_hidden: vec![6, 6],
        lateral: true,
        inner_depth2: Some(2),
        chunk_len: 8,
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1.0e-8,
    };
    let mut model = NestedNeuronModel::new(cfg, SEED);
    let probes = vec![
        Sel::Embed(0),
        Sel::Unembed(2 * 16 + 1),
        Sel::Edge { l: 1, i: 0, j: 2 },
        Sel::GateW { l: 1, i: 1, k: 1 },
        Sel::GateW { l: 1, i: 2, k: 14 },
        Sel::GateB { l: 1, i: 2 },
        Sel::InnerW { l: 1, i: 2, k: 3 },
        Sel::InnerB { l: 1, i: 0, k: 1 },
        Sel::Proj { l: 1, i: 0, r: 0, c: 0 },
        Sel::LatW { l: 1, i: 1, j: 0 },
        Sel::LatW { l: 1, i: 2, j: 2 },
        Sel::Micro { l: 1, i: 1, unit: 0, part: 0 },
        Sel::Micro { l: 1, i: 2, unit: 2, part: 55 },
    ];
    for sel in probes {
        fd_case(&mut model, sel, 2.0e-3);
    }
}

/// Mutating one neuron's inner weights changes only that neuron's packet
/// output (and everything downstream); every other neuron in the layer is
/// bit-for-bit unchanged, proving there is no hidden weight sharing.
#[test]
fn weight_independence_no_hidden_sharing() {
    let mut model = NestedNeuronModel::new(tiny_cfg(), SEED);
    let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6];
    model.forward_loss(&tokens, &tokens);
    let l = 1usize;
    let n = model.cfg.layer_neurons[l];
    let d = model.cfg.d_msg;
    let t_last = tokens.len() - 1;
    let grab = |m: &NestedNeuronModel, layer: usize| -> Vec<Vec<f32>> {
        let nn = m.cfg.layer_neurons[layer];
        let base = t_last * nn * d;
        (0..nn)
            .map(|i| m.tape[layer].m[base + i * d..base + (i + 1) * d].to_vec())
            .collect()
    };
    let before = grab(&model, l);
    let before_next = grab(&model, l + 1);
    model.layers[l].inner_w.data[0] += 0.5;
    model.reset_state();
    model.forward_loss(&tokens, &tokens);
    let after = grab(&model, l);
    let after_next = grab(&model, l + 1);
    let changed0: f32 = before[0]
        .iter()
        .zip(after[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(changed0 > 1.0e-4, "neuron (l,0) output should change");
    for i in 1..n {
        let same = before[i]
            .iter()
            .zip(after[i].iter())
            .all(|(a, b)| (a - b).abs() <= 1.0e-12);
        assert!(same, "neuron (l,{}) changed from a (l,0) mutation", i);
    }
    let next_moved = before_next
        .iter()
        .zip(after_next.iter())
        .any(|(b, a)| b.iter().zip(a.iter()).any(|(x, y)| (x - y).abs() > 1.0e-12));
    assert!(next_moved, "downstream layer should react");
}

/// Exact zero-gate semantics: with `g == 0` the resting state is carried
/// bit-exactly and the delta packet is exactly zero, for every layer.
#[test]
fn zero_gate_carries_state_exactly() {
    let mut model = NestedNeuronModel::new(tiny_cfg(), SEED);
    for l in 0..model.layers.len() {
        let n = model.cfg.layer_neurons[l];
        for v in model.layers[l].gate_w.data.iter_mut() {
            *v = 0.0;
        }
        for i in 0..n {
            model.layers[l].gate_b.data[i] = -100.0;
        }
        for v in model.states[l].iter_mut() {
            *v = 0.5;
        }
    }
    let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6];
    model.forward_loss(&tokens, &tokens);
    for l in 0..model.layers.len() {
        let n = model.cfg.layer_neurons[l];
        let d = model.cfg.d_msg;
        let t_last = tokens.len() - 1;
        let base = t_last * n * d;
        for i in 0..n {
            let m = &model.tape[l].m[base + i * d..base + (i + 1) * d];
            assert!(
                m.iter().all(|v| *v == 0.0),
                "layer {} neuron {} emitted a non-zero packet with g=0",
                l,
                i
            );
            for (k, v) in model.states[l][i * d..(i + 1) * d].iter().enumerate() {
                assert_eq!(*v, 0.5, "state moved with g=0 at l={} i={} k={}", l, i, k);
            }
        }
    }
}

/// Reset + determinism: two runs from a clean state are bit-identical, and
/// state actually carries across steps without a reset.
#[test]
fn reset_and_determinism() {
    let mut model = NestedNeuronModel::new(tiny_cfg(), SEED);
    let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6];
    let targets = [5usize, 9, 2, 6, 5, 3, 5, 8];
    let (l1, _) = model.forward_loss(&tokens, &targets);
    let (l2, _) = model.forward_loss(&tokens, &targets);
    assert!(
        (l1 - l2).abs() > 1.0e-9,
        "state should carry across steps"
    );
    model.reset_state();
    let (l3, logits_a) = model.forward_loss(&tokens, &targets);
    assert_eq!(l1, l3, "reset must reproduce the first run bit-exactly");
    model.reset_state();
    let (_, logits_b) = model.forward_loss(&tokens, &targets);
    assert_eq!(logits_a, logits_b, "deterministic forward");
}

/// Long-sequence NaN/Inf sweep: a long stream processed chunk-by-chunk with
/// carried state, on both the forward pass and the gradients.
#[test]
fn long_sequence_finite() {
    let mut model = NestedNeuronModel::new(tiny_cfg(), SEED);
    let mut rng = SimpleRng::new(777);
    let vocab = model.cfg.d_vocab;
    let chunk = model.cfg.chunk_len;
    for _chunk in 0..16 {
        let tokens: Vec<usize> = (0..chunk).map(|_| (rng.next_u32() as usize) % vocab).collect();
        let targets: Vec<usize> = (0..chunk).map(|_| (rng.next_u32() as usize) % vocab).collect();
        let (loss, logits) = model.forward_loss(&tokens, &targets);
        assert!(loss.is_finite() && loss > 0.0, "loss {} not finite", loss);
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logit");
    }
    model.reset_state();
    model.zero_gradients();
    let mut tokens: Vec<usize> = (0..128).map(|i| (i * 7) % vocab).collect();
    let mut targets: Vec<usize> = (0..128).map(|i| (i * 3 + 1) % vocab).collect();
    for c in 0..(128 / chunk) {
        let (loss, dl) = model.forward_loss(
            &tokens[c * chunk..(c + 1) * chunk],
            &targets[c * chunk..(c + 1) * chunk],
        );
        assert!(loss.is_finite());
        model.backward(&dl);
    }
    assert!(tokens.iter().all(|t| *t < vocab));
    assert!(targets.iter().all(|t| *t < vocab));
    for (li, lp) in model.layers.iter().enumerate() {
        for (gi, g) in lp.edge.grad.iter().enumerate() {
            assert!(g.is_finite(), "edge grad NaN l={} i={}", li, gi);
        }
        for g in lp.gate_w.grad.iter() {
            assert!(g.is_finite(), "gate_w grad NaN l={}", li);
        }
        for g in lp.inner_w.grad.iter() {
            assert!(g.is_finite(), "inner_w grad NaN l={}", li);
        }
    }
    for g in model.embed.grad.iter().chain(model.unembed.grad.iter()) {
        assert!(g.is_finite(), "embed/unembed grad NaN");
    }
}

/// The GRU ablation baseline must also pass a finite-difference check, and
/// both parameter-matching solvers must land inside the +/-2% window.
#[test]
fn gru_fd_and_param_matching() {
    let cfg = GruConfig {
        d_vocab: 16,
        embed_width: 8,
        hidden: vec![8],
        chunk_len: 8,
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1.0e-8,
    };
    let mut gru = GruModel::new(cfg, SEED);
    let tokens = [3usize, 1, 4, 1, 5, 9, 2, 6];
    let targets = [5usize, 9, 2, 6, 5, 3, 5, 8];
    let (_, dl) = gru.forward_loss(&tokens, &targets);
    gru.backward(&dl);
    let analytic = gru.layers[0].b_x.grad[0];
    gru.layers[0].b_x.data[0] += 2.0e-3;
    gru.reset_state();
    let loss_plus = gru.forward_loss(&tokens, &targets).0;
    gru.layers[0].b_x.data[0] -= 4.0e-3;
    gru.reset_state();
    let loss_minus = gru.forward_loss(&tokens, &targets).0;
    gru.layers[0].b_x.data[0] += 2.0e-3;
    let numeric = (loss_plus - loss_minus) / 4.0e-3;
    if analytic.abs() > 1.0e-6 {
        let rel = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1.0e-6);
        assert!(rel < 5.0e-2, "GRU FD b_x: {} vs {}", analytic, numeric);
    }

    let nested = NestedConfig {
        d_vocab: 16,
        n_input: 2,
        layer_neurons: vec![8, 8],
        d_msg: 16,
        inner_hidden: vec![16],
        lateral: false,
        inner_depth2: None,
        chunk_len: 8,
        lr: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        weight_decay: 0.0,
        eps: 1.0e-8,
    };
    let probe = NestedNeuronModel::new(nested.clone(), SEED);
    let target = probe.parameter_count();
    let (gru_cfg, gru_diff) = gru_config_matching(
        target,
        nested.d_vocab,
        nested.embed_width(),
        nested.chunk_len,
        nested.lr,
        nested.beta1,
        nested.beta2,
        nested.weight_decay,
        nested.eps,
    );
    assert!(gru_diff <= 0.02, "GRU param match {:.4} vs {}", gru_diff, target);
    let gru_m = GruModel::new(gru_cfg, SEED);
    assert!(gru_m.parameter_count() > 0);
    let (pssa_cfg, pssa_diff) = pssa_config_matching(target, nested.d_vocab, nested.chunk_len, nested.lr);
    assert!(pssa_diff <= 0.02, "PSSA param match {:.4} vs {}", pssa_diff, target);
    let pssa_m = PSSALayerV2::new(pssa_cfg, SEED);
    assert!(pssa_m.parameter_count() > 0);
}

/// Bench A smoke run: a few steps on the real task, all three arms, so a
/// regression in the training loop fails the test suite.
#[test]
fn bench_a_smoke() {
    let record = run_bench_a(4, 2, 0.02, 100, 8, false, false).expect("bench A smoke");
    let arms = record.get("arms").expect("arms object");
    assert!(arms.get("nested").is_some());
    assert!(arms.get("gru").is_some());
    assert!(arms.get("pssa").is_some());
}
