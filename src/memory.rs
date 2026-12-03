use crate::backend::Device;
use crate::defense::{RateLimiterGate, UpdateOutcome};

#[derive(Clone, Debug, PartialEq)]
pub struct HyperbolicEpisodicBankV2 {
    pub capacity: usize,
    pub count: usize,
    pub dim_key: usize,
    pub dim_val: usize,
    pub write_head: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    /// Runtime-only Euclidean value norm limit; configure with `set_value_cap`.
    pub value_cap: Option<f32>,
    /// Runtime-only exact nearest-slot selection; None retains the full soft read.
    top_k: Option<usize>,
    pub norm_sq: Vec<f32>,
    pub confidence: Vec<f32>,
    pub last_seen_step: Vec<usize>,
    /// Runtime-only hybrid-read write strength per slot (1.0 = ungated).
    /// Not part of the checkpoint format: a loaded bank resets to neutral gates.
    pub hybrid_gate: Vec<f32>,
    /// Runtime-only per-slot age (bump count) since the slot's last write, used
    /// by `retrieve_hybrid_into` for lam^age recency decay. Not checkpointed.
    pub hybrid_age: Vec<u64>,
    /// Runtime-only opt-in flag that switches the model's retrieval to the
    /// hybrid read. Not part of the checkpoint format: a loaded bank starts
    /// disabled with neutral decay.
    pub hybrid_enabled: bool,
    /// Runtime-only per-step recency decay for the hybrid read, in (0.0, 1.0].
    pub hybrid_lam: f32,
}

impl HyperbolicEpisodicBankV2 {
    pub fn new(capacity: usize, dim_key: usize, dim_val: usize) -> Self {
        assert!(
            capacity > 0 && dim_key > 0 && dim_val > 0,
            "memory dimensions and capacity must be positive"
        );
        Self {
            capacity,
            count: 0,
            dim_key,
            dim_val,
            write_head: 0,
            keys: vec![0.0; capacity * dim_key],
            values: vec![0.0; capacity * dim_val],
            value_cap: None,
            top_k: None,
            norm_sq: vec![0.0; capacity],
            confidence: vec![1.0; capacity],
            last_seen_step: vec![0; capacity],
            hybrid_gate: vec![1.0; capacity],
            hybrid_age: vec![0; capacity],
            hybrid_enabled: false,
            hybrid_lam: 1.0,
        }
    }

    /// Grow at a chunk/checkpoint boundary, retaining chronological eviction order.
    /// Existing keys, values, confidence and timestamps are copied without modification.
    pub fn grow(&mut self, capacity: usize) -> Result<(), String> {
        if capacity < self.capacity {
            return Err("memory growth cannot shrink the bank".into());
        }
        if capacity == self.capacity {
            return Ok(());
        }
        for width in [self.dim_key, self.dim_val] {
            capacity
                .checked_mul(width)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or("memory growth allocation overflow")?;
        }
        let mut grown = Self::new(capacity, self.dim_key, self.dim_val);
        grown.count = self.count;
        grown.value_cap = self.value_cap;
        grown.top_k = self.top_k;
        grown.hybrid_enabled = self.hybrid_enabled;
        grown.hybrid_lam = self.hybrid_lam;
        for dst in 0..self.count {
            let src = if self.count == self.capacity {
                (self.write_head + dst) % self.capacity
            } else {
                dst
            };
            grown.keys[dst * self.dim_key..(dst + 1) * self.dim_key]
                .copy_from_slice(&self.keys[src * self.dim_key..(src + 1) * self.dim_key]);
            grown.values[dst * self.dim_val..(dst + 1) * self.dim_val]
                .copy_from_slice(&self.values[src * self.dim_val..(src + 1) * self.dim_val]);
            grown.norm_sq[dst] = self.norm_sq[src];
            grown.confidence[dst] = self.confidence[src];
            grown.last_seen_step[dst] = self.last_seen_step[src];
            grown.hybrid_gate[dst] = self.hybrid_gate[src];
            grown.hybrid_age[dst] = self.hybrid_age[src];
        }
        *self = grown;
        Ok(())
    }

    pub fn set_top_k(&mut self, top_k: Option<usize>) -> Result<(), String> {
        if top_k == Some(0) {
            return Err("memory top-k must be positive (omit for full scan)".into());
        }
        self.top_k = top_k;
        Ok(())
    }

    pub fn top_k(&self) -> Option<usize> {
        self.top_k
    }

    /// Set an opt-in Euclidean norm cap for each stored value vector.
    /// Enabling or tightening it clamps existing values, including unused slots,
    /// without changing keys or their metadata. Call again after checkpoint load:
    /// the cap is runtime-only and is not part of the checkpoint format.
    /// Disabling it preserves current values and restores exact-copy writes.
    ///
    /// Panics if the cap is not finite and positive, or capped values are non-finite.
    pub fn set_value_cap(&mut self, value_cap: Option<f32>) {
        self.set_value_cap_with_device(value_cap, &Device::Cpu);
    }

    pub(crate) fn set_value_cap_with_device(&mut self, value_cap: Option<f32>, device: &Device) {
        if let Some(cap) = value_cap {
            assert!(
                cap.is_finite() && cap > 0.0,
                "memory value cap must be positive and finite"
            );
            Self::clamp_values_with_device(&mut self.values, self.dim_val, cap, device);
        }
        self.value_cap = value_cap;
    }

    fn clamp_values_with_device(values: &mut [f32], width: usize, cap: f32, device: &Device) {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => ctx
                .cap_memory_values(values, width, cap)
                .expect("CUDA memory value cap failed; refusing a silent CPU fallback"),
            _ => {
                for value in values.chunks_exact_mut(width) {
                    Self::clamp_value(value, cap);
                }
            }
        }
    }

    fn clamp_value(value: &mut [f32], cap: f32) {
        let norm_sq = Self::squared_norm_f64(value);
        assert!(norm_sq.is_finite(), "capped memory value must be finite");
        let cap_sq = (cap as f64) * (cap as f64);
        if norm_sq <= cap_sq {
            return;
        }
        let scale = cap as f64 / norm_sq.sqrt();
        for x in value.iter_mut() {
            *x = (*x as f64 * scale) as f32;
        }
        // Nearest-f32 rounding can push the norm above the cap. Move components
        // one ulp toward zero until it fits; unlike multiplicative headroom, this
        // also works for subnormal caps/components, where a rescale may round away.
        while Self::squared_norm_f64(value) > cap_sq {
            for x in value.iter_mut() {
                if *x != 0.0 {
                    *x = f32::from_bits(x.to_bits() - 1);
                }
            }
        }
    }

    // Leave eight f32 ulps of radial headroom, including output rounding.
    // Beyond this radius the radial derivative is zero; tangential motion remains.
    const MAX_PROJECTED_RADIUS: f64 = 1.0 - 8.0 * f32::EPSILON as f64;

    /// Accumulate in f64 so finite f32 coordinates cannot overflow their norm.
    /// Preserve open-ball membership when an old, valid near-boundary key's
    /// f64 norm would round up to 1 in f32. Points actually on/outside the ball
    /// are never clamped inwards. This also supports legacy checkpoint norms.
    pub fn squared_norm(point: &[f32]) -> f32 {
        let norm = Self::squared_norm_f64(point);
        if norm < 1.0 && norm as f32 == 1.0 {
            f32::from_bits(1.0f32.to_bits() - 1)
        } else {
            norm as f32
        }
    }

    fn squared_norm_f64(point: &[f32]) -> f64 {
        point.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    /// q / (1 + ||q||), radially saturated at a representable open-ball radius.
    /// The returned diagnostic norm saturates at f32::MAX; the adjoint computes
    /// its own f64 norm rather than relying on that potentially saturated value.
    #[inline]
    pub fn diffeomorphic_project(q_euc: &[f32], out_pnc: &mut [f32]) -> f32 {
        assert!(!q_euc.is_empty() && q_euc.len() == out_pnc.len());
        let r = Self::squared_norm_f64(q_euc).sqrt();
        assert!(r.is_finite(), "projection input must be finite");
        let scale = if r == 0.0 {
            1.0
        } else {
            (r / (1.0 + r)).min(Self::MAX_PROJECTED_RADIUS) / r
        };
        for (out, &q) in out_pnc.iter_mut().zip(q_euc) {
            *out = (q as f64 * scale) as f32;
        }
        r.min(f32::MAX as f64) as f32
    }

    /// VJP of the same radial map, including its saturated branch. Using unit
    /// directions avoids overflowing q·g or r*(1+r)^2 at finite extreme inputs.
    pub fn projection_adjoint(q_euc: &[f32], grad: &[f32], out: &mut [f32]) {
        assert_eq!(q_euc.len(), grad.len());
        assert_eq!(q_euc.len(), out.len());
        let r = Self::squared_norm_f64(q_euc).sqrt();
        assert!(r.is_finite(), "projection input must be finite");
        if r == 0.0 {
            out.copy_from_slice(grad);
            return;
        }
        let radius = r / (1.0 + r);
        let saturated = radius >= Self::MAX_PROJECTED_RADIUS;
        let scale = if saturated {
            Self::MAX_PROJECTED_RADIUS / r
        } else {
            1.0 / (1.0 + r)
        };
        let radial = if saturated { 1.0 } else { radius };
        let unit_dot_grad: f64 = q_euc
            .iter()
            .zip(grad)
            .map(|(&q, &g)| (q as f64 / r) * g as f64)
            .sum();
        for ((out, &q), &g) in out.iter_mut().zip(q_euc).zip(grad) {
            *out = (scale * (g as f64 - radial * (q as f64 / r) * unit_dot_grad)) as f32;
        }
    }

    /// Stable equivalent of acosh(1 + 2*s/denom): 2 asinh(sqrt(s/denom)).
    /// Inputs must lie in the open Poincare ball; malformed state is rejected.
    #[inline(always)]
    pub fn poincare_distance(u: &[f32], u_sq: f32, v: &[f32], v_sq: f32) -> f32 {
        assert_eq!(u.len(), v.len());
        assert!(
            u_sq.is_finite() && v_sq.is_finite() && u_sq < 1.0 && v_sq < 1.0,
            "Poincare points must be finite and inside the open ball"
        );
        let mut sq_dist = 0.0f64;
        for i in 0..u.len() {
            let d = u[i] as f64 - v[i] as f64;
            sq_dist += d * d;
        }
        let denom = (1.0f64 - u_sq as f64) * (1.0f64 - v_sq as f64);
        assert!(
            denom > 0.0 && denom.is_finite(),
            "invalid Poincare denominator"
        );
        (2.0 * (sq_dist / denom).sqrt().asinh()) as f32
    }

    pub fn insert(&mut self, key_pnc: &[f32], val: &[f32]) -> usize {
        self.insert_with_device(key_pnc, val, &Device::Cpu)
    }

    fn insert_with_device(&mut self, key_pnc: &[f32], val: &[f32], device: &Device) -> usize {
        assert_eq!(key_pnc.len(), self.dim_key);
        assert_eq!(val.len(), self.dim_val);
        let key_sq = Self::squared_norm(key_pnc);
        assert!(
            key_sq.is_finite() && key_sq < 1.0,
            "memory key must be in open Poincare ball"
        );
        let idx = if self.count < self.capacity {
            let i = self.count;
            self.count += 1;
            i
        } else {
            let i = self.write_head;
            self.write_head = (self.write_head + 1) % self.capacity;
            i
        };
        let k_off = idx * self.dim_key;
        self.keys[k_off..k_off + self.dim_key].copy_from_slice(key_pnc);
        self.norm_sq[idx] = key_sq;
        let v_off = idx * self.dim_val;
        self.values[v_off..v_off + self.dim_val].copy_from_slice(val);
        if let Some(cap) = self.value_cap {
            Self::clamp_values_with_device(
                &mut self.values[v_off..v_off + self.dim_val],
                self.dim_val,
                cap,
                device,
            );
        }
        self.confidence[idx] = 1.0;
        self.last_seen_step[idx] = 0;
        self.hybrid_gate[idx] = 1.0;
        self.hybrid_age[idx] = 0;
        idx
    }

    pub fn insert_protected(
        &mut self,
        key_pnc: &[f32],
        val: &[f32],
        surprise: f32,
        current_step: usize,
    ) -> Option<usize> {
        self.insert_protected_with_device(key_pnc, val, surprise, current_step, &Device::Cpu)
    }

    pub(crate) fn insert_protected_with_device(
        &mut self,
        key_pnc: &[f32],
        val: &[f32],
        surprise: f32,
        current_step: usize,
        device: &Device,
    ) -> Option<usize> {
        if self.count < self.capacity {
            let idx = self.insert_with_device(key_pnc, val, device);
            self.last_seen_step[idx] = current_step;
            return Some(idx);
        }
        let idx = self.write_head;
        match RateLimiterGate::apply_refractory_overwrite(
            &mut self.confidence[idx],
            &mut self.last_seen_step[idx],
            current_step,
            surprise,
        ) {
            UpdateOutcome::Defended { .. } | UpdateOutcome::Stable { .. } => None,
            UpdateOutcome::Overwritten => {
                let inserted = self.insert_with_device(key_pnc, val, device);
                self.last_seen_step[inserted] = current_step;
                Some(inserted)
            }
        }
    }

    pub fn retrieve_soft_into(
        &self,
        q_pnc: &[f32],
        tau: f32,
        out_val: &mut [f32],
        out_weights: &mut [f32],
    ) -> f32 {
        assert_eq!(q_pnc.len(), self.dim_key);
        assert_eq!(out_val.len(), self.dim_val);
        assert!(out_weights.len() >= self.count);
        assert!(
            tau.is_finite() && tau > 0.0,
            "tau must be positive and finite"
        );
        let q_sq = Self::squared_norm(q_pnc);
        assert!(
            q_sq.is_finite() && q_sq < 1.0,
            "query must be in open Poincare ball"
        );
        if self.count == 0 {
            out_val.fill(0.0);
            out_weights.fill(0.0);
            return 0.0;
        }
        let mut min_dist = f32::MAX;
        for idx in 0..self.count {
            let off = idx * self.dim_key;
            let dist = Self::poincare_distance(
                q_pnc,
                q_sq,
                &self.keys[off..off + self.dim_key],
                self.norm_sq[idx],
            );
            min_dist = min_dist.min(dist);
            out_weights[idx] = dist;
        }
        if let Some(k) = self.top_k.filter(|&k| k < self.count) {
            // Exact search, NOT an ANN index: all keys are scanned. Only k value
            // vectors are mixed. Nonnegative distance bits sort numerically;
            // slot index breaks ties deterministically, keeping the first k.
            let mut nearest = std::collections::BinaryHeap::with_capacity(k + 1);
            for (idx, &distance) in out_weights[..self.count].iter().enumerate() {
                nearest.push((distance.to_bits(), idx));
                if nearest.len() > k {
                    nearest.pop();
                }
            }
            let mut selected = nearest.into_vec();
            selected.sort_unstable_by_key(|&(_, idx)| idx);
            out_weights.fill(0.0);
            let sum: f32 = selected
                .iter()
                .map(|&(bits, _)| ((min_dist - f32::from_bits(bits)) / tau).exp())
                .sum();
            out_val.fill(0.0);
            for (bits, idx) in selected {
                let weight = ((min_dist - f32::from_bits(bits)) / tau).exp() / sum;
                out_weights[idx] = weight;
                let off = idx * self.dim_val;
                for j in 0..self.dim_val {
                    out_val[j] += weight * self.values[off + j];
                }
            }
            return min_dist;
        }
        let mut sum = 0.0;
        for w in &mut out_weights[..self.count] {
            // Subtract before dividing: even a subnormal tau leaves the nearest
            // entry at exp(0), rather than subtracting two -infinity scores.
            *w = ((min_dist - *w) / tau).exp();
            sum += *w;
        }
        out_val.fill(0.0);
        for idx in 0..self.count {
            let w = out_weights[idx] / sum;
            out_weights[idx] = w;
            let off = idx * self.dim_val;
            for j in 0..self.dim_val {
                out_val[j] += w * self.values[off + j];
            }
        }
        min_dist
    }

    /// Control read for feature benchmarks: cosine similarity in the stored
    /// Euclidean coordinates. This is deliberately an opt-in helper; the
    /// production PSSA path continues to use `retrieve_soft_into` above.
    pub fn retrieve_soft_euclidean_into(
        &self,
        q: &[f32],
        tau: f32,
        out_val: &mut [f32],
        out_weights: &mut [f32],
    ) -> f32 {
        assert_eq!(q.len(), self.dim_key);
        assert_eq!(out_val.len(), self.dim_val);
        assert!(out_weights.len() >= self.count);
        assert!(tau.is_finite() && tau > 0.0);
        if self.count == 0 {
            out_val.fill(0.0);
            out_weights.fill(0.0);
            return 0.0;
        }
        let q_norm = q
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt();
        let mut max_distance = f32::NEG_INFINITY;
        for idx in 0..self.count {
            let off = idx * self.dim_key;
            let (dot, k_norm_sq) = q
                .iter()
                .enumerate()
                .fold((0.0f64, 0.0f64), |(d, n), (j, x)| {
                    let k = self.keys[off + j] as f64;
                    (d + *x as f64 * k, n + k * k)
                });
            let cosine = if q_norm > 0.0 && k_norm_sq > 0.0 {
                dot / (q_norm * k_norm_sq.sqrt())
            } else {
                0.0
            };
            let distance = (1.0 - cosine).clamp(0.0, 2.0) as f32;
            out_weights[idx] = -distance;
            max_distance = max_distance.max(-distance);
        }
        let mut sum = 0.0f32;
        for weight in &mut out_weights[..self.count] {
            *weight = ((*weight - max_distance) / tau).exp();
            sum += *weight;
        }
        out_val.fill(0.0);
        for idx in 0..self.count {
            let weight = out_weights[idx] / sum;
            out_weights[idx] = weight;
            let off = idx * self.dim_val;
            for j in 0..self.dim_val {
                out_val[j] += weight * self.values[off + j];
            }
        }
        -max_distance
    }

    /// Opt-in gated write for the hybrid read: like `insert`, but records a
    /// write strength the hybrid read multiplies into its softmax weights.
    /// gate must be finite and nonnegative (1.0 is the ungated default).
    pub fn insert_gated(&mut self, key_pnc: &[f32], val: &[f32], gate: f32) -> usize {
        assert!(
            gate.is_finite() && gate >= 0.0,
            "hybrid write gate must be finite and nonnegative"
        );
        let idx = self.insert(key_pnc, val);
        self.hybrid_gate[idx] = gate;
        idx
    }

    /// Age every live slot by one step for hybrid-read recency decay. Ages
    /// saturate at u64::MAX; a write (plain or gated) resets the slot to 0.
    pub fn bump_hybrid_ages(&mut self) {
        for age in &mut self.hybrid_age[..self.count] {
            *age = age.saturating_add(1);
        }
    }

    /// Switch this bank between the standard soft read and the hybrid read.
    /// `lam` must be finite and in (0.0, 1.0]; 1.0 disables recency decay.
    pub fn set_hybrid_read(&mut self, enabled: bool, lam: f32) -> Result<(), String> {
        if !lam.is_finite() || lam <= 0.0 || lam > 1.0 {
            return Err("hybrid decay lam must be in (0.0, 1.0]".into());
        }
        self.hybrid_enabled = enabled;
        self.hybrid_lam = lam;
        Ok(())
    }

    /// Gated variant of `insert_protected`: the same refractory-overwrite
    /// defense, but the recorded slot also carries a hybrid write strength.
    /// CPU-only: the hybrid read is not staged on GPU backends.
    pub fn insert_gated_protected(
        &mut self,
        key_pnc: &[f32],
        val: &[f32],
        gate: f32,
        surprise: f32,
        current_step: usize,
    ) -> Option<usize> {
        assert!(
            gate.is_finite() && gate >= 0.0,
            "hybrid write gate must be finite and nonnegative"
        );
        if self.count < self.capacity {
            let idx = self.insert_gated(key_pnc, val, gate);
            self.last_seen_step[idx] = current_step;
            return Some(idx);
        }
        let idx = self.write_head;
        match RateLimiterGate::apply_refractory_overwrite(
            &mut self.confidence[idx],
            &mut self.last_seen_step[idx],
            current_step,
            surprise,
        ) {
            UpdateOutcome::Defended { .. } | UpdateOutcome::Stable { .. } => None,
            UpdateOutcome::Overwritten => {
                let inserted = self.insert_gated(key_pnc, val, gate);
                self.last_seen_step[inserted] = current_step;
                Some(inserted)
            }
        }
    }

    /// Hybrid read, port of the pinned chunk-bank design (nightly research,
    /// 2026-11-10/11): w = softmax(g_i * lam^age_i * exp((min_dist - dist_i)/tau)).
    /// The base softmax matches `retrieve_soft_into` exactly; the learned write
    /// gate and recency decay multiply each slot's numerator before the final
    /// normalization, so the read keeps attention's capacity behavior while
    /// letting the newest binding win on repeated keys.
    ///
    /// Neutral settings (gate 1.0, lam 1.0) reproduce `retrieve_soft_into`
    /// bit for bit. If every weighted slot is fully gated to zero, the read
    /// falls back to the unweighted softmax so it never returns all zeros.
    /// lam must be in (0.0, 1.0]; decay is computed in f64 as
    /// exp(age * ln(lam)) so large ages underflow to zero instead of NaN.
    pub fn retrieve_hybrid_into(
        &self,
        q_pnc: &[f32],
        tau: f32,
        lam: f32,
        out_val: &mut [f32],
        out_weights: &mut [f32],
    ) -> f32 {
        assert_eq!(q_pnc.len(), self.dim_key);
        assert_eq!(out_val.len(), self.dim_val);
        assert!(out_weights.len() >= self.count);
        assert!(
            tau.is_finite() && tau > 0.0,
            "tau must be positive and finite"
        );
        assert!(
            lam.is_finite() && lam > 0.0 && lam <= 1.0,
            "hybrid decay lam must be in (0.0, 1.0]"
        );
        if self.count == 0 {
            out_val.fill(0.0);
            out_weights.fill(0.0);
            return 0.0;
        }
        let log_lam = (lam as f64).ln();
        let q_sq = Self::squared_norm(q_pnc);
        assert!(
            q_sq.is_finite() && q_sq < 1.0,
            "query must be in open Poincare ball"
        );
        let mut min_dist = f32::MAX;
        for idx in 0..self.count {
            let off = idx * self.dim_key;
            let dist = Self::poincare_distance(
                q_pnc,
                q_sq,
                &self.keys[off..off + self.dim_key],
                self.norm_sq[idx],
            );
            min_dist = min_dist.min(dist);
            out_weights[idx] = dist;
        }
        // Optional top-k selection on distance, mirroring the soft read, then
        // gating and decay apply to the survivors before renormalization.
        let mut live = vec![false; self.count];
        if let Some(k) = self.top_k.filter(|&k| k < self.count) {
            let mut nearest = std::collections::BinaryHeap::with_capacity(k + 1);
            for (idx, &distance) in out_weights[..self.count].iter().enumerate() {
                nearest.push((distance.to_bits(), idx));
                if nearest.len() > k {
                    nearest.pop();
                }
            }
            for (_, idx) in nearest.into_iter() {
                live[idx] = true;
            }
        } else {
            live.iter_mut().for_each(|l| *l = true);
        }
        // Distances must survive the weight pass: the fully-gated fallback
        // below recomputes the unweighted softmax from them.
        let dists: Vec<f32> = out_weights[..self.count].to_vec();
        let mut sum = 0.0f32;
        for idx in 0..self.count {
            if live[idx] {
                let decay = ((self.hybrid_age[idx] as f64) * log_lam).exp() as f32;
                let w =
                    ((min_dist - dists[idx]) / tau).exp() * self.hybrid_gate[idx] * decay;
                out_weights[idx] = w;
                sum += w;
            } else {
                out_weights[idx] = 0.0;
            }
        }
        if sum == 0.0 {
            // Fully gated out: fall back to the unweighted softmax over live slots.
            sum = 0.0;
            for idx in 0..self.count {
                if live[idx] {
                    let w = ((min_dist - dists[idx]) / tau).exp();
                    out_weights[idx] = w;
                    sum += w;
                }
            }
        }
        out_val.fill(0.0);
        for idx in 0..self.count {
            if live[idx] {
                let w = out_weights[idx] / sum;
                out_weights[idx] = w;
                let off = idx * self.dim_val;
                for j in 0..self.dim_val {
                    out_val[j] += w * self.values[off + j];
                }
            }
        }
        min_dist
    }
    /// Keep only the live entries whose `keep` flag is true, compacting them
    /// toward the front of the ring while preserving their relative order.
    /// The read output for any retained query is unchanged (keys, values,
    /// gates and ages move together), so compaction is bit-safe for the
    /// retrieval path. `keep` must have length `capacity`.
    pub fn compact_retain(&mut self, keep: &[bool]) {
        assert!(keep.len() == self.capacity, "keep mask must cover capacity");
        let mut out = 0usize;
        for idx in 0..self.count {
            if keep[idx] {
                if out != idx {
                    self.keys.copy_within(idx * self.dim_key..idx * self.dim_key + self.dim_key, out * self.dim_key);
                    self.values.copy_within(idx * self.dim_val..idx * self.dim_val + self.dim_val, out * self.dim_val);
                    self.norm_sq[out] = self.norm_sq[idx];
                    self.confidence[out] = self.confidence[idx];
                    self.last_seen_step[out] = self.last_seen_step[idx];
                    self.hybrid_gate[out] = self.hybrid_gate[idx];
                    self.hybrid_age[out] = self.hybrid_age[idx];
                }
                out += 1;
            }
        }
        self.count = out;
        self.write_head = out % self.capacity.max(1);
    }

    /// Fold the aged entries of this (small/fast) bank into a (big/slow) bank
    /// as compressed summaries: each consecutive group of `group` entries with
    /// `hybrid_age >= age_threshold` becomes one slow-bank entry holding the
    /// Euclidean mean of the group's keys and values (a convex mean of
    /// interior ball points stays interior, so no re-projection is needed),
    /// with the max group gate.
    /// Folded entries are then dropped from this bank. Returns how many
    /// summaries were written. CPU-only: mirrors the hybrid read's CPU scope.
    pub fn fold_to_slow(&mut self, slow: &mut Self, age_threshold: u64, group: usize) -> usize {
        assert!(group > 0, "fold group size must be positive");
        assert_eq!(self.dim_key, slow.dim_key, "fold requires matching key dims");
        assert_eq!(self.dim_val, slow.dim_val, "fold requires matching value dims");
        let d_k = self.dim_key;
        let d_v = self.dim_val;
        let mut folded = 0usize;
        let mut summaries: Vec<(Vec<f32>, Vec<f32>, f32)> = Vec::new();
        let mut i = 0usize;
        while i < self.count {
            if self.hybrid_age[i] < age_threshold {
                i += 1;
                continue;
            }
            // Groups cover consecutive aged entries only; the first fresh
            // entry ends the group so nothing unaged is ever folded.
            let mut end = i + 1;
            while end < self.count && end - i < group && self.hybrid_age[end] >= age_threshold {
                end += 1;
            }
            let n = (end - i) as f32;
            let mut mean_key = vec![0.0f32; d_k];
            let mut mean_val = vec![0.0f32; d_v];
            let mut gate = 0.0f32;
            for idx in i..end {
                for k in 0..d_k {
                    mean_key[k] += self.keys[idx * d_k + k];
                }
                for v in 0..d_v {
                    mean_val[v] += self.values[idx * d_v + v];
                }
                gate = gate.max(self.hybrid_gate[idx]);
            }
            for k in mean_key.iter_mut() {
                *k /= n;
            }
            for v in mean_val.iter_mut() {
                *v /= n;
            }
            // Stored keys are already Poincare points (norm < 1), and a convex
            // mean of interior points stays interior, so the summary key is a
            // valid ball point without another projection. Guard-project only
            // if rounding ever pushes the mean to the boundary.
            let mut projected = vec![0.0f32; d_k];
            let mean_sq: f32 = mean_key.iter().map(|x| x * x).sum();
            if mean_sq >= 0.9999 {
                Self::diffeomorphic_project(&mean_key, &mut projected);
                summaries.push((projected, mean_val, gate));
            } else {
                summaries.push((mean_key, mean_val, gate));
            }
            folded += 1;
            i = end;
        }
        if folded > 0 {
            let keep: Vec<bool> = (0..self.capacity)
                .map(|idx| idx >= self.count || self.hybrid_age[idx] < age_threshold)
                .collect();
            self.compact_retain(&keep);
            for (key, val, gate) in summaries {
                slow.insert_gated(&key, &val, gate);
            }
        }
        folded
    }
}

#[cfg(test)]
mod tests {
    use super::HyperbolicEpisodicBankV2 as Bank;

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    fn assert_capped(value: &[f32], cap: f32) {
        assert!(value.iter().all(|x| x.is_finite()));
        let norm_sq: f64 = value.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!(norm_sq <= (cap as f64) * (cap as f64));
    }

    fn assert_metadata_eq(a: &Bank, b: &Bank) {
        assert_eq!(a.capacity, b.capacity);
        assert_eq!(a.count, b.count);
        assert_eq!(a.dim_key, b.dim_key);
        assert_eq!(a.dim_val, b.dim_val);
        assert_eq!(a.write_head, b.write_head);
        assert_eq!(bits(&a.keys), bits(&b.keys));
        assert_eq!(bits(&a.norm_sq), bits(&b.norm_sq));
        assert_eq!(bits(&a.confidence), bits(&b.confidence));
        assert_eq!(a.last_seen_step, b.last_seen_step);
    }

    #[test]
    fn value_cap_clamps_insert_and_ring_overwrite_without_changing_metadata() {
        let mut uncapped = Bank::new(2, 2, 2);
        let mut capped = uncapped.clone();
        capped.set_value_cap(Some(2.0));
        for (key, value) in [
            ([0.25, -0.125], [6.0, 8.0]),
            ([-0.5, 0.25], [0.0, -1.0]),
            ([0.125, 0.0], [30.0, -40.0]),
        ] {
            let idx = uncapped.insert(&key, &value);
            assert_eq!(capped.insert(&key, &value), idx);
            assert_metadata_eq(&capped, &uncapped);
            for stored in capped.values.chunks_exact(capped.dim_val) {
                assert_capped(stored, 2.0);
            }
        }
        assert_eq!(capped.write_head, 1);
        assert_eq!(&capped.values[2..4], &[0.0, -1.0]);
    }

    #[test]
    fn value_cap_clamps_protected_writes_but_not_defended_values() {
        let mut bank = Bank::new(1, 1, 2);
        bank.set_value_cap(Some(1.0));
        assert_eq!(bank.insert_protected(&[0.1], &[3.0, 4.0], 0.0, 1), Some(0));
        assert_capped(&bank.values, 1.0);
        let before = bank.clone();
        assert_eq!(bank.insert_protected(&[0.2], &[30.0, 40.0], 0.0, 2), None);
        assert_eq!(bits(&bank.values), bits(&before.values));
        assert_eq!(bits(&bank.keys), bits(&before.keys));
        assert_eq!(bits(&bank.norm_sq), bits(&before.norm_sq));
        assert_eq!(
            bank.insert_protected(&[0.2], &[-30.0, 40.0], 1e6, 1000),
            Some(0)
        );
        assert_capped(&bank.values, 1.0);
        assert!(bank.values[0] < 0.0);
        assert_eq!(bank.keys, vec![0.2]);
        assert_eq!(bank.norm_sq[0], Bank::squared_norm(&[0.2]));
        assert_eq!(bank.confidence, vec![1.0]);
        assert_eq!(bank.last_seen_step, vec![1000]);
    }

    #[test]
    fn enabling_value_cap_clamps_existing_and_loaded_unused_slots_only() {
        let mut bank = Bank::new(3, 2, 2);
        bank.insert(&[0.25, -0.5], &[3.0, 4.0]);
        bank.insert(&[-0.125, 0.25], &[0.125, -0.25]);
        // Checkpoints store all capacity slots, not just occupied slots.
        bank.values[4..6].copy_from_slice(&[10.0, -20.0]);
        bank.confidence[0] = 3.5;
        bank.last_seen_step[0] = 42;
        let before = bank.clone();
        bank.set_value_cap(Some(1.0));
        assert_eq!(bank.value_cap, Some(1.0));
        assert_metadata_eq(&bank, &before);
        for value in bank.values.chunks_exact(bank.dim_val) {
            assert_capped(value, 1.0);
        }
        assert_eq!(bits(&bank.values[2..4]), bits(&before.values[2..4]));
    }

    #[test]
    fn value_cap_can_be_tightened_and_disabled_without_restoring_values() {
        let mut bank = Bank::new(1, 1, 2);
        bank.insert(&[0.0], &[3.0, 4.0]);
        bank.set_value_cap(Some(4.0));
        assert_capped(&bank.values, 4.0);
        let capped = bits(&bank.values);
        bank.set_value_cap(Some(10.0));
        assert_eq!(bits(&bank.values), capped);
        bank.set_value_cap(Some(0.5));
        assert_capped(&bank.values, 0.5);
        let capped = bits(&bank.values);
        bank.set_value_cap(None);
        assert_eq!(bank.value_cap, None);
        assert_eq!(bits(&bank.values), capped);
        bank.insert(&[0.0], &[30.0, 40.0]);
        assert_eq!(bits(&bank.values), bits(&[30.0, 40.0]));
    }

    #[test]
    fn disabled_value_cap_preserves_exact_copy_bits() {
        let mut bank = Bank::new(1, 1, 8);
        assert_eq!(bank.value_cap, None);
        let value = [
            0.0,
            -0.0,
            f32::MAX,
            -f32::MAX,
            f32::from_bits(0x7fc0_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ];
        bank.insert(&[0.0], &value);
        assert_eq!(bits(&bank.values), bits(&value));
        bank.set_value_cap(None);
        assert_eq!(bits(&bank.values), bits(&value));
        let overwritten = value.map(|x| -x);
        bank.insert(&[0.1], &overwritten);
        assert_eq!(bits(&bank.values), bits(&overwritten));
    }

    #[test]
    fn enabled_value_cap_preserves_under_limit_bits() {
        let mut bank = Bank::new(1, 1, 3);
        bank.set_value_cap(Some(1.0));
        let value = [-0.0, f32::from_bits(1), 0.5];
        bank.insert(&[0.0], &value);
        assert_eq!(bits(&bank.values), bits(&value));
        bank.set_value_cap(Some(1.0));
        assert_eq!(bits(&bank.values), bits(&value));
    }

    #[test]
    fn value_cap_handles_extreme_finite_values_and_caps() {
        for cap in [1.0, f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
            let mut bank = Bank::new(1, 1, 3);
            bank.set_value_cap(Some(cap));
            bank.insert(&[0.0], &[f32::MAX, -f32::MAX, f32::MAX]);
            assert_capped(&bank.values, cap);
        }
    }

    #[test]
    fn value_cap_corrects_normal_and_subnormal_rounding_overshoot() {
        // Direct nearest-f32 rounding of the normalized 3-4-5 vector overshoots.
        let rounded_norm_sq = (0.6f32 as f64).powi(2) + (0.8f32 as f64).powi(2);
        assert!(rounded_norm_sq > 1.0);
        let mut bank = Bank::new(1, 1, 2);
        bank.set_value_cap(Some(1.0));
        bank.insert(&[0.0], &[3.0, 4.0]);
        assert_capped(&bank.values, 1.0);
        assert!((bank.values[0] - 0.6).abs() <= f32::EPSILON);
        assert!((bank.values[1] - 0.8).abs() <= f32::EPSILON);

        let tiny = f32::from_bits(1);
        bank.set_value_cap(Some(tiny));
        bank.insert(&[0.0], &[tiny, -tiny]);
        assert_capped(&bank.values, tiny);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA GPU; checks PTX cap rounding and protected-write semantics"]
    fn cuda_value_cap_matches_cpu_bits_and_metadata() {
        use crate::backend::Device;
        let ctx = crate::cuda::CudaContext::init().expect("CUDA GPU required");
        let device = Device::Cuda(ctx.clone());
        for cap in [1.0, f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
            let mut old = Bank::new(3, 1, 3);
            old.insert(&[0.1], &[3.0, -4.0, 0.0]);
            old.values[3..6].copy_from_slice(&[f32::MAX, -f32::MAX, f32::MAX]);
            old.values[6..9].copy_from_slice(&[-0.0, f32::from_bits(1), 0.5]);
            let mut new = old.clone();
            old.set_value_cap(Some(cap));
            new.set_value_cap_with_device(Some(cap), &device);
            assert_eq!(bits(&new.values), bits(&old.values));
            assert_metadata_eq(&new, &old);
            for (step, surprise, value) in [
                (1, 0.0, [3.0, 4.0, 0.0]),
                (2, 0.0, [-0.0, f32::from_bits(1), 0.125]),
                (3, 0.0, [f32::NAN; 3]), // defended: must not cap/reject unused input
                (1000, 1e6, [f32::MAX, -f32::MAX, f32::MAX]),
            ] {
                let a = old.insert_protected(&[0.2], &value, surprise, step);
                let b = new.insert_protected_with_device(&[0.2], &value, surprise, step, &device);
                assert_eq!(a, b);
                assert_eq!(bits(&new.values), bits(&old.values));
                assert_metadata_eq(&new, &old);
                for value in new.values.chunks_exact(3) {
                    assert_capped(value, cap);
                }
            }
            old.set_value_cap(None);
            new.set_value_cap_with_device(None, &device);
            assert_eq!(new, old);
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(ctx.cap_memory_values(&mut [bad, 0.0], 2, 1.0).is_err());
        }
    }

    #[test]
    fn invalid_value_caps_are_rejected_without_changing_the_bank() {
        let mut bank = Bank::new(1, 1, 2);
        bank.insert(&[0.25], &[3.0, 4.0]);
        let before = bank.clone();
        for cap in [0.0, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                bank.set_value_cap(Some(cap));
            }));
            assert!(result.is_err());
            assert_eq!(bank, before);
        }
    }
    #[test]
    fn hybrid_read_at_neutral_settings_matches_soft_read_bitwise() {
        let mut bank = Bank::new(8, 4, 3);
        let mut seed = 7u64;
        for i in 0..5 {
            let mut v = Vec::with_capacity(4);
            for _ in 0..4 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
                v.push(x as f32);
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let k: Vec<f32> = v.iter().map(|x| 0.5 * x / norm).collect();
            bank.insert(&k, &[i as f32, (2 * i) as f32, (3 * i) as f32]);
            bank.bump_hybrid_ages();
        }
        let mut q = Vec::with_capacity(4);
        for _ in 0..4 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            q.push(x as f32);
        }
        let q_norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        let q: Vec<f32> = q.iter().map(|x| 0.5 * x / q_norm).collect();
        let mut soft_val = vec![0.0; 3];
        let mut soft_w = vec![0.0; 8];
        let soft = bank.retrieve_soft_into(&q, 0.7, &mut soft_val, &mut soft_w);
        let mut hy_val = vec![0.0; 3];
        let mut hy_w = vec![0.0; 8];
        let hy = bank.retrieve_hybrid_into(&q, 0.7, 1.0, &mut hy_val, &mut hy_w);
        assert_eq!(bits(&soft_val), bits(&hy_val));
        assert_eq!(bits(&soft_w[..bank.count]), bits(&hy_w[..bank.count]));
        assert_eq!(soft.to_bits(), hy.to_bits());
    }

    #[test]
    fn hybrid_read_resolves_rebinding_by_recency() {
        let mut bank = Bank::new(4, 2, 2);
        let k = [0.5f32, 0.0];
        bank.insert(&k, &[1.0, 0.0]);
        for _ in 0..5000 {
            bank.bump_hybrid_ages();
        }
        bank.insert(&k, &[0.0, 1.0]);
        for _ in 0..5000 {
            bank.bump_hybrid_ages();
        }
        let mut val = vec![0.0; 2];
        let mut w = vec![0.0; 4];
        bank.retrieve_hybrid_into(&k, 0.5, 0.999, &mut val, &mut w);
        assert!(
            val[1] > 0.99 && val[0] < 0.01,
            "newest binding must win under decay, got {val:?}"
        );
        bank.retrieve_hybrid_into(&k, 0.5, 1.0, &mut val, &mut w);
        assert!(
            val[0] > 0.45 && val[0] < 0.55,
            "without decay both bindings mix, got {val:?}"
        );
    }

    #[test]
    fn hybrid_gate_zero_slots_drop_out_of_the_read() {
        let mut bank = Bank::new(4, 2, 2);
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], 0.0);
        bank.insert_gated(&[0.0f32, 0.5], &[0.0, 1.0], 1.0);
        let mut val = vec![0.0; 2];
        let mut w = vec![0.0; 4];
        bank.retrieve_hybrid_into(&[0.5f32, 0.0], 0.5, 0.999, &mut val, &mut w);
        assert!(val[1] > 0.999, "gated-out slot must not contribute: {val:?}");
        assert_eq!(w[0], 0.0);
    }

    #[test]
    fn fully_gated_read_falls_back_to_unweighted_softmax() {
        let mut bank = Bank::new(4, 2, 2);
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], 0.0);
        bank.insert_gated(&[0.0f32, 0.5], &[0.0, 1.0], 0.0);
        let mut val = vec![0.0; 2];
        let mut w = vec![0.0; 4];
        bank.retrieve_hybrid_into(&[0.5f32, 0.0], 0.5, 1.0, &mut val, &mut w);
        let mut soft_val = vec![0.0; 2];
        let mut soft_w = vec![0.0; 4];
        bank.retrieve_soft_into(&[0.5f32, 0.0], 0.5, &mut soft_val, &mut soft_w);
        assert!(
            val[0] > 0.9 && (val[0] - soft_val[0]).abs() < 1e-6,
            "fallback must equal the unweighted soft read: {val:?} vs {soft_val:?}"
        );
    }

    #[test]
    fn grow_copies_hybrid_gate_and_age() {
        let mut bank = Bank::new(4, 2, 2);
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], 0.5);
        bank.bump_hybrid_ages();
        bank.bump_hybrid_ages();
        bank.grow(16).unwrap();
        assert_eq!(bank.hybrid_gate[0], 0.5);
        assert_eq!(bank.hybrid_age[0], 2);
        let mut val = vec![0.0; 2];
        let mut w = vec![0.0; 16];
        bank.retrieve_hybrid_into(&[0.5f32, 0.0], 0.5, 1.0, &mut val, &mut w);
        assert!(val[0] > 0.999, "hybrid metadata must survive grow: {val:?}");
    }

    #[test]
    fn hybrid_metadata_resets_on_ring_overwrite() {
        let mut bank = Bank::new(2, 2, 2);
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], 0.25);
        bank.insert(&[0.0f32, 0.5], &[0.0, 1.0]);
        for _ in 0..3 {
            bank.bump_hybrid_ages();
        }
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 1.0], 0.75);
        assert_eq!(bank.hybrid_gate[0], 0.75);
        assert_eq!(bank.hybrid_age[0], 0);
    }

    #[test]
    #[should_panic(expected = "hybrid decay lam")]
    fn hybrid_read_rejects_lam_out_of_range() {
        let bank = Bank::new(2, 2, 2);
        let mut val = vec![0.0; 2];
        let mut w = vec![0.0; 2];
        bank.retrieve_hybrid_into(&[0.5f32, 0.0], 0.5, 1.2, &mut val, &mut w);
    }

    #[test]
    #[should_panic(expected = "hybrid write gate")]
    fn insert_gated_rejects_negative_gate() {
        let mut bank = Bank::new(2, 2, 2);
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], -0.1);
    }
    #[test]
    fn hybrid_read_toggle_validates_lam() {
        let mut bank = Bank::new(2, 2, 2);
        assert!(bank.set_hybrid_read(true, 0.0).is_err());
        assert!(bank.set_hybrid_read(true, 1.5).is_err());
        assert!(bank.set_hybrid_read(true, f32::NAN).is_err());
        assert!(bank.set_hybrid_read(true, 0.999).is_ok());
        assert!(bank.hybrid_enabled);
        assert_eq!(bank.hybrid_lam, 0.999);
        assert!(bank.set_hybrid_read(false, 1.0).is_ok());
        assert!(!bank.hybrid_enabled);
    }

    #[test]
    fn hybrid_enabled_neutral_matches_soft_read() {
        let mut bank = Bank::new(4, 2, 2);
        bank.insert(&[0.5f32, 0.0], &[1.0, 0.0]);
        bank.insert(&[0.0f32, 0.5], &[0.0, 1.0]);
        bank.insert(&[0.3f32, 0.3], &[0.5, 0.5]);
        assert!(bank.set_hybrid_read(true, 1.0).is_ok());
        let mut hybrid_val = vec![0.0f32; 2];
        let mut hybrid_w = vec![0.0f32; 4];
        bank.retrieve_hybrid_into(&[0.4f32, 0.1], 0.5, 1.0, &mut hybrid_val, &mut hybrid_w);
        let mut soft_val = vec![0.0f32; 2];
        let mut soft_w = vec![0.0f32; 4];
        bank.retrieve_soft_into(&[0.4f32, 0.1], 0.5, &mut soft_val, &mut soft_w);
        assert_eq!(bits(&hybrid_val), bits(&soft_val));
        assert_eq!(bits(&hybrid_w[..bank.count]), bits(&soft_w[..bank.count]));
    }

    #[test]
    fn gated_protected_write_records_gate_and_step() {
        let mut bank = Bank::new(2, 2, 2);
        let idx = bank
            .insert_gated_protected(&[0.5f32, 0.0], &[1.0, 0.0], 0.4, 3.0, 7)
            .expect("fresh-bank insert should land");
        assert_eq!(idx, 0);
        assert_eq!(bank.hybrid_gate[0], 0.4);
        assert_eq!(bank.last_seen_step[0], 7);
        assert_eq!(bank.count, 1);
    }

    #[test]
    fn grow_preserves_hybrid_read_settings() {
        let mut bank = Bank::new(2, 2, 2);
        assert!(bank.set_hybrid_read(true, 0.99).is_ok());
        bank.insert_gated(&[0.5f32, 0.0], &[1.0, 0.0], 0.3);
        bank.grow(4).expect("grow must succeed");
        assert!(bank.hybrid_enabled);
        assert_eq!(bank.hybrid_lam, 0.99);
        assert_eq!(bank.hybrid_gate[0], 0.3);
    }

    #[test]
    fn compact_retain_preserves_entry_bits_and_read_output() {
        let mut bank = Bank::new(4, 2, 2);
        bank.insert(&[0.5, 0.0], &[1.0, 0.0]);
        bank.insert(&[0.0, 0.5], &[0.0, 2.0]);
        bank.insert(&[0.25, 0.25], &[3.0, 0.0]);
        bank.hybrid_gate[2] = 0.5;
        bank.hybrid_age[2] = 7;
        let mut before = vec![0.0f32; 2];
        let mut weights = vec![0.0f32; bank.capacity];
        bank.retrieve_soft_into(&[0.4, 0.1], 1.0, &mut before, &mut weights);

        let keep: Vec<bool> = vec![true, false, true, false];
        bank.compact_retain(&keep);
        assert_eq!(bank.count, 2);
        assert_eq!(bank.write_head, 2);
        assert_eq!(bank.hybrid_gate[1], 0.5);
        assert_eq!(bank.hybrid_age[1], 7);
        // Slot 2 keeps its pre-compaction contents (dead slots are not cleared).
        assert_eq!(bits(&bank.values), bits(&[1.0, 0.0, 3.0, 0.0, 3.0, 0.0, 0.0, 0.0]));

        // The compacted bank reads exactly like a fresh bank holding only the
        // retained entries: dropped entries leave the read entirely.
        let mut fresh = Bank::new(4, 2, 2);
        fresh.insert(&[0.5, 0.0], &[1.0, 0.0]);
        fresh.insert(&[0.25, 0.25], &[3.0, 0.0]);
        let mut after = vec![0.0f32; 2];
        let mut weights2 = vec![0.0f32; bank.capacity];
        bank.retrieve_soft_into(&[0.4, 0.1], 1.0, &mut after, &mut weights2);
        let mut reference = vec![0.0f32; 2];
        let mut weights3 = vec![0.0f32; fresh.capacity];
        fresh.retrieve_soft_into(&[0.4, 0.1], 1.0, &mut reference, &mut weights3);
        assert_eq!(bits(&after), bits(&reference));
    }

    #[test]
    fn compact_retain_ignores_dead_slots_and_handles_full_compaction() {
        let mut bank = Bank::new(3, 2, 2);
        bank.insert(&[0.5, 0.0], &[1.0, 0.0]);
        let keep = vec![false, false, false];
        bank.compact_retain(&keep);
        assert_eq!(bank.count, 0);
        assert_eq!(bank.write_head, 0);
        let idx = bank.insert(&[0.5, 0.0], &[1.0, 0.0]);
        assert_eq!(idx, 0);
    }

    #[test]
    fn fold_to_slow_writes_group_means_and_drops_folded_entries() {
        let mut small = Bank::new(6, 2, 2);
        // Three aged entries, three fresh ones.
        small.insert_gated(&[0.5, 0.0], &[2.0, 0.0], 0.5);
        small.insert_gated(&[0.0, 0.5], &[0.0, 4.0], 0.25);
        small.insert_gated(&[0.25, 0.25], &[1.0, 1.0], 1.0);
        small.insert_gated(&[0.9, 0.0], &[8.0, 0.0], 1.0);
        small.insert_gated(&[0.0, 0.9], &[0.0, 8.0], 0.0);
        small.hybrid_age[0] = 10;
        small.hybrid_age[1] = 12;
        small.hybrid_age[2] = 11;
        let mut slow = Bank::new(8, 2, 2);
        let wrote = small.fold_to_slow(&mut slow, 10, 2);
        assert_eq!(wrote, 2);
        assert_eq!(slow.count, 2);
        assert_eq!(small.count, 2);
        // Summary 0: mean of the first two aged entries. The mean of two
        // interior ball points is interior, so the plain mean is stored.
        assert_eq!(bits(&slow.keys[..2]), bits(&[0.25, 0.25]));
        assert_eq!(bits(&slow.values[..2]), bits(&[1.0, 2.0]));
        assert_eq!(slow.hybrid_gate[0], 0.5);
        // Summary 1: the third aged entry alone (fresh entries never fold).
        assert_eq!(bits(&slow.values[2..4]), bits(&[1.0, 1.0]));
        assert_eq!(slow.hybrid_gate[1], 1.0);
        // Fresh entries survive in front order.
        assert_eq!(bits(&small.values[..4]), bits(&[8.0, 0.0, 0.0, 8.0]));
    }

    #[test]
    fn fold_to_slow_without_aged_entries_is_a_no_op() {
        let mut small = Bank::new(2, 2, 2);
        small.insert(&[0.5, 0.0], &[1.0, 0.0]);
        let mut slow = Bank::new(2, 2, 2);
        assert_eq!(small.fold_to_slow(&mut slow, 5, 2), 0);
        assert_eq!(slow.count, 0);
        assert_eq!(small.count, 1);
    }

    #[test]
    fn fold_to_slow_respects_slow_capacity_ring_overwrite() {
        let mut small = Bank::new(4, 2, 2);
        small.insert(&[0.5, 0.0], &[1.0, 0.0]);
        small.insert(&[0.0, 0.5], &[0.0, 1.0]);
        small.insert(&[0.25, 0.25], &[1.0, 1.0]);
        for age in small.hybrid_age.iter_mut() {
            *age = 9;
        }
        let mut slow = Bank::new(1, 2, 2);
        assert_eq!(small.fold_to_slow(&mut slow, 5, 2), 2);
        assert_eq!(slow.count, 1);
        assert_eq!(small.count, 0);
        // The ring overwrote slot 0 with the last summary (entry 2 alone).
        assert_eq!(bits(&slow.values[..2]), bits(&[1.0, 1.0]));
    }
}
