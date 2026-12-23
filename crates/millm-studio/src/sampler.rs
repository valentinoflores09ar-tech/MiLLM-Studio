//! Muestreo de tokens compatible con la referencia NumPy de MiLLM-ES.
//!
//! Orden de operaciones (igual que `millm_studio/numpy_engine.py::generate`):
//! 1. `repeat_penalty` sobre los ids unicos ya vistos (prompt + generados).
//! 2. Si `temperature <= 0`: argmax deterministico.
//! 3. Si no: softmax(logits / temperature), filtro nucleus `top_p` (si
//!    `0 < top_p < 1`) y muestreo con RNG sembrable.
//!
//! El rastro X-Ray (`trace_probs`) se calcula siempre desde los logits
//! penalizados, con temperatura `max(temperature, 1e-5)` (o sin escalar si
//! `temperature <= 0`), tal como la referencia Python.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::engine::{shannon_entropy, EngineError};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: Option<u64>,
    pub trace_top_k: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.7,
            top_p: 0.9,
            repeat_penalty: 1.15,
            seed: None,
            trace_top_k: 5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProbCandidate {
    pub token_id: u32,
    pub prob: f64,
}

#[derive(Debug, Clone)]
pub struct SampleOutcome {
    pub token_id: u32,
    /// Probabilidad del token elegido bajo la distribucion de traza (no la
    /// probabilidad de muestreo tras `top_p`), igual que `tokenizers`/`numpy_engine`.
    pub prob: f64,
    pub entropy: f64,
    pub top_k: Vec<ProbCandidate>,
}

pub struct Sampler {
    rng: StdRng,
    pub params: SamplingParams,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x5EED_5EED)
        });
        Self {
            rng: StdRng::seed_from_u64(seed),
            params,
        }
    }

    /// Aplica `repeat_penalty` a los logits de los ids unicos presentes en
    /// `context_ids`: `v < 0 ? v * p : v / p` (referencia NumPy).
    pub fn apply_repeat_penalty(logits: &mut [f32], context_ids: &[u32], penalty: f32) {
        if (penalty - 1.0).abs() <= f32::EPSILON || !penalty.is_finite() || penalty <= 0.0 {
            return;
        }
        let mut seen = vec![false; logits.len()];
        for &id in context_ids {
            let idx = id as usize;
            if idx < logits.len() && !seen[idx] {
                seen[idx] = true;
                let v = logits[idx];
                logits[idx] = if v < 0.0 { v * penalty } else { v / penalty };
            }
        }
    }

    fn softmax_in_place(vals: &mut [f32]) {
        if vals.is_empty() {
            return;
        }
        let mut max_v = f32::NEG_INFINITY;
        for &v in vals.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        if !max_v.is_finite() {
            let uniform = 1.0 / vals.len() as f32;
            vals.fill(uniform);
            return;
        }
        let mut sum = 0.0f64;
        for v in vals.iter_mut() {
            let e = if v.is_finite() {
                ((*v - max_v) as f64).exp()
            } else {
                0.0
            };
            *v = e as f32;
            sum += e;
        }
        if sum > 0.0 {
            for v in vals.iter_mut() {
                *v = ((*v as f64) / sum) as f32;
            }
        } else {
            let uniform = 1.0 / vals.len() as f32;
            vals.fill(uniform);
        }
    }

    /// Ordena indices por probabilidad descendente con desempate por id ascendente.
    fn sorted_indices_desc(probs: &[f32]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
        idx
    }

    fn build_trace(logits: &[f32], token_id: u32, top_k_len: usize) -> SampleOutcome {
        let mut trace_probs: Vec<f32> = logits
            .iter()
            .map(|&v| if v.is_finite() { v } else { f32::NEG_INFINITY })
            .collect();
        Self::softmax_in_place(&mut trace_probs);
        let order = Self::sorted_indices_desc(&trace_probs);
        let top_k: Vec<ProbCandidate> = order
            .iter()
            .take(top_k_len)
            .map(|&i| ProbCandidate {
                token_id: i as u32,
                prob: trace_probs[i] as f64,
            })
            .collect();
        let probs64: Vec<f64> = trace_probs.iter().map(|&p| p as f64).collect();
        let entropy = shannon_entropy(&probs64);
        let prob = trace_probs.get(token_id as usize).copied().unwrap_or(0.0) as f64;
        SampleOutcome {
            token_id,
            prob,
            entropy,
            top_k,
        }
    }

    /// Muestrea el siguiente token a partir de los logits crudos del modelo.
    /// `context_ids` debe contener prompt + tokens ya generados (ids unicos).
    pub fn sample(
        &mut self,
        raw_logits: &[f32],
        context_ids: &[u32],
        include_trace: bool,
    ) -> Result<(u32, Option<SampleOutcome>), EngineError> {
        if raw_logits.is_empty() {
            return Err(EngineError::Runtime(
                "El modelo devolvio logits vacios (vocabulario de 0 tokens)".to_string(),
            ));
        }
        let mut logits = raw_logits.to_vec();
        for l in logits.iter_mut() {
            if l.is_nan() {
                *l = f32::NEG_INFINITY;
            }
        }
        Self::apply_repeat_penalty(&mut logits, context_ids, self.params.repeat_penalty);

        let temp = self.params.temperature;
        let top_p = self.params.top_p;

        // Rastro X-Ray (siempre disponible; se descarta si no se pidio).
        let trace_opt = if include_trace {
            let mut trace_logits = vec![0f32; logits.len()];
            if temp > 0.0 {
                let scale = 1.0 / temp.max(1e-5);
                for (dst, &src) in trace_logits.iter_mut().zip(logits.iter()) {
                    *dst = src * scale;
                }
            } else {
                trace_logits.copy_from_slice(&logits);
            }
            Some(trace_logits)
        } else {
            None
        };

        let token_id = if temp <= 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            best_idx as u32
        } else {
            let mut probs: Vec<f32> = logits
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        (v / temp).clamp(-1e30, 1e30)
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            Self::softmax_in_place(&mut probs);
            if 0.0 < top_p && top_p < 1.0 {
                let order = Self::sorted_indices_desc(&probs);
                let mut kept: Vec<(usize, f64)> = Vec::new();
                let mut cum = 0.0f64;
                for (rank, &idx) in order.iter().enumerate() {
                    let p = probs[idx] as f64;
                    let keep = rank == 0 || (cum) <= top_p as f64;
                    cum += p;
                    if keep {
                        kept.push((idx, p));
                    } else {
                        break;
                    }
                }
                let total: f64 = kept.iter().map(|(_, p)| *p).sum();
                if total <= 0.0 {
                    order[0] as u32
                } else {
                    let draw = self.rng.gen::<f64>() * total;
                    let mut acc = 0.0f64;
                    let mut chosen = kept[0].0;
                    for (idx, p) in &kept {
                        acc += *p;
                        if draw < acc {
                            chosen = *idx;
                            break;
                        }
                        chosen = *idx;
                    }
                    chosen as u32
                }
            } else {
                let total: f64 = probs.iter().map(|&p| p as f64).sum();
                let draw = self.rng.gen::<f64>() * total;
                let mut acc = 0.0f64;
                let mut chosen = probs.len() - 1;
                for (i, &p) in probs.iter().enumerate() {
                    acc += p as f64;
                    if draw < acc {
                        chosen = i;
                        break;
                    }
                }
                chosen as u32
            }
        };

        let outcome = match trace_opt {
            Some(tl) => Some(Self::build_trace(
                &tl,
                token_id,
                self.params.trace_top_k.max(1),
            )),
            None => None,
        };
        Ok((token_id, outcome))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temp: f32, top_p: f32, seed: Option<u64>) -> SamplingParams {
        SamplingParams {
            max_tokens: 8,
            temperature: temp,
            top_p,
            repeat_penalty: 1.0,
            seed,
            trace_top_k: 5,
        }
    }

    #[test]
    fn greedy_temperature_zero_is_deterministic_argmax() {
        let logits = [0.1f32, 2.5, -1.0, 2.4, 0.0];
        for _ in 0..3 {
            let mut s = Sampler::new(params(0.0, 0.9, None));
            let (tok, trace) = s.sample(&logits, &[], true).unwrap();
            assert_eq!(tok, 1);
            let tr = trace.unwrap();
            assert!((tr.prob - 0.5).abs() < 0.1);
            assert_eq!(tr.top_k[0].token_id, 1);
            assert!(tr.top_k[0].prob >= tr.top_k[1].prob);
            assert!(tr.entropy > 0.0);
        }
    }

    #[test]
    fn repeat_penalty_matches_reference_sign_rules() {
        let mut logits = [4.0f32, -4.0, 1.0, 2.0];
        Sampler::apply_repeat_penalty(&mut logits, &[0, 1, 1, 99], 2.0);
        assert_eq!(logits, [2.0, -8.0, 1.0, 2.0]);
        // penalty 1.0 no toca nada
        let mut logits2 = [4.0f32, -4.0];
        Sampler::apply_repeat_penalty(&mut logits2, &[0, 1], 1.0);
        assert_eq!(logits2, [4.0, -4.0]);
    }

    #[test]
    fn top_p_never_samples_outside_kept_nucleus() {
        // Distribucion muy dominada por el token 2: con top_p=0.5 solo el 2 es elegible.
        let logits = [-5.0f32, -5.0, 10.0, -5.0];
        for seed in 0..50u64 {
            let mut s = Sampler::new(params(1.0, 0.5, Some(seed)));
            let (tok, _) = s.sample(&logits, &[], false).unwrap();
            assert_eq!(tok, 2, "seed {seed}");
        }
    }

    #[test]
    fn fixed_seed_is_reproducible_and_distribution_covers_candidates() {
        let logits = [1.0f32, 1.2, 0.8, 0.5, 0.3];
        let mut a = Sampler::new(params(1.0, 0.95, Some(1234)));
        let mut b = Sampler::new(params(1.0, 0.95, Some(1234)));
        let seq_a: Vec<u32> = (0..20)
            .map(|_| a.sample(&logits, &[], false).unwrap().0)
            .collect();
        let seq_b: Vec<u32> = (0..20)
            .map(|_| b.sample(&logits, &[], false).unwrap().0)
            .collect();
        assert_eq!(seq_a, seq_b);
        let mut seen = [false; 5];
        for t in seq_a {
            seen[t as usize] = true;
        }
        assert!(seen.iter().filter(|&&v| v).count() >= 3);
    }

    #[test]
    fn trace_probabilities_are_normalized_and_sorted() {
        let logits = [0.0f32, 1.0, 2.0, 3.0];
        let mut s = Sampler::new(params(0.5, 0.9, Some(7)));
        let (tok, trace) = s.sample(&logits, &[], true).unwrap();
        let tr = trace.unwrap();
        assert_eq!(tr.token_id, tok);
        let sum: f64 = tr.top_k.iter().map(|c| c.prob).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        for w in tr.top_k.windows(2) {
            assert!(w[0].prob >= w[1].prob);
        }
        assert_eq!(tr.top_k[0].token_id, 3);
    }
}
