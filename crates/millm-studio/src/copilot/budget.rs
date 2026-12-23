//! Control de presupuesto por sesion del Copiloto BYOK (tokens y dolares estimados).

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEFAULT_MAX_TOTAL_TOKENS: u64 = 120_000;
pub const DEFAULT_MAX_COST_USD: f64 = 1.00;

#[derive(Debug, Error)]
pub enum BudgetExceededError {
    #[error("Presupuesto de tokens agotado ({used}/{limit} tokens)")]
    TokenLimit { used: u64, limit: u64 },
    #[error("Presupuesto de costo agotado (${used:.4}/${limit:.2} USD)")]
    CostLimit { used: f64, limit: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionBudget {
    pub max_total_tokens: u64,
    pub max_cost_usd: f64,
    pub used_prompt_tokens: u64,
    pub used_completion_tokens: u64,
    pub used_total_tokens: u64,
    pub used_cost_usd: f64,
    pub turns: u32,
}

impl Default for SessionBudget {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_TOTAL_TOKENS, DEFAULT_MAX_COST_USD)
    }
}

impl SessionBudget {
    pub fn new(max_total_tokens: u64, max_cost_usd: f64) -> Self {
        Self {
            max_total_tokens: max_total_tokens.max(1),
            max_cost_usd: if max_cost_usd.is_finite() && max_cost_usd > 0.0 {
                max_cost_usd
            } else {
                DEFAULT_MAX_COST_USD
            },
            used_prompt_tokens: 0,
            used_completion_tokens: 0,
            used_total_tokens: 0,
            used_cost_usd: 0.0,
            turns: 0,
        }
    }

    pub fn check_can_proceed(&self) -> Result<(), BudgetExceededError> {
        if self.used_total_tokens >= self.max_total_tokens {
            return Err(BudgetExceededError::TokenLimit {
                used: self.used_total_tokens,
                limit: self.max_total_tokens,
            });
        }
        if self.used_cost_usd >= self.max_cost_usd {
            return Err(BudgetExceededError::CostLimit {
                used: self.used_cost_usd,
                limit: self.max_cost_usd,
            });
        }
        Ok(())
    }

    pub fn record_usage(&mut self, provider: &str, prompt_tokens: u64, completion_tokens: u64) {
        self.used_prompt_tokens = self.used_prompt_tokens.saturating_add(prompt_tokens);
        self.used_completion_tokens = self
            .used_completion_tokens
            .saturating_add(completion_tokens);
        self.used_total_tokens = self
            .used_prompt_tokens
            .saturating_add(self.used_completion_tokens);
        let delta = estimate_cost_usd(provider, prompt_tokens, completion_tokens);
        self.used_cost_usd = ((self.used_cost_usd + delta) * 1_000_000.0).round() / 1_000_000.0;
        self.turns = self.turns.saturating_add(1);
    }

    pub fn reset(&mut self) {
        self.used_prompt_tokens = 0;
        self.used_completion_tokens = 0;
        self.used_total_tokens = 0;
        self.used_cost_usd = 0.0;
        self.turns = 0;
    }
}

/// Estimacion conservadora de costo por millon de tokens (USD) para corte de seguridad.
pub fn estimate_cost_usd(provider: &str, prompt_tokens: u64, completion_tokens: u64) -> f64 {
    let (in_per_m, out_per_m) = match provider.trim().to_ascii_lowercase().as_str() {
        "ollama" | "local" => (0.0, 0.0),
        "deepseek" => (0.27, 1.10),
        "gemini" => (0.15, 0.60),
        "openrouter" => (0.50, 1.50),
        _ => (0.60, 2.40),
    };
    let in_cost = (prompt_tokens as f64 / 1_000_000.0) * in_per_m;
    let out_cost = (completion_tokens as f64 / 1_000_000.0) * out_per_m;
    in_cost + out_cost
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_tracks_usage_and_blocks_when_exceeded() {
        let mut b = SessionBudget::new(1000, 0.50);
        assert!(b.check_can_proceed().is_ok());
        b.record_usage("openai", 600, 500);
        assert_eq!(b.used_total_tokens, 1100);
        assert!(b.check_can_proceed().is_err());

        let mut b_cost = SessionBudget::new(1_000_000, 0.001);
        b_cost.record_usage("openai", 5000, 5000);
        assert!(b_cost.check_can_proceed().is_err());

        assert_eq!(estimate_cost_usd("ollama", 10_000, 10_000), 0.0);
    }
}
