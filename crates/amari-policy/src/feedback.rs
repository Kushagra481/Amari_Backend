//! Turns tracking quality into a memory mode.

use std::collections::VecDeque;

use amari_core::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct FeedbackConfig {
    /// Updates that form the reference level.
    pub history: usize,
    /// Enter `Guarded` when uncertainty or residual exceeds the reference by this factor.
    pub enter: f64,
    /// Leave only below this smaller factor ...
    pub exit: f64,
    /// ... for this many updates in a row.
    pub patience: usize,
}

impl Default for FeedbackConfig {
    fn default() -> Self {
        Self { history: 10, enter: 1.5, exit: 1.2, patience: 3 }
    }
}

impl FeedbackConfig {
    pub fn validate(&self) -> Result<()> {
        if self.history == 0 || self.exit < 1.0 || self.enter <= self.exit {
            return Err(Error::Invalid { what: "feedback configuration", reason: format!("{self:?}") });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Mode {
    #[default]
    Normal,
    /// Tracking is weakly constrained: tighter certificates, wider retrieval, no archiving near the view.
    Guarded,
}

/// Schmitt trigger on the ratio of current to typical tracking quality.
///
/// Two thresholds and a dwell time keep small fluctuations from flipping the mode. The reference is the
/// median of the last updates in either mode, so the trigger reacts to changes. If it stopped moving while
/// guarded, a lasting change of level, such as the higher residual of a compressed map, would lock it.
#[derive(Debug, Clone)]
pub struct Feedback {
    config: FeedbackConfig,
    mode: Mode,
    calm: usize,
    uncertainty: VecDeque<f64>,
    residual: VecDeque<f64>,
}

fn median(values: &VecDeque<f64>) -> Option<f64> {
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

impl Feedback {
    pub fn new(config: FeedbackConfig) -> Self {
        Self { config, mode: Mode::Normal, calm: 0, uncertainty: VecDeque::new(), residual: VecDeque::new() }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// `uncertainty` is the largest directional pose standard deviation, `residual` the median
    /// photometric error of the newest view.
    pub fn update(&mut self, uncertainty: f64, residual: f64) -> Mode {
        let ratio = |value: f64, history: &VecDeque<f64>| match median(history) {
            Some(m) if m > 0.0 && value.is_finite() => value / m,
            Some(_) if !value.is_finite() => f64::INFINITY,
            _ => 1.0,
        };
        // A median of one or two values is no reference.
        let ready = self.uncertainty.len() >= self.config.patience;
        let worst =
            if ready { ratio(uncertainty, &self.uncertainty).max(ratio(residual, &self.residual)) } else { 1.0 };
        match self.mode {
            Mode::Normal if worst > self.config.enter => {
                self.mode = Mode::Guarded;
                self.calm = 0;
            }
            Mode::Guarded if worst < self.config.exit => {
                self.calm += 1;
                if self.calm >= self.config.patience {
                    self.mode = Mode::Normal;
                }
            }
            Mode::Guarded => self.calm = 0,
            Mode::Normal => {}
        }
        if uncertainty.is_finite() && residual.is_finite() {
            for (history, value) in [(&mut self.uncertainty, uncertainty), (&mut self.residual, residual)] {
                history.push_back(value);
                if history.len() > self.config.history {
                    history.pop_front();
                }
            }
        }
        self.mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settled() -> Feedback {
        let mut f = Feedback::new(FeedbackConfig::default());
        for _ in 0..10 {
            f.update(1.0, 0.02);
        }
        f
    }

    #[test]
    fn enters_on_either_signal() {
        assert_eq!(settled().update(1.6, 0.02), Mode::Guarded);
        assert_eq!(settled().update(1.0, 0.04), Mode::Guarded);
        assert_eq!(settled().update(1.4, 0.025), Mode::Normal);
        assert_eq!(settled().update(f64::INFINITY, 0.02), Mode::Guarded);
    }

    #[test]
    fn noise_around_the_entry_threshold_does_not_chatter() {
        let mut f = settled();
        let mut switches = 0;
        let mut last = f.mode();
        for i in 0..40 {
            let mode = f.update(if i % 2 == 0 { 1.55 } else { 1.45 }, 0.02);
            switches += usize::from(mode != last);
            last = mode;
        }
        // In when the level rises, out once the higher level is the norm, and nothing in between.
        assert_eq!((switches, last), (2, Mode::Normal));
    }

    #[test]
    fn leaves_only_after_sustained_recovery() {
        let mut f = settled();
        f.update(2.0, 0.02);
        for value in [1.0, 1.0, 1.3, 1.0, 1.0] {
            assert_eq!(f.update(value, 0.02), Mode::Guarded);
        }
        assert_eq!(f.update(1.0, 0.02), Mode::Normal);
    }

    #[test]
    fn a_lasting_change_of_level_becomes_the_new_normal() {
        let mut f = settled();
        let modes: Vec<Mode> = (0..15).map(|_| f.update(1.0, 0.04)).collect();
        assert_eq!(modes[0], Mode::Guarded);
        assert_eq!(modes[4], Mode::Guarded);
        assert_eq!(modes[14], Mode::Normal);
        // And it can trigger again from there.
        assert_eq!(f.update(1.0, 0.08), Mode::Guarded);
    }
}
