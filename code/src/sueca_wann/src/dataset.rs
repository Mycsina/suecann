// ===========================================================================
// Stage B expert dataset loader (2026-06-19 resolver/action-space overhaul)
// ===========================================================================
//
// Loads the card-match dataset produced by `dataset_gen`: beliefs + a teacher-
// best-cards bitmask + the compact `PhiCtx` needed to resolve the WANN's 6
// knobs to a card. Phase-0 fitness is `1` iff the resolver's card is in the
// mask. The old 3-intent soft-label format is no longer supported — regenerate.

use crate::genome::INPUT_COUNT;
use npyz::NpyFile;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use sueca_solver::constants::PHI_FEATURE_COUNT;
use sueca_solver::heuristic::{compute_phi, PhiCtx};
use zip::ZipArchive;

/// The dataset version this loader accepts. v4 is the 43-input tactical-interaction layout.
const EXPECTED_VERSION: u32 = 4;

pub struct ExpertDataset {
    /// Flat belief states, shape (N, INPUT_COUNT) as f64.
    pub states: Vec<f64>,
    pub num_states: usize,
    /// Teacher-best-cards bitmask per state (ties within one stderr).
    pub best_cards: Vec<u64>,
    /// Per-card teacher EV/stderr arrays, shape (N, 40), NaN for illegal cards.
    pub card_evs: Vec<f32>,
    pub card_stderr: Vec<f32>,
    /// Optional distillation target knobs, shape (N, OUTPUT_COUNT). Present only
    /// in derived diagnostic datasets used with `phase0_objective = "knob_distill"`.
    pub target_knobs: Option<Vec<f32>>,
    // PhiCtx flat arrays (compact context for on-the-fly φ resolution).
    pub ctx_trump: Vec<u8>,
    pub ctx_hand: Vec<u64>,
    pub ctx_trick: Vec<u8>, // len N*4
    pub ctx_trick_len: Vec<u8>,
}

impl ExpertDataset {
    /// Reconstruct the `PhiCtx` for state `i` (used by the Phase-0 fitness kernel).
    #[inline]
    pub fn ctx(&self, i: usize) -> PhiCtx {
        let base = i * 4;
        PhiCtx {
            trump: self.ctx_trump[i],
            hand: self.ctx_hand[i],
            trick_cards: [
                self.ctx_trick[base],
                self.ctx_trick[base + 1],
                self.ctx_trick[base + 2],
                self.ctx_trick[base + 3],
            ],
            trick_len: self.ctx_trick_len[i],
        }
    }

    /// Split indices into lead / follow by the `AmILeading` belief flag
    /// (index `BeliefFeature::AmILeading` = 5). Each brain trains only on its
    /// split, exactly as in the prior pipeline.
    pub fn split_lead_follow(&self) -> (Vec<usize>, Vec<usize>) {
        use crate::constants::BeliefFeature;
        let lead = BeliefFeature::AmILeading as usize;
        let mut li = Vec::new();
        let mut fi = Vec::new();
        for i in 0..self.num_states {
            let is_lead = (self.states[i * INPUT_COUNT + lead] - 1.0).abs() < 1e-9;
            if is_lead {
                li.push(i);
            } else {
                fi.push(i);
            }
        }
        (li, fi)
    }

    #[inline]
    pub fn phase0_score(&self, idx: usize, card: u8, regret_weight: f64, regret_scale: f64) -> f64 {
        let hit = if (self.best_cards[idx] >> card) & 1 == 1 { 1.0 } else { 0.0 };
        let weight = regret_weight.clamp(0.0, 1.0);
        if weight == 0.0 || regret_scale <= 0.0 {
            return hit;
        }

        let base = idx * 40;
        let chosen_ev = self.card_evs[base + card as usize] as f64;
        if !chosen_ev.is_finite() {
            return hit * (1.0 - weight);
        }
        let best_ev = self.card_evs[base..base + 40]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let regret = (best_ev - chosen_ev).max(0.0);
        let regret_score = 1.0 - (regret / regret_scale).clamp(0.0, 1.0);
        (1.0 - weight) * hit + weight * regret_score
    }

    #[inline]
    fn phi_utility(knobs: &[f64; PHI_FEATURE_COUNT], card: u8, ctx: &PhiCtx) -> f64 {
        let phi = compute_phi(card, ctx);
        let mut utility = 0.0;
        for k in 0..PHI_FEATURE_COUNT {
            utility += knobs[k] * phi[k];
        }
        utility
    }

    /// Decision-aware Phase-0 score. Rewards WANN knobs that separate teacher-best
    /// legal cards from non-best legal cards by at least `margin`; violations are
    /// weighted by teacher EV regret so costly wrong cards matter most.
    pub fn phase0_decision_margin_score(
        &self,
        idx: usize,
        knobs: &[f64; PHI_FEATURE_COUNT],
        ctx: &PhiCtx,
        regret_scale: f64,
        margin: f64,
    ) -> f64 {
        let legal = ctx.legal();
        let target = legal & self.best_cards[idx];
        if target == 0 {
            let card = sueca_solver::heuristic::resolve_card_phi_utility_ctx(knobs, ctx);
            return self.phase0_score(idx, card, 0.0, regret_scale);
        }

        let mut best_target_utility = f64::NEG_INFINITY;
        let mut bits = target;
        while bits != 0 {
            let card = bits.trailing_zeros() as u8;
            bits &= bits - 1;
            best_target_utility = best_target_utility.max(Self::phi_utility(knobs, card, ctx));
        }

        let base = idx * 40;
        let best_ev = self.card_evs[base..base + 40]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max) as f64;

        let required_margin = margin.max(1.0e-9);
        let mut weighted_loss = 0.0;
        let mut total_weight = 0.0;
        let mut non_target = legal & !target;
        while non_target != 0 {
            let card = non_target.trailing_zeros() as u8;
            non_target &= non_target - 1;

            let utility = Self::phi_utility(knobs, card, ctx);
            let violation = (required_margin + utility - best_target_utility).max(0.0);
            if violation == 0.0 {
                continue;
            }

            let ev = self.card_evs[base + card as usize] as f64;
            let severity = if ev.is_finite() && best_ev.is_finite() && regret_scale > 0.0 {
                ((best_ev - ev).max(0.0) / regret_scale).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // Keep near-ties relevant while still emphasizing high-regret mistakes.
            let weight = 0.25 + 0.75 * severity;
            weighted_loss += weight * (violation / required_margin).clamp(0.0, 1.0);
            total_weight += weight;
        }

        if total_weight == 0.0 {
            1.0
        } else {
            1.0 - (weighted_loss / total_weight).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn target_knobs_at(&self, idx: usize) -> Option<&[f32]> {
        self.target_knobs.as_ref().map(|v| {
            let base = idx * sueca_solver::constants::OUTPUT_COUNT;
            &v[base..base + sueca_solver::constants::OUTPUT_COUNT]
        })
    }
}

// Number of φ knobs the WANN emits — referenced here so a stale dataset that
// pre-dates the 6-knob layout is caught by the version gate rather than
// silently mis-shaped.
#[allow(dead_code)]
const _PHI_KNOB_COUNT: usize = PHI_FEATURE_COUNT;

pub fn load_expert_dataset<P: AsRef<Path>>(
    path: P,
) -> Result<ExpertDataset, Box<dyn std::error::Error>> {
    let path_display = path.as_ref().display().to_string();

    if !path.as_ref().exists() {
        // Mock dataset so training plumbing still compiles/runs without a real file.
        eprintln!(
            "  >>> Dataset file {} not found, using mock (empty) dataset",
            path_display
        );
        return Ok(empty_mock());
    }

    let file = File::open(&path_display)?;
    let reader = BufReader::new(file);
    let mut archive = ZipArchive::new(reader)?;

    // Version gate — reject stale datasets from the old intent format.
    let version: u32 = {
        let mut vf = archive.by_name("version.npy")?;
        let v: Vec<u32> = NpyFile::new(&mut vf)?.into_vec()?;
        v.into_iter().next().unwrap_or(0)
    };
    if version != EXPECTED_VERSION {
        return Err(format!(
            "Dataset '{}' is version {}, but this build expects version {} (Stage B \
             card-match format). Regenerate with: cargo run --release -- generate-dataset",
            path_display, version, EXPECTED_VERSION
        )
        .into());
    }

    let states: Vec<f64> = {
        let mut sf = archive.by_name("states.npy")?;
        let v: Vec<f32> = NpyFile::new(&mut sf)?.into_vec()?;
        v.into_iter().map(|x| x as f64).collect()
    };
    let best_cards: Vec<u64> = {
        let mut bf = archive.by_name("best_cards.npy")?;
        NpyFile::new(&mut bf)?.into_vec()?
    };
    let ctx_trump: Vec<u8> = {
        let mut tf = archive.by_name("ctx_trump.npy")?;
        NpyFile::new(&mut tf)?.into_vec()?
    };
    let ctx_hand: Vec<u64> = {
        let mut hf = archive.by_name("ctx_hand.npy")?;
        NpyFile::new(&mut hf)?.into_vec()?
    };
    let ctx_trick: Vec<u8> = {
        let mut xf = archive.by_name("ctx_trick.npy")?;
        NpyFile::new(&mut xf)?.into_vec()?
    };
    let ctx_trick_len: Vec<u8> = {
        let mut lf = archive.by_name("ctx_trick_len.npy")?;
        NpyFile::new(&mut lf)?.into_vec()?
    };

    let num_states = best_cards.len();
    let card_evs: Vec<f32> = {
        let mut ef = archive.by_name("card_evs.npy")?;
        NpyFile::new(&mut ef)?.into_vec()?
    };
    let card_stderr: Vec<f32> = {
        let mut sf = archive.by_name("card_stderr.npy")?;
        NpyFile::new(&mut sf)?.into_vec()?
    };
    let target_knobs: Option<Vec<f32>> = match archive.by_name("target_knobs.npy") {
        Ok(mut kf) => Some(NpyFile::new(&mut kf)?.into_vec()?),
        Err(_) => None,
    };
    let file_input_count = states.len() / num_states;
    if file_input_count != INPUT_COUNT {
        return Err(format!(
            "Dataset '{}' has {} features per state, but code expects {}. \
             Regenerate the dataset with: cargo run --release -- generate-dataset",
            path_display, file_input_count, INPUT_COUNT
        )
        .into());
    }
    assert_eq!(ctx_trick.len(), num_states * 4, "ctx_trick length mismatch");
    assert_eq!(ctx_hand.len(), num_states, "ctx_hand length mismatch");
    assert_eq!(card_evs.len(), num_states * 40, "card_evs length mismatch");
    assert_eq!(card_stderr.len(), num_states * 40, "card_stderr length mismatch");
    if let Some(ref knobs) = target_knobs {
        assert_eq!(knobs.len(), num_states * sueca_solver::constants::OUTPUT_COUNT, "target_knobs length mismatch");
    }

    Ok(ExpertDataset {
        states,
        num_states,
        best_cards,
        card_evs,
        card_stderr,
        target_knobs,
        ctx_trump,
        ctx_hand,
        ctx_trick,
        ctx_trick_len,
    })
}

fn empty_mock() -> ExpertDataset {
    ExpertDataset {
        states: Vec::new(),
        num_states: 0,
        best_cards: Vec::new(),
        card_evs: Vec::new(),
        card_stderr: Vec::new(),
        target_knobs: None,
        ctx_trump: Vec::new(),
        ctx_hand: Vec::new(),
        ctx_trick: Vec::new(),
        ctx_trick_len: Vec::new(),
    }
}
