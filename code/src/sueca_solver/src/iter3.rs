use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use crate::engine::GameState;
use crate::neural::{
    NeuralNet, PlayHistory, STATE_DIM, canonical_card, canonical_mask, engine_card, engine_suit,
    rel_seat,
};
use crate::pimc::{ExactWorldSampler, PimcMoveStats, net_match_points, world_seed};
use crate::simulator::{SuecaSimulatorGame, trick_winner_seat};

const DECK_MASK: u64 = (1 << 40) - 1;
const CRITIC_DIM: usize = 179;
const ROLLOUT_MAGIC: &[u8; 8] = b"SUECARL1";
const CRITIC_MAGIC: &[u8; 8] = b"SUECACR1";
const VERSION: [u8; 4] = 1u32.to_le_bytes();

fn card_ids(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        let card = mask.trailing_zeros();
        if mask == 0 {
            return None;
        }
        mask &= mask - 1;
        Some(card as u8)
    })
}

fn mark_cards(features: &mut [f32], mask: u64) {
    for card in card_ids(mask) {
        features[card as usize] = 1.0;
    }
}

fn team_scores(game: &SuecaSimulatorGame, seat: u8) -> (u8, u8) {
    let (even, odd) = (game.state.team_02_score, game.state.team_13_score);
    if seat & 1 == 0 {
        (even, odd)
    } else {
        (odd, even)
    }
}

/// Encode the public decision state using the same feature layout as NeuralObservation.
/// `played_canon` includes all cards already played, including the current trick.
pub fn state_features_from_game(game: &SuecaSimulatorGame, played_canon: u64) -> [f32; STATE_DIM] {
    let legal = canonical_mask(game.state.legal_moves(), game.state.trump);
    rollout_features(game, played_canon, legal)
}

fn rollout_features(
    game: &SuecaSimulatorGame,
    played_canon: u64,
    legal_canon: u64,
) -> [f32; STATE_DIM] {
    let state = &game.state;
    let (ego, trump) = (state.current_player, state.trump);
    let ego_hand = canonical_mask(state.hands[ego as usize], trump);
    let mut features = [0.0; STATE_DIM];
    mark_cards(&mut features[0..40], ego_hand);
    mark_cards(&mut features[40..80], played_canon);
    mark_cards(&mut features[80..120], legal_canon);
    for &card in &game.current_trick[..game.current_trick_len] {
        features[120 + canonical_card(card, trump) as usize] = 1.0;
    }
    features[160 + game.current_trick_len] = 1.0;
    let winner_rel = trick_winner_seat(game).map_or(4, |seat| rel_seat(seat, ego));
    features[164 + winner_rel as usize] = 1.0;
    for relative in 1..4 {
        let seat = (ego + 4 - relative) & 3;
        let voids = game.voids[seat as usize];
        for suit in 0..4 {
            features[169 + (relative as usize - 1) * 4 + suit as usize] =
                f32::from((voids >> engine_suit(suit, trump)) & 1);
        }
    }

    let (own, opp) = team_scores(game, ego);
    let (own, opp) = (f32::from(own), f32::from(opp));
    let unseen = DECK_MASK & !ego_hand & !played_canon;
    features[181..].copy_from_slice(&[
        f32::from(state.trick_number) / 9.0,
        f32::from(game.trick_points) / 44.0,
        own / 120.0,
        opp / 120.0,
        (own - opp) / 120.0,
        (ego_hand & 0x3FF).count_ones() as f32 / 10.0,
        (unseen & 0x3FF).count_ones() as f32 / 10.0,
    ]);
    features
}

/// Encode all four hands at a non-terminal trick boundary, relative to the leader.
pub fn encode_critic_features(game: &SuecaSimulatorGame) -> [f32; CRITIC_DIM] {
    let state = &game.state;
    assert!(game.current_trick_len == 0 && !state.is_terminal());
    let (leader, trump) = (state.current_player, state.trump);
    let mut features = [0.0; CRITIC_DIM];
    for relative in 0..4 {
        let seat = ((leader + 4 - relative) & 3) as usize;
        let hand_start = relative as usize * 40;
        mark_cards(
            &mut features[hand_start..hand_start + 40],
            canonical_mask(state.hands[seat], trump),
        );
        for suit in 0..4 {
            features[160 + relative as usize * 4 + suit as usize] =
                f32::from((game.voids[seat] >> engine_suit(suit, trump)) & 1);
        }
    }
    let (own, opp) = team_scores(game, leader);
    features[176] = f32::from(own) / 120.0;
    features[177] = f32::from(opp) / 120.0;
    features[178] = f32::from(state.trick_number) / 10.0;
    features
}

struct Mlp<const IN: usize, const HIDDEN: usize, const OUT: usize> {
    weights: Vec<f32>,
}

impl<const IN: usize, const HIDDEN: usize, const OUT: usize> Mlp<IN, HIDDEN, OUT> {
    const FIRST_END: usize = (IN + 1) * HIDDEN;
    const SECOND_END: usize = Self::FIRST_END + (HIDDEN + 1) * HIDDEN;
    const WEIGHT_COUNT: usize = Self::SECOND_END + (HIDDEN + 1) * OUT;

    fn zeros() -> Self {
        Self {
            weights: vec![0.0; Self::WEIGHT_COUNT],
        }
    }

    fn load(path: &Path, magic: &[u8; 8]) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut header = [0; 12];
        file.read_exact(&mut header)?;
        if header[..8] != magic[..] || header[8..] != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Iteration 3 model header",
            ));
        }
        let mut bytes = vec![0; Self::WEIGHT_COUNT * 4];
        file.read_exact(&mut bytes)?;
        if file.read(&mut [0])? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing Iteration 3 model data",
            ));
        }
        let weights = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        Ok(Self { weights })
    }

    fn save(&self, path: &Path, magic: &[u8; 8]) -> io::Result<()> {
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(magic)?;
        file.write_all(&VERSION)?;
        for weight in &self.weights {
            file.write_all(&weight.to_le_bytes())?;
        }
        file.flush()
    }

    fn forward(&self, input: &[f32; IN]) -> [f32; OUT] {
        let first =
            linear::<IN, HIDDEN>(input, &self.weights[..Self::FIRST_END]).map(|x| x.max(0.0));
        let second =
            linear::<HIDDEN, HIDDEN>(&first, &self.weights[Self::FIRST_END..Self::SECOND_END])
                .map(|x| x.max(0.0));
        linear(&second, &self.weights[Self::SECOND_END..])
    }
}

fn linear<const IN: usize, const OUT: usize>(input: &[f32; IN], weights: &[f32]) -> [f32; OUT] {
    let (matrix, bias) = weights.split_at(IN * OUT);
    let rows = matrix.as_chunks::<IN>().0;
    let (input_chunks, input_tail) = input.as_chunks::<8>();
    std::array::from_fn(|row| {
        let (row_chunks, row_tail) = rows[row].as_chunks::<8>();
        let mut partial = [0.0; 8];
        for (x, w) in input_chunks.iter().zip(row_chunks) {
            for lane in 0..8 {
                partial[lane] += x[lane] * w[lane];
            }
        }
        let tail = input_tail
            .iter()
            .zip(row_tail)
            .map(|(x, w)| x * w)
            .sum::<f32>();
        partial.iter().sum::<f32>() + tail + bias[row]
    })
}

pub struct FastRolloutNet(Mlp<STATE_DIM, 64, 40>);

impl FastRolloutNet {
    pub fn new_zeros() -> Self {
        Self(Mlp::zeros())
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Mlp::load(path.as_ref(), ROLLOUT_MAGIC).map(Self)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.0.save(path.as_ref(), ROLLOUT_MAGIC)
    }

    pub fn forward_state(&self, state: &[f32; STATE_DIM]) -> [f32; 40] {
        self.0.forward(state)
    }

    /// Pick the highest-scoring legal card, breaking ties by lower canonical card ID
    /// as in the recurrent policy, so rotating suits with trump preserves the choice.
    pub fn select_card(&self, game: &SuecaSimulatorGame, played_canon: u64) -> u8 {
        self.select_legal_card(game, played_canon, game.state.legal_moves())
    }

    fn select_legal_card(&self, game: &SuecaSimulatorGame, played_canon: u64, legal: u64) -> u8 {
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let trump = game.state.trump;
        let legal = canonical_mask(legal, trump);
        let logits = self.forward_state(&rollout_features(game, played_canon, legal));
        let canon = card_ids(legal)
            .max_by(|&a, &b| {
                logits[a as usize]
                    .total_cmp(&logits[b as usize])
                    .then_with(|| b.cmp(&a))
            })
            .expect("fast rollout requires a legal card");
        engine_card(canon, trump)
    }
}

pub struct PerfectCriticNet(Mlp<CRITIC_DIM, 128, 5>);

/// Predictions from the trick leader's team perspective.
#[derive(Clone, Copy, Debug)]
pub struct CriticOutput {
    pub win_prob: f32,
    pub tie_prob: f32,
    pub loss_prob: f32,
    pub points_ev: f32,
    pub match_points_ev: f32,
}

impl PerfectCriticNet {
    pub fn new_zeros() -> Self {
        Self(Mlp::zeros())
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Mlp::load(path.as_ref(), CRITIC_MAGIC).map(Self)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.0.save(path.as_ref(), CRITIC_MAGIC)
    }

    pub fn forward_features(&self, features: &[f32; CRITIC_DIM]) -> [f32; 5] {
        self.0.forward(features)
    }

    pub fn evaluate(&self, game: &SuecaSimulatorGame) -> CriticOutput {
        let [win, tie, loss, points, match_points] =
            self.forward_features(&encode_critic_features(game));
        let max = win.max(tie).max(loss);
        let [win, tie, loss] = [win, tie, loss].map(|x| (x - max).exp());
        let total = win + tie + loss;
        let (own, opp) = team_scores(game, game.state.current_player);
        let remaining_points = 120.0 - f32::from(own) - f32::from(opp);
        assert!(remaining_points >= 0.0);
        let fraction = 1.0 / (1.0 + (-points).exp());
        CriticOutput {
            win_prob: win / total,
            tie_prob: tie / total,
            loss_prob: loss / total,
            points_ev: f32::from(own) + fraction * remaining_points,
            match_points_ev: 4.0 * match_points.tanh(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Iter3SearchDiag {
    /// Effective sample size of the original draws, as in belief PIMC.
    pub ess: f64,
    /// Largest normalized weight after combining repeat draws of the same deal.
    pub max_weight: f64,
    pub unique_worlds: usize,
    /// Number of feasible deals in the public information set.
    pub total_worlds: u128,
    pub rollout_calls: u64,
    pub critic_calls: u64,
}

type WeightedWorld = ([u64; 4], f64);

fn sample_weighted_worlds(
    belief_net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> (Vec<WeightedWorld>, Iter3SearchDiag) {
    let output = belief_net.forward(game, history);
    let (ego, trump) = (game.state.current_player, game.state.trump);
    let my_hand = game.state.hands[ego as usize];
    let played = history.cards[..history.len]
        .iter()
        .fold(0, |mask, &card| mask | (1 << card));
    let unknown_mask = DECK_MASK & !my_hand & !played;
    let mut unknown = [0; 40];
    for (slot, card) in unknown.iter_mut().zip(card_ids(unknown_mask)) {
        *slot = card;
    }
    let unknown = &unknown[..unknown_mask.count_ones() as usize];
    let Some(sampler) = ExactWorldSampler::new(
        ego,
        my_hand,
        unknown,
        game.voids,
        history.remaining_hand_sizes().map(usize::from),
    ) else {
        return (Vec::new(), Iter3SearchDiag::default());
    };

    // Match neural.rs's belief PIMC with oversample = 1, including the order of the sums.
    let mut log_probs = [[0.0; 4]; 40];
    for &card in unknown {
        let probs = output.belief_probs[canonical_card(card, trump) as usize];
        for seat in 0..4 {
            let relative = rel_seat(seat, ego);
            if relative != 0 {
                log_probs[card as usize][seat as usize] =
                    f64::from(probs[relative as usize - 1].max(1e-4)).ln();
            }
        }
    }
    let mut candidates = Vec::with_capacity(n_worlds);
    let mut max_ll = f64::NEG_INFINITY;
    for index in 0..n_worlds {
        let hands = sampler.sample(&mut world_seed(seed, index));
        let log_likelihood = unknown
            .iter()
            .map(|&card| {
                let owner = hands
                    .iter()
                    .position(|hand| hand & (1 << card) != 0)
                    .expect("sampled world assigns every unseen card");
                log_probs[card as usize][owner]
            })
            .sum::<f64>();
        max_ll = max_ll.max(log_likelihood);
        candidates.push((hands, log_likelihood));
    }

    let mut sum_w = 0.0;
    let mut sum_w_sq = 0.0;
    for (_, weight) in &mut candidates {
        *weight = (beta * (*weight - max_ll)).exp();
        sum_w += *weight;
        sum_w_sq += *weight * *weight;
    }
    let mut positions = HashMap::new();
    let mut worlds: Vec<WeightedWorld> = Vec::new();
    for (hands, weight) in candidates {
        let new_index = worlds.len();
        let index = *positions.entry(hands).or_insert(new_index);
        if index == new_index {
            worlds.push((hands, 0.0));
        }
        worlds[index].1 += weight / sum_w;
    }

    let diag = Iter3SearchDiag {
        ess: sum_w * sum_w / sum_w_sq,
        max_weight: worlds.iter().map(|&(_, w)| w).fold(0.0, f64::max),
        unique_worlds: worlds.len(),
        total_worlds: u128::from(sampler.total_worlds()),
        ..Iter3SearchDiag::default()
    };
    (worlds, diag)
}

#[derive(Clone, Copy, Default)]
struct MoveStats {
    worlds: u32,
    weight: f64,
    weight_sq: f64,
    mean: f64,
    m2: f64,
    wins: f64,
    ties: f64,
    match_points: f64,
}

impl MoveStats {
    fn add(&mut self, points: f64, win: f64, tie: f64, match_points: f64, weight: f64) {
        self.worlds += 1;
        if weight == 0.0 {
            return;
        }
        self.weight += weight;
        self.weight_sq += weight * weight;
        let delta = points - self.mean;
        self.mean += (weight * delta) / self.weight;
        self.m2 += weight * delta * (points - self.mean);
        self.wins += weight * win;
        self.ties += weight * tie;
        self.match_points += weight * match_points;
    }

    fn finish(self, card: u8) -> PimcMoveStats {
        let normalizer = if self.weight == 0.0 { 1.0 } else { self.weight };
        let dof = self.weight - self.weight_sq / normalizer;
        let points_se = if dof > 0.0 {
            // Weighted variance and effective sample size over distinct evaluated deals.
            ((self.m2.max(0.0) / dof) * (self.weight_sq / (self.weight * self.weight))).sqrt()
        } else {
            0.0
        };
        PimcMoveStats {
            card,
            worlds: self.worlds,
            points_ev: self.mean,
            points_se,
            strict_win_prob: self.wins / normalizer,
            tie_prob: self.ties / normalizer,
            match_points_ev: self.match_points / normalizer,
        }
    }
}

/// Evaluate each distinct sampled deal by rolling out to the end of the current
/// trick, then using the critic. The last three tricks are played to completion.
#[allow(clippy::too_many_arguments)]
pub fn solve_critic_depth1_pimc_serial_with_diag(
    belief_net: &NeuralNet,
    rollout_net: &FastRolloutNet,
    critic_net: &PerfectCriticNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> (Vec<PimcMoveStats>, Iter3SearchDiag) {
    solve_iter3(
        belief_net,
        rollout_net,
        Some(critic_net),
        game,
        history,
        n_worlds,
        seed,
        beta,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_critic_depth1_pimc_serial(
    belief_net: &NeuralNet,
    rollout_net: &FastRolloutNet,
    critic_net: &PerfectCriticNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> Vec<PimcMoveStats> {
    solve_critic_depth1_pimc_serial_with_diag(
        belief_net,
        rollout_net,
        critic_net,
        game,
        history,
        n_worlds,
        seed,
        beta,
    )
    .0
}

/// Evaluate each distinct sampled deal by rolling all branches to terminal scores.
pub fn solve_fast_rollout_pimc_serial_with_diag(
    belief_net: &NeuralNet,
    rollout_net: &FastRolloutNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> (Vec<PimcMoveStats>, Iter3SearchDiag) {
    solve_iter3(
        belief_net,
        rollout_net,
        None,
        game,
        history,
        n_worlds,
        seed,
        beta,
    )
}

pub fn solve_fast_rollout_pimc_serial(
    belief_net: &NeuralNet,
    rollout_net: &FastRolloutNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> Vec<PimcMoveStats> {
    solve_fast_rollout_pimc_serial_with_diag(
        belief_net,
        rollout_net,
        game,
        history,
        n_worlds,
        seed,
        beta,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn solve_iter3(
    belief_net: &NeuralNet,
    rollout_net: &FastRolloutNet,
    critic_net: Option<&PerfectCriticNet>,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
) -> (Vec<PimcMoveStats>, Iter3SearchDiag) {
    assert!(beta.is_finite() && beta >= 0.0);
    assert!(u32::try_from(n_worlds).is_ok(), "world count exceeds u32");
    let legal = game.state.legal_moves();
    let mut stats = [MoveStats::default(); 40];
    let finish = |stats: &[MoveStats; 40]| {
        card_ids(legal)
            .map(|card| stats[card as usize].finish(card))
            .collect()
    };
    if legal == 0 || n_worlds == 0 {
        return (finish(&stats), Iter3SearchDiag::default());
    }

    let (worlds, mut diag) =
        sample_weighted_worlds(belief_net, game, history, n_worlds, seed, beta);
    let (ego, trump) = (game.state.current_player, game.state.trump);
    let root_played = history.cards[..history.len]
        .iter()
        .fold(0, |mask, &card| mask | (1 << canonical_card(card, trump)));
    let stop_trick = if critic_net.is_some() && game.state.trick_number < 7 {
        game.state.trick_number + 1
    } else {
        10
    };
    let root_hand_hash = GameState::new(game.state.hands, trump, ego).hash;
    for (hands, weight) in worlds {
        let mut world_game = *game;
        world_game.state.hands = hands;
        world_game.state.hash ^= root_hand_hash ^ GameState::new(hands, trump, ego).hash;
        for card in card_ids(legal) {
            let mut rollout = world_game;
            rollout.play_card(card);
            let mut played = root_played | (1 << canonical_card(card, trump));
            while rollout.state.trick_number < stop_trick && !rollout.state.is_terminal() {
                let legal = rollout.state.legal_moves();
                diag.rollout_calls += u64::from(!legal.is_power_of_two());
                let next = rollout_net.select_legal_card(&rollout, played, legal);
                rollout.play_card(next);
                played |= 1 << canonical_card(next, trump);
            }
            let stats = &mut stats[card as usize];
            if rollout.state.is_terminal() {
                let (points, _) = team_scores(&rollout, ego);
                stats.add(
                    f64::from(points),
                    f64::from(points > 60),
                    f64::from(points == 60),
                    f64::from(net_match_points(points)),
                    weight,
                );
            } else {
                let value = critic_net
                    .expect("early rollout stop requires a critic")
                    .evaluate(&rollout);
                diag.critic_calls += 1;
                let (points, win, match_points) = if (rollout.state.current_player ^ ego) & 1 == 0 {
                    (value.points_ev, value.win_prob, value.match_points_ev)
                } else {
                    (
                        120.0 - value.points_ev,
                        value.loss_prob,
                        -value.match_points_ev,
                    )
                };
                stats.add(
                    f64::from(points),
                    f64::from(win),
                    f64::from(value.tie_prob),
                    f64::from(match_points),
                    weight,
                );
            }
        }
    }
    (finish(&stats), diag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::random_deal;
    use crate::heuristic::RolloutPolicy;
    use crate::neural::{HIDDEN_DIM, NeuralObservation, solve_belief_pimc_serial_with_diag};
    use crate::pimc::sample_world;
    use crate::rng::LcgRng;

    fn deal(rng: &mut LcgRng) -> SuecaSimulatorGame {
        let state = random_deal(rng);
        SuecaSimulatorGame::new(state.hands, state.trump, state.current_player)
    }

    fn play(game: &mut SuecaSimulatorGame, history: &mut PlayHistory, card: u8) {
        history.push(card, game.state.current_player);
        game.play_card(card);
    }

    fn random_legal(game: &SuecaSimulatorGame, rng: &mut LcgRng) -> u8 {
        let legal = game.state.legal_moves();
        let index = rng.next_u64() % u64::from(legal.count_ones());
        card_ids(legal).nth(index as usize).unwrap()
    }

    struct TempWeights(std::path::PathBuf);

    impl TempWeights {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("sueca-iter3-{:016x}", rand::random::<u64>())))
        }
    }

    impl Drop for TempWeights {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn fast_rollout_state_features_match_neural_observation_bits() {
        let mut rng = LcgRng::new(0xF347);
        for deal_index in 0..20 {
            let mut game = deal(&mut rng);
            let mut history = PlayHistory::new();
            let mut played = 0;
            for ply in 0..40 {
                let obs = NeuralObservation::encode(&game, &history);
                assert_eq!(
                    state_features_from_game(&game, played).map(f32::to_bits),
                    obs.state_features().map(f32::to_bits),
                    "deal {deal_index}, ply {ply}",
                );
                let card = random_legal(&game, &mut rng);
                played |= 1 << canonical_card(card, game.state.trump);
                play(&mut game, &mut history, card);
            }
            assert!(game.state.is_terminal());
        }
    }

    #[test]
    fn fast_rollout_and_critic_weight_round_trips() {
        fn fill(weights: &mut [f32]) {
            for (index, weight) in weights.iter_mut().enumerate() {
                *weight = f32::from_bits(0xBF00_0000 + index as u32);
            }
            weights[0] = -0.0;
            weights[1] = f32::from_bits(0x7FC0_1234);
        }

        fn check(path: &Path, magic: &[u8; 8], len: usize, original: &[f32], loaded: &[f32]) {
            let bytes = std::fs::read(path).unwrap();
            assert_eq!(bytes.len(), len);
            assert_eq!(&bytes[..8], magic);
            assert_eq!(&bytes[8..12], &[1, 0, 0, 0]);
            for ((word, expected), actual) in bytes[12..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(original)
                .zip(loaded)
            {
                assert_eq!(*word, expected.to_le_bytes());
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }

        let file = TempWeights::new();
        let mut roll = FastRolloutNet::new_zeros();
        fill(&mut roll.0.weights);
        roll.save(&file.0).unwrap();
        let loaded = FastRolloutNet::load(&file.0).unwrap();
        check(
            &file.0,
            b"SUECARL1",
            75_436,
            &roll.0.weights,
            &loaded.0.weights,
        );
        assert!(PerfectCriticNet::load(&file.0).is_err());

        let mut critic = PerfectCriticNet::new_zeros();
        fill(&mut critic.0.weights);
        critic.save(&file.0).unwrap();
        let loaded = PerfectCriticNet::load(&file.0).unwrap();
        check(
            &file.0,
            b"SUECACR1",
            160_800,
            &critic.0.weights,
            &loaded.0.weights,
        );

        // Route an input through particular rows of each layer and exercise both ReLUs.
        fn check_forward<const I: usize, const H: usize, const O: usize>() {
            let mut model = Mlp::<I, H, O>::zeros();
            model.weights[I + 5] = 2.0;
            model.weights[I * H + 1] = 1.0;
            let second = (I + 1) * H;
            model.weights[second + H * 2 + 1] = 3.0;
            model.weights[second + H * H + 2] = -2.0;
            let output = second + (H + 1) * H;
            model.weights[output + H * 3 + 2] = -4.0;
            model.weights[output + H * O + 3] = 5.0;
            let mut input = [0.0; I];
            input[5] = 4.0;
            assert_eq!(model.forward(&input)[3], -95.0);
            input[5] = -4.0;
            assert_eq!(model.forward(&input)[3], 5.0);
            input[5] = 0.0;
            model.weights[second + H * H + 2] = -4.0;
            assert_eq!(model.forward(&input)[3], 5.0);
        }
        check_forward::<188, 64, 40>();
        check_forward::<179, 128, 5>();
    }

    #[test]
    fn critic_features_canonicalization_and_remaining_points_bounds() {
        let mut rng = LcgRng::new(0x179);
        let mut critic = PerfectCriticNet::new_zeros();
        let mut game = deal(&mut rng);
        let shifted_trump = (game.state.trump + 1) & 3;
        let mut rotated = SuecaSimulatorGame::new(
            game.state.hands.map(|hand| canonical_mask(hand, 3)),
            shifted_trump,
            game.state.current_player,
        );
        let mut saw_void = false;
        for trick in 0..10 {
            let features = encode_critic_features(&game);
            assert_eq!(features, encode_critic_features(&rotated));
            assert_eq!(features[178], trick as f32 / 10.0);
            let leader = game.state.current_player;
            for seat in 0..4 {
                let rel = rel_seat(seat, leader) as usize;
                for card in 0..40 {
                    let canon = canonical_card(card, game.state.trump) as usize;
                    assert_eq!(
                        features[rel * 40 + canon],
                        ((game.state.hands[seat as usize] >> card) & 1) as f32
                    );
                }
            }
            saw_void |= features[160..176].contains(&1.0);
            let (own, opp) = team_scores(&game, leader);
            assert_eq!(features[176], f32::from(own) / 120.0);
            assert_eq!(features[177], f32::from(opp) / 120.0);
            for logit in [-1000.0, -0.7, 0.0, 0.7, 1000.0] {
                critic
                    .0
                    .weights
                    .last_chunk_mut::<5>()
                    .unwrap()
                    .copy_from_slice(&[1.0, 3.0, -1.0, logit, logit]);
                let value = critic.evaluate(&game);
                assert!((f32::from(own)..=120.0 - f32::from(opp)).contains(&value.points_ev));
                assert!(
                    (value.win_prob + value.tie_prob + value.loss_prob - 1.0).abs() <= f32::EPSILON
                );
                assert!((-4.0..=4.0).contains(&value.match_points_ev));
            }
            for _ in 0..4 {
                let card = random_legal(&game, &mut rng);
                game.play_card(card);
                rotated.play_card((card + 10) % 40);
            }
        }
        assert!(saw_void);
    }

    #[test]
    fn critic_depth1_team_conversion_preserves_ties_and_negates_match_points() {
        // Seats 3, 2 and 1 play hearts, leaving seat 0 to win with the ace or duck.
        let mut hands = [0; 4];
        hands[0] = (1 << 0) | (1 << 9);
        hands[1] = 1 << 8;
        hands[2] = 1 << 5;
        hands[3] = 1 << 6;
        let used = hands.into_iter().fold(0, |all, hand| all | hand);
        let mut rest = card_ids(DECK_MASK & !used);
        for hand in &mut hands {
            for card in rest.by_ref().take(10 - hand.count_ones() as usize) {
                *hand |= 1 << card;
            }
        }
        let mut game = SuecaSimulatorGame::new(hands, 1, 3);
        let mut history = PlayHistory::new();
        for card in [6, 5, 8] {
            play(&mut game, &mut history, card);
        }

        let mut critic = PerfectCriticNet::new_zeros();
        critic
            .0
            .weights
            .last_chunk_mut::<5>()
            .unwrap()
            .copy_from_slice(&[1.0, -0.2, -1.0, 0.7, 0.8]);
        let (moves, diag) = solve_critic_depth1_pimc_serial_with_diag(
            &NeuralNet::new_zeros(),
            &FastRolloutNet::new_zeros(),
            &critic,
            &game,
            &history,
            8,
            553,
            1.0,
        );
        assert_eq!(diag.critic_calls, (moves.len() * diag.unique_worlds) as u64);
        assert_eq!(diag.rollout_calls, 0);
        for (card, same_team) in [(0, false), (9, true)] {
            let stats = moves.iter().find(|stats| stats.card == card).unwrap();
            let mut boundary = game;
            boundary.play_card(card);
            assert_eq!(boundary.state.current_player & 1 == 0, same_team);
            let value = critic.evaluate(&boundary);
            let (win, points, mp) = if same_team {
                (value.win_prob, value.points_ev, value.match_points_ev)
            } else {
                (
                    value.loss_prob,
                    120.0 - value.points_ev,
                    -value.match_points_ev,
                )
            };
            assert!((stats.strict_win_prob - f64::from(win)).abs() < 1e-12);
            assert!((stats.points_ev - f64::from(points)).abs() < 1e-12);
            assert!((stats.tie_prob - f64::from(value.tie_prob)).abs() < 1e-12);
            assert!((stats.match_points_ev - f64::from(mp)).abs() < 1e-12);
        }
    }

    #[test]
    fn world_sampling_matches_neural_belief_pimc_diagnostics() {
        let (game, history) = {
            let mut rng = LcgRng::new(0x5EED);
            loop {
                let mut game = deal(&mut rng);
                let mut history = PlayHistory::new();
                for _ in 0..32 {
                    let card = random_legal(&game, &mut rng);
                    play(&mut game, &mut history, card);
                }
                if game.state.legal_moves().count_ones() == 2 {
                    break (game, history);
                }
            }
        };

        // Set asymmetric belief biases using the V1 file's four per-card heads and final value head.
        let file = TempWeights::new();
        NeuralNet::new_zeros().save(&file.0).unwrap();
        let mut bytes = std::fs::read(&file.0).unwrap();
        let belief_bias = bytes.len() - ((3 * 40 + 2) * (HIDDEN_DIM + 1) + 120) * 4;
        for index in 0..120 {
            let start = belief_bias + index * 4;
            bytes[start..start + 4].copy_from_slice(&((index % 13) as f32 / 3.0).to_le_bytes());
        }
        std::fs::write(&file.0, bytes).unwrap();
        let belief = NeuralNet::load(&file.0).unwrap();
        let rollout = FastRolloutNet::new_zeros();
        let critic = PerfectCriticNet::new_zeros();
        const DRAWS: usize = 96;
        const SEED: u64 = 0xC4AD;
        for beta in [0.0, 0.85, 2.0] {
            let (_, baseline) = solve_belief_pimc_serial_with_diag(
                &belief,
                &game,
                &history,
                DRAWS,
                SEED,
                beta,
                1,
                RolloutPolicy::HeuristicCurrent,
            );
            let (worlds, diag) =
                sample_weighted_worlds(&belief, &game, &history, DRAWS, SEED, beta);
            assert_eq!(diag.ess.to_bits(), baseline.ess.to_bits());
            assert_eq!(diag.unique_worlds, baseline.unique_worlds);
            assert_eq!(diag.total_worlds, u128::from(baseline.total_worlds));
            assert!(diag.unique_worlds < DRAWS);
            if beta > 0.0 {
                assert!(diag.ess < DRAWS as f64);
            }

            // Recreate the individual reference draws through the public sampling entry point.
            let ego = game.state.current_player;
            let my_hand = game.state.hands[ego as usize];
            let probs = belief.forward(&game, &history).belief_probs;
            let unknown: Vec<_> = (0..40)
                .filter(|card| {
                    my_hand & (1 << card) == 0 && !history.cards[..history.len].contains(card)
                })
                .collect();
            let mut draws = Vec::new();
            for index in 0..DRAWS {
                let mut hands = [0; 4];
                assert!(sample_world(
                    ego,
                    my_hand,
                    &unknown,
                    game.voids,
                    history.remaining_hand_sizes(),
                    &mut hands,
                    &mut world_seed(SEED, index)
                ));
                let ll = unknown
                    .iter()
                    .map(|&card| {
                        let canon = canonical_card(card, game.state.trump) as usize;
                        let owner = (0..4)
                            .find(|&seat| hands[seat as usize] & (1 << card) != 0)
                            .unwrap();
                        let rel = rel_seat(owner, ego) as usize;
                        f64::from(probs[canon][rel - 1].max(1e-4)).ln()
                    })
                    .sum::<f64>();
                draws.push((hands, ll));
            }
            let peak = draws
                .iter()
                .map(|&(_, ll)| ll)
                .fold(f64::NEG_INFINITY, f64::max);
            let weight = |ll: f64| (beta * (ll - peak)).exp();
            let total = draws.iter().map(|&(_, ll)| weight(ll)).sum::<f64>();
            let mut order = Vec::new();
            let mut merged: HashMap<[u64; 4], f64> = HashMap::new();
            for (hands, ll) in draws {
                let sum = merged.entry(hands).or_insert_with(|| {
                    order.push(hands);
                    0.0
                });
                *sum += weight(ll) / total;
            }
            assert_eq!(worlds.len(), order.len());
            for (&(hands, w), expected) in worlds.iter().zip(order) {
                assert_eq!(hands, expected);
                assert_eq!(w.to_bits(), merged[&hands].to_bits());
            }
            assert!((worlds.iter().map(|&(_, w)| w).sum::<f64>() - 1.0).abs() < 1e-12);
            let expected_max = merged.values().copied().fold(0.0, f64::max);
            assert_eq!(diag.max_weight.to_bits(), expected_max.to_bits());

            let (full, full_diag) = solve_fast_rollout_pimc_serial_with_diag(
                &belief, &rollout, &game, &history, DRAWS, SEED, beta,
            );
            let (depth1, depth1_diag) = solve_critic_depth1_pimc_serial_with_diag(
                &belief, &rollout, &critic, &game, &history, DRAWS, SEED, beta,
            );
            assert_eq!(full_diag.critic_calls, 0);
            assert_eq!(depth1_diag.critic_calls, 0);
            assert_eq!(full_diag.rollout_calls, depth1_diag.rollout_calls);
            for (full, depth1) in full.iter().zip(depth1) {
                assert_eq!(full.worlds as usize, diag.unique_worlds);
                assert_eq!(full.card, depth1.card);
                assert_eq!(full.points_ev.to_bits(), depth1.points_ev.to_bits());
                assert_eq!(
                    full.match_points_ev.to_bits(),
                    depth1.match_points_ev.to_bits()
                );
            }
        }
    }

    #[test]
    fn fast_rollout_hidden_hand_invariance() {
        let mut rng = LcgRng::new(0xCA4D);
        let mut net = FastRolloutNet::new_zeros();
        for weight in &mut net.0.weights {
            *weight = ((rng.next_u64() >> 56) as f32 - 128.0) / 1024.0;
        }
        let mut game = deal(&mut rng);
        let mut played = 0;
        let mut saw_forced = false;
        while !game.state.is_terminal() {
            let ego = game.state.current_player as usize;
            let (a, b, c) = ((ego + 1) & 3, (ego + 2) & 3, (ego + 3) & 3);
            let mut permuted = game;
            permuted.state.hands[a] = game.state.hands[b];
            permuted.state.hands[b] = game.state.hands[c];
            permuted.state.hands[c] = game.state.hands[a];
            let selected = net.select_card(&game, played);
            assert_eq!(selected, net.select_card(&permuted, played));

            let legal = game.state.legal_moves();
            assert_ne!(legal & (1 << selected), 0);
            saw_forced |= legal.is_power_of_two();
            let zero_card = FastRolloutNet::new_zeros().select_card(&game, played);
            let lowest_canon = canonical_mask(legal, game.state.trump).trailing_zeros() as u8;
            assert_eq!(canonical_card(zero_card, game.state.trump), lowest_canon);

            played |= 1 << canonical_card(selected, game.state.trump);
            game.play_card(selected);
        }
        assert!(saw_forced);
    }
}
