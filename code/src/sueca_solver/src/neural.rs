use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::engine::GameState;
use crate::heuristic::{RolloutPolicy, select_card_with_policy};
use crate::pimc::{ExactWorldSampler, PimcMoveStats, net_match_points, world_seed};
use crate::simulator::{SuecaSimulatorGame, trick_winner_seat};

pub const STATE_DIM: usize = 188;
pub const MAX_SEQ_LEN: usize = 39;
pub const CARD_EMB_DIM: usize = 32;
pub const SEAT_EMB_DIM: usize = 8;
pub const POS_EMB_DIM: usize = 8;
pub const TOKEN_DIM: usize = CARD_EMB_DIM + SEAT_EMB_DIM + POS_EMB_DIM;
pub const GRU_DIM: usize = 128;
pub const HIDDEN_DIM: usize = 256;
pub const NUM_RES_BLOCKS: usize = 3;

const MAGIC_V1: &[u8; 8] = b"SUECANN1";
const MAGIC_V2: &[u8; 8] = b"SUECANN2";
const DECK_MASK: u64 = (1 << 40) - 1;
const GRU_GATES: usize = 3 * GRU_DIM;
const INPUT_DIM: usize = GRU_DIM + STATE_DIM;
const GRU_WEIGHT_COUNT: usize =
    40 * CARD_EMB_DIM + 4 * SEAT_EMB_DIM + 4 * POS_EMB_DIM + GRU_GATES * (TOKEN_DIM + GRU_DIM + 2);
const SHARED_WEIGHT_COUNT: usize = GRU_WEIGHT_COUNT
    + HIDDEN_DIM * (INPUT_DIM + 3)
    + NUM_RES_BLOCKS * 2 * HIDDEN_DIM * (HIDDEN_DIM + 3)
    + (120 + 3 * 40) * (HIDDEN_DIM + 1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum WeightFormat {
    V1,
    V2,
}

impl WeightFormat {
    fn header(self) -> (&'static [u8; 8], u32) {
        match self {
            Self::V1 => (MAGIC_V1, 1),
            Self::V2 => (MAGIC_V2, 2),
        }
    }

    fn weight_count(self) -> usize {
        let value_outputs = match self {
            Self::V1 => 2,
            Self::V2 => 4,
        };
        SHARED_WEIGHT_COUNT + value_outputs * (HIDDEN_DIM + 1)
    }
}

pub fn canonical_suit(suit: u8, trump: u8) -> u8 {
    (suit + 4 - trump) & 3
}

pub fn engine_suit(canon_suit: u8, trump: u8) -> u8 {
    (canon_suit + trump) & 3
}

pub fn canonical_card(card: u8, trump: u8) -> u8 {
    canonical_suit(card / 10, trump) * 10 + card % 10
}

pub fn engine_card(canon_card: u8, trump: u8) -> u8 {
    engine_suit(canon_card / 10, trump) * 10 + canon_card % 10
}

pub fn canonical_mask(mask: u64, trump: u8) -> u64 {
    card_ids(mask & DECK_MASK).fold(0, |result, card| {
        result | (1 << canonical_card(card, trump))
    })
}

pub fn rel_seat(seat: u8, ego: u8) -> u8 {
    (ego + 4 - seat) & 3
}

fn card_ids(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let card = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        Some(card)
    })
}

#[derive(Clone, Copy, Debug)]
pub struct PlayHistory {
    pub cards: [u8; 40],
    pub seats: [u8; 40],
    pub len: usize,
}

impl PlayHistory {
    pub fn new() -> Self {
        Self {
            cards: [40; 40],
            seats: [4; 40],
            len: 0,
        }
    }

    pub fn push(&mut self, card: u8, seat: u8) {
        assert!(card < 40 && seat < 4 && self.len < 40);
        self.cards[self.len] = card;
        self.seats[self.len] = seat;
        self.len += 1;
    }

    pub fn remaining_hand_sizes(&self) -> [u8; 4] {
        let mut sizes = [10; 4];
        for &seat in &self.seats[..self.len] {
            sizes[seat as usize] -= 1;
        }
        sizes
    }
}

impl Default for PlayHistory {
    fn default() -> Self {
        Self::new()
    }
}

fn public_world_sampler(
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
) -> Option<(ExactWorldSampler, u64)> {
    let ego = game.state.current_player;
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
    let target_sizes = history.remaining_hand_sizes();
    let sampler = ExactWorldSampler::new(
        ego,
        my_hand,
        unknown,
        game.voids,
        target_sizes.map(usize::from),
    )?;
    Some((sampler, unknown_mask))
}

/// Uniform feasible-world marginals indexed by engine card and absolute seat.
/// Requires the full history before the current decision.
pub fn exact_public_marginals_for_game(
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
) -> Option<[[f64; 4]; 40]> {
    let (sampler, _) = public_world_sampler(game, history)?;
    Some(sampler.exact_public_marginals())
}

/// Public information at a decision, oriented to the acting player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuralObservation {
    pub seq_len: usize,
    pub history_cards: [u8; MAX_SEQ_LEN],
    pub history_seats: [u8; MAX_SEQ_LEN],
    pub current_trick_len: u8,
    pub current_trick_winner_rel: u8,
    pub trick_number: u8,
    pub trick_points: u8,
    pub own_score: u8,
    pub opp_score: u8,
    pub voids_rel: [u8; 4],
    pub current_trick_cards: [u8; 3],
    pub ego_hand: u64,
    pub played_mask: u64,
    pub legal_mask: u64,
    pub unseen_mask: u64,
}

impl NeuralObservation {
    /// Requires the full history before the current decision.
    pub fn encode(game: &SuecaSimulatorGame, history: &PlayHistory) -> Self {
        let state = &game.state;
        let trump = state.trump;
        assert!(history.len <= MAX_SEQ_LEN);
        assert_eq!(
            history.len,
            usize::from(state.trick_number) * 4 + game.current_trick_len,
            "neural decisions require the complete play history",
        );
        let mut observation = Self::from_game(game, played_canon_mask(history, trump));
        observation.seq_len = history.len;
        for t in 0..history.len {
            observation.history_cards[t] = canonical_card(history.cards[t], trump);
            observation.history_seats[t] = rel_seat(history.seats[t], state.current_player);
        }
        observation
    }

    fn from_game(game: &SuecaSimulatorGame, played_mask: u64) -> Self {
        let state = &game.state;
        let trump = state.trump;
        let ego = state.current_player;
        let mut current_trick_cards = [40; 3];
        for (dst, &card) in current_trick_cards
            .iter_mut()
            .zip(&game.current_trick[..game.current_trick_len])
        {
            *dst = canonical_card(card, trump);
        }
        let current_trick_winner_rel =
            trick_winner_seat(game).map_or(4, |seat| rel_seat(seat, ego));

        let mut voids_rel = [0; 4];
        for seat in 0..4 {
            let mut canonical = 0;
            for suit in 0..4 {
                if game.voids[seat as usize] & (1 << suit) != 0 {
                    canonical |= 1 << canonical_suit(suit, trump);
                }
            }
            voids_rel[rel_seat(seat, ego) as usize] = canonical;
        }

        let (own_score, opp_score) = if ego & 1 == 0 {
            (state.team_02_score, state.team_13_score)
        } else {
            (state.team_13_score, state.team_02_score)
        };
        let ego_hand = canonical_mask(state.hands[ego as usize], trump);
        Self {
            seq_len: 0,
            history_cards: [40; MAX_SEQ_LEN],
            history_seats: [4; MAX_SEQ_LEN],
            current_trick_len: game.current_trick_len as u8,
            current_trick_winner_rel,
            trick_number: state.trick_number,
            trick_points: game.trick_points,
            own_score,
            opp_score,
            voids_rel,
            current_trick_cards,
            ego_hand,
            played_mask,
            legal_mask: canonical_mask(state.legal_moves(), trump),
            unseen_mask: DECK_MASK & !ego_hand & !played_mask,
        }
    }

    fn tokens(&self) -> impl Iterator<Item = [usize; 3]> + '_ {
        (0..self.seq_len).map(|t| {
            [
                self.history_cards[t] as usize,
                self.history_seats[t] as usize,
                t % 4,
            ]
        })
    }

    pub fn state_features(&self) -> [f32; STATE_DIM] {
        let mut state = [0.0; STATE_DIM];
        for (group, mask) in [self.ego_hand, self.played_mask, self.legal_mask]
            .into_iter()
            .enumerate()
        {
            for card in card_ids(mask) {
                state[group * 40 + card as usize] = 1.0;
            }
        }
        for &card in &self.current_trick_cards[..self.current_trick_len as usize] {
            state[120 + card as usize] = 1.0;
        }
        state[160 + self.current_trick_len as usize] = 1.0;
        state[164 + self.current_trick_winner_rel as usize] = 1.0;
        for relative in 1..4 {
            for suit in 0..4 {
                state[169 + (relative - 1) * 4 + suit] =
                    f32::from((self.voids_rel[relative] >> suit) & 1);
            }
        }
        let own = f32::from(self.own_score);
        let opp = f32::from(self.opp_score);
        state[181..].copy_from_slice(&[
            f32::from(self.trick_number) / 9.0,
            f32::from(self.trick_points) / 44.0,
            own / 120.0,
            opp / 120.0,
            (own - opp) / 120.0,
            (self.ego_hand & 0x3FF).count_ones() as f32 / 10.0,
            (self.unseen_mask & 0x3FF).count_ones() as f32 / 10.0,
        ]);
        state
    }
}

fn played_canon_mask(history: &PlayHistory, trump: u8) -> u64 {
    history.cards[..history.len]
        .iter()
        .fold(0, |mask, &card| mask | (1 << canonical_card(card, trump)))
}

pub fn encode_state_features(game: &SuecaSimulatorGame, history: &PlayHistory) -> [f32; STATE_DIM] {
    NeuralObservation::encode(game, history).state_features()
}

#[derive(Debug)]
pub struct NeuralOutput {
    pub belief_probs: [[f32; 3]; 40],
    pub q_pts: [f32; 40],
    pub q_win_prob: [f32; 40],
    pub policy_logits: [f32; 40],
    pub state_win_prob: f32,
    pub state_tie_prob: f32,
    pub state_loss_prob: f32,
    pub state_pts_ev: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum NeuralSelectMode {
    QHybrid,
    QPoints,
    Policy,
}

pub struct NeuralNet {
    format: WeightFormat,
    weights: Vec<f32>,
}

impl NeuralNet {
    pub fn new_zeros() -> Self {
        Self::zeros(WeightFormat::V1)
    }

    fn zeros(format: WeightFormat) -> Self {
        Self {
            format,
            weights: vec![0.0; format.weight_count()],
        }
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let (header, payload) = bytes.split_at_checked(12).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated neural weights header",
            )
        })?;
        let format = match (
            &header[..8],
            u32::from_le_bytes(header[8..].try_into().unwrap()),
        ) {
            (b"SUECANN1", 1) => WeightFormat::V1,
            (b"SUECANN2", 2) => WeightFormat::V2,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected SUECANN1 version 1 or SUECANN2 version 2 weights",
                ));
            }
        };
        let expected = format.weight_count() * 4;
        if payload.len() < expected {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated neural weights payload",
            ));
        }
        if payload.len() > expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in neural weights",
            ));
        }
        let (words, _) = payload.as_chunks::<4>();
        let mut weights = Vec::with_capacity(format.weight_count());
        for &word in words {
            let weight = f32::from_le_bytes(word);
            if !weight.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite neural weight",
                ));
            }
            weights.push(weight);
        }
        Ok(Self { format, weights })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        let (magic, version) = self.format.header();
        out.write_all(magic)?;
        out.write_all(&version.to_le_bytes())?;
        for &weight in &self.weights {
            out.write_all(&weight.to_le_bytes())?;
        }
        out.flush()
    }

    pub fn forward(&self, game: &SuecaSimulatorGame, history: &PlayHistory) -> NeuralOutput {
        self.forward_observation(&NeuralObservation::encode(game, history))
    }

    pub fn forward_without_history(
        &self,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
    ) -> NeuralOutput {
        let mut obs = NeuralObservation::encode(game, history);
        obs.seq_len = 0;
        self.forward_observation(&obs)
    }

    pub fn forward_observation(&self, observation: &NeuralObservation) -> NeuralOutput {
        self.forward_with_belief_logits(observation).0
    }

    /// Return the usual output and raw belief probabilities before applying known voids.
    pub fn forward_with_unmasked_beliefs(
        &self,
        observation: &NeuralObservation,
    ) -> (NeuralOutput, [[f32; 3]; 40]) {
        let (output, logits) = self.forward_with_belief_logits(observation);
        (output, logits.map(softmax3))
    }

    fn forward_with_belief_logits(
        &self,
        observation: &NeuralObservation,
    ) -> (NeuralOutput, [[f32; 3]; 40]) {
        let hidden = self.encode_history(observation);
        self.forward_encoded(&hidden, observation)
    }

    fn encode_history(&self, observation: &NeuralObservation) -> [f32; GRU_DIM] {
        let gru = GruWeights::new(&self.weights);
        let mut hidden = [0.0; GRU_DIM];
        for token in observation.tokens() {
            gru.step(&mut hidden, token);
        }
        hidden
    }

    fn trunk<'a>(
        &'a self,
        hidden: &[f32; GRU_DIM],
        observation: &NeuralObservation,
    ) -> ([f32; HIDDEN_DIM], WeightReader<'a>) {
        let mut weights = WeightReader(&self.weights[GRU_WEIGHT_COUNT..]);
        let mut input = [0.0; INPUT_DIM];
        input[..GRU_DIM].copy_from_slice(hidden);
        input[GRU_DIM..].copy_from_slice(&observation.state_features());
        let mut shared = weights.linear_norm(&input).map(gelu_tanh);
        for _ in 0..NUM_RES_BLOCKS {
            let residual = weights.linear_norm(&shared).map(gelu_tanh);
            let residual = weights.linear_norm(&residual);
            for (value, delta) in shared.iter_mut().zip(residual) {
                *value = gelu_tanh(*value + delta);
            }
        }
        (shared, weights)
    }

    /// Evaluate a decision from the acting seat's cached history state.
    pub fn forward_from_gru(
        &self,
        h_ego: &[f32; GRU_DIM],
        game: &SuecaSimulatorGame,
        played_canon_mask: u64,
    ) -> NeuralOutput {
        self.forward_encoded(
            h_ego,
            &NeuralObservation::from_game(game, played_canon_mask),
        )
        .0
    }

    fn forward_encoded(
        &self,
        hidden: &[f32; GRU_DIM],
        observation: &NeuralObservation,
    ) -> (NeuralOutput, [[f32; 3]; 40]) {
        let (shared, mut weights) = self.trunk(hidden, observation);
        let scores = weights.linear::<120>(&shared);
        let (rows, _) = scores.as_chunks::<3>();
        let belief_logits: [[f32; 3]; 40] = rows.try_into().expect("one belief row per card");
        let belief_probs = std::array::from_fn(|card| {
            let logits = belief_logits[card];
            let suit = 1 << (card / 10);
            let void = [1, 2, 3].map(|seat| observation.voids_rel[seat] & suit != 0);
            let logits = if void.iter().all(|&masked| masked) {
                logits
            } else {
                std::array::from_fn(|seat| if void[seat] { -1e9 } else { logits[seat] })
            };
            softmax3(logits)
        });
        let q_pts = weights.linear(&shared);
        let q_win_prob = weights.linear(&shared).map(sigmoid);
        let policy_logits = weights.linear(&shared);
        let ([state_win_prob, state_tie_prob, state_loss_prob], state_pts_ev) = match self.format {
            WeightFormat::V1 => {
                let [win_logit, points] = weights.linear(&shared);
                let win_prob = sigmoid(win_logit);
                ([win_prob, 0.0, 1.0 - win_prob], points)
            }
            WeightFormat::V2 => {
                let [win, tie, loss, points] = weights.linear(&shared);
                (softmax3([win, tie, loss]), points)
            }
        };
        debug_assert!(weights.0.is_empty());

        let output = NeuralOutput {
            belief_probs,
            q_pts,
            q_win_prob,
            policy_logits,
            state_win_prob,
            state_tie_prob,
            state_loss_prob,
            state_pts_ev,
        };
        (output, belief_logits)
    }

    pub fn select_card_neural(
        &self,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        mode: NeuralSelectMode,
    ) -> u8 {
        let legal = game.state.legal_moves();
        assert_ne!(
            legal, 0,
            "neural card selection requires a non-terminal state"
        );
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let observation = NeuralObservation::encode(game, history);
        let hidden = self.encode_history(&observation);
        self.select_encoded(&hidden, &observation, game.state.trump, mode)
    }

    /// Select a legal rollout card using only the heads required by the chosen mode.
    pub fn select_card_fast(
        &self,
        h_ego: &[f32; GRU_DIM],
        game: &SuecaSimulatorGame,
        played_canon_mask: u64,
        mode: NeuralSelectMode,
    ) -> u8 {
        let legal = game.state.legal_moves();
        assert_ne!(
            legal, 0,
            "neural card selection requires a non-terminal state"
        );
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let observation = NeuralObservation::from_game(game, played_canon_mask);
        self.select_encoded(h_ego, &observation, game.state.trump, mode)
    }

    fn select_encoded(
        &self,
        hidden: &[f32; GRU_DIM],
        observation: &NeuralObservation,
        trump: u8,
        mode: NeuralSelectMode,
    ) -> u8 {
        let (shared, mut weights) = self.trunk(hidden, observation);
        weights.take(120 * (HIDDEN_DIM + 1));
        let (primary, secondary): ([f32; 40], [f32; 40]) = match mode {
            NeuralSelectMode::Policy => {
                weights.take(2 * 40 * (HIDDEN_DIM + 1));
                (weights.linear(&shared), [0.0; 40])
            }
            NeuralSelectMode::QHybrid if observation.trick_number >= 5 => {
                let points = weights.linear(&shared);
                (weights.linear(&shared).map(sigmoid), points)
            }
            NeuralSelectMode::QPoints | NeuralSelectMode::QHybrid => {
                (weights.linear(&shared), [0.0; 40])
            }
        };
        let priority = |card: u8| (primary[card as usize], secondary[card as usize]);
        let canon = card_ids(observation.legal_mask)
            .max_by(|&a, &b| {
                let (a_primary, a_secondary) = priority(a);
                let (b_primary, b_secondary) = priority(b);
                a_primary
                    .total_cmp(&b_primary)
                    .then_with(|| a_secondary.total_cmp(&b_secondary))
                    .then_with(|| b.cmp(&a))
            })
            .expect("at least one legal card");
        engine_card(canon, trump)
    }
}

/// Cached GRU history for every absolute seat's perspective.
#[derive(Clone, Copy, Debug)]
pub struct NeuralRolloutState {
    pub h: [[f32; GRU_DIM]; 4],
}

impl NeuralRolloutState {
    pub fn new() -> Self {
        Self {
            h: [[0.0; GRU_DIM]; 4],
        }
    }

    pub fn from_history(net: &NeuralNet, history: &PlayHistory, trump: u8) -> Self {
        let mut state = Self::new();
        let gru = GruWeights::new(&net.weights);
        for t in 0..history.len {
            state.step_with_weights(
                &gru,
                history.cards[t],
                history.seats[t],
                trump,
                (t % 4) as u8,
            );
        }
        state
    }

    pub fn step(&mut self, net: &NeuralNet, card: u8, seat: u8, trump: u8, pos_in_trick: u8) {
        self.step_with_weights(
            &GruWeights::new(&net.weights),
            card,
            seat,
            trump,
            pos_in_trick,
        );
    }

    fn step_with_weights(
        &mut self,
        gru: &GruWeights<'_>,
        card: u8,
        seat: u8,
        trump: u8,
        pos_in_trick: u8,
    ) {
        let card = canonical_card(card, trump) as usize;
        for (ego, hidden) in self.h.iter_mut().enumerate() {
            gru.step(
                hidden,
                [
                    card,
                    rel_seat(seat, ego as u8) as usize,
                    pos_in_trick as usize,
                ],
            );
        }
    }
}

impl Default for NeuralRolloutState {
    fn default() -> Self {
        Self::new()
    }
}

struct GruWeights<'a> {
    card_emb: &'a [f32],
    seat_emb: &'a [f32],
    pos_emb: &'a [f32],
    input: &'a [f32],
    hidden: &'a [f32],
    input_bias: &'a [f32],
    hidden_bias: &'a [f32],
}

impl<'a> GruWeights<'a> {
    fn new(weights: &'a [f32]) -> Self {
        let mut reader = WeightReader(weights);
        Self {
            card_emb: reader.take(40 * CARD_EMB_DIM),
            seat_emb: reader.take(4 * SEAT_EMB_DIM),
            pos_emb: reader.take(4 * POS_EMB_DIM),
            input: reader.take(GRU_GATES * TOKEN_DIM),
            hidden: reader.take(GRU_GATES * GRU_DIM),
            input_bias: reader.take(GRU_GATES),
            hidden_bias: reader.take(GRU_GATES),
        }
    }

    fn step(&self, hidden: &mut [f32; GRU_DIM], [card, seat, pos]: [usize; 3]) {
        let mut token = [0.0; TOKEN_DIM];
        let (card_slot, rest) = token.split_at_mut(CARD_EMB_DIM);
        let (seat_slot, pos_slot) = rest.split_at_mut(SEAT_EMB_DIM);
        card_slot.copy_from_slice(embedding(self.card_emb, card, CARD_EMB_DIM));
        seat_slot.copy_from_slice(embedding(self.seat_emb, seat, SEAT_EMB_DIM));
        pos_slot.copy_from_slice(embedding(self.pos_emb, pos, POS_EMB_DIM));

        let ih = linear::<GRU_GATES>(&token, self.input, self.input_bias);
        let hh = linear::<GRU_GATES>(hidden, self.hidden, self.hidden_bias);
        for unit in 0..GRU_DIM {
            let r = sigmoid(ih[unit] + hh[unit]);
            let z = sigmoid(ih[GRU_DIM + unit] + hh[GRU_DIM + unit]);
            let n = (ih[2 * GRU_DIM + unit] + r * hh[2 * GRU_DIM + unit]).tanh();
            hidden[unit] = (hidden[unit] - n) * z + n;
        }
    }
}

struct WeightReader<'a>(&'a [f32]);

impl<'a> WeightReader<'a> {
    fn take(&mut self, len: usize) -> &'a [f32] {
        let (tensor, remaining) = self.0.split_at(len);
        self.0 = remaining;
        tensor
    }

    fn linear<const OUT: usize>(&mut self, input: &[f32]) -> [f32; OUT] {
        linear(input, self.take(OUT * input.len()), self.take(OUT))
    }

    fn linear_norm(&mut self, input: &[f32]) -> [f32; HIDDEN_DIM] {
        let values = self.linear::<HIDDEN_DIM>(input);
        let scale = self.take(HIDDEN_DIM);
        let bias = self.take(HIDDEN_DIM);
        let mean = values.iter().sum::<f32>() / HIDDEN_DIM as f32;
        let centered = values.map(|value| value - mean);
        let var = centered.iter().map(|value| value * value).sum::<f32>() / HIDDEN_DIM as f32;
        let inv_std = (var + 1e-5).sqrt().recip();
        std::array::from_fn(|i| centered[i] * inv_std * scale[i] + bias[i])
    }
}

fn embedding(table: &[f32], index: usize, dim: usize) -> &[f32] {
    &table[index * dim..(index + 1) * dim]
}

fn linear<const OUT: usize>(input: &[f32], matrix: &[f32], bias: &[f32]) -> [f32; OUT] {
    std::array::from_fn(|row| dot(input, embedding(matrix, row, input.len())) + bias[row])
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut partial = [0.0; 8];
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..8 {
            partial[lane] += a[lane] * b[lane];
        }
    }
    let tail = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum::<f32>();
    partial.iter().sum::<f32>() + tail
}

fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let exp = logits.map(|logit| (logit - max).exp());
    let total = exp.iter().sum::<f32>();
    exp.map(|value| value / total)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

#[derive(Default, Clone, Copy)]
struct WeightedStats {
    worlds: u32,
    weight: f64,
    weight_sq: f64,
    mean: f64,
    m2: f64,
    wins: f64,
    ties: f64,
    match_points: f64,
}

impl WeightedStats {
    fn add(&mut self, points: u8, weight: f64) {
        self.add_expected(
            f64::from(points),
            f64::from(points > 60),
            f64::from(points == 60),
            f64::from(net_match_points(points)),
            weight,
        );
    }

    fn add_expected(&mut self, points: f64, win: f64, tie: f64, match_points: f64, weight: f64) {
        self.worlds += 1;
        if weight == 0.0 {
            return;
        }
        self.weight += weight;
        self.weight_sq += weight * weight;
        let delta = points - self.mean;
        self.mean += (weight * delta) / self.weight;
        self.m2 += weight * delta * (points - self.mean);
        self.wins += win * weight;
        self.ties += tie * weight;
        self.match_points += match_points * weight;
    }

    fn finish(self, card: u8) -> PimcMoveStats {
        let normalizer = if self.weight == 0.0 { 1.0 } else { self.weight };
        let dof = self.weight - self.weight_sq / normalizer;
        let points_se = if dof > 0.0 {
            // Unbiased weighted sample variance divided by the effective sample size.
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

struct CandidateWorld {
    hands: [u64; 4],
    log_likelihood: f64,
}

fn sample_belief_worlds(
    sampler: &ExactWorldSampler,
    unknown_mask: u64,
    game: &SuecaSimulatorGame,
    belief_probs: &[[f32; 3]; 40],
    candidate_count: usize,
    seed: u64,
) -> Vec<CandidateWorld> {
    let trump = game.state.trump;
    let ego = game.state.current_player;
    let mut log_probs = [[0.0; 4]; 40];
    for card in card_ids(unknown_mask) {
        let probs = belief_probs[canonical_card(card, trump) as usize];
        for seat in 0..4 {
            let relative = rel_seat(seat, ego);
            if relative != 0 {
                log_probs[card as usize][seat as usize] =
                    f64::from(probs[relative as usize - 1].max(1e-4)).ln();
            }
        }
    }

    let mut candidates = Vec::with_capacity(candidate_count);
    for index in 0..candidate_count {
        let hands = sampler.sample(&mut world_seed(seed, index));
        let log_likelihood = card_ids(unknown_mask)
            .map(|card| {
                let owner = hands
                    .iter()
                    .position(|hand| hand & (1 << card) != 0)
                    .expect("sampled world assigns every unseen card");
                log_probs[card as usize][owner]
            })
            .sum();
        candidates.push(CandidateWorld {
            hands,
            log_likelihood,
        });
    }
    candidates
}

fn max_log_likelihood(candidates: &[CandidateWorld]) -> f64 {
    candidates
        .iter()
        .map(|w| w.log_likelihood)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Diagnostics for the retained rollout sample. Skipped searches report zeroes.
#[derive(Clone, Copy, Debug, Default)]
pub struct BeliefDiagnostics {
    pub ess: f64,
    pub unique_worlds: usize,
    pub total_worlds: u64,
}

/// Evaluate the retained worlds with normalized belief weights.
/// Oversampling retains the highest-likelihood worlds in stable order.
#[allow(clippy::too_many_arguments)]
pub fn solve_belief_pimc_serial(
    net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
    oversample: usize,
    rollout_policy: RolloutPolicy,
) -> Vec<PimcMoveStats> {
    solve_belief_pimc_serial_with_diag(
        net,
        game,
        history,
        n_worlds,
        seed,
        beta,
        oversample,
        rollout_policy,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub fn solve_belief_pimc_serial_with_diag(
    net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
    oversample: usize,
    rollout_policy: RolloutPolicy,
) -> (Vec<PimcMoveStats>, BeliefDiagnostics) {
    assert!(oversample >= 1 && beta.is_finite() && beta >= 0.0);
    assert!(u32::try_from(n_worlds).is_ok(), "world count exceeds u32");
    let legal_mask = game.state.legal_moves();
    let empty_search = || {
        let moves = card_ids(legal_mask)
            .map(|card| WeightedStats::default().finish(card))
            .collect();
        (moves, BeliefDiagnostics::default())
    };
    if legal_mask.count_ones() <= 1 || n_worlds == 0 {
        return empty_search();
    }

    let output = net.forward(game, history);
    let ego = game.state.current_player;
    let Some((sampler, unknown_mask)) = public_world_sampler(game, history) else {
        return empty_search();
    };
    let candidate_count = n_worlds
        .checked_mul(oversample)
        .expect("candidate count overflow");
    let mut candidates = sample_belief_worlds(
        &sampler,
        unknown_mask,
        game,
        &output.belief_probs,
        candidate_count,
        seed,
    );
    if oversample > 1 {
        candidates.sort_by(|a, b| b.log_likelihood.total_cmp(&a.log_likelihood));
        candidates.truncate(n_worlds);
    }
    let max_ll = max_log_likelihood(&candidates);
    let mut stats = [WeightedStats::default(); 40];
    let mut unique = HashSet::with_capacity(candidates.len());
    let mut sum_w = 0.0;
    let mut sum_w_sq = 0.0;
    for world in candidates {
        let weight = (beta * (world.log_likelihood - max_ll)).exp();
        unique.insert(world.hands);
        sum_w += weight;
        sum_w_sq += weight * weight;
        for card in card_ids(legal_mask) {
            let mut rollout = *game;
            rollout.state.hands = world.hands;
            rollout.play_card_rollout(card);
            while !rollout.state.is_terminal() {
                let seat = rollout.state.current_player;
                let next = select_card_with_policy(&rollout, seat, rollout_policy);
                rollout.play_card_rollout(next);
            }
            let score = if ego & 1 == 0 {
                rollout.state.team_02_score
            } else {
                rollout.state.team_13_score
            };
            stats[card as usize].add(score, weight);
        }
    }
    let moves = card_ids(legal_mask)
        .map(|card| stats[card as usize].finish(card))
        .collect();
    let diagnostics = BeliefDiagnostics {
        ess: sum_w * sum_w / sum_w_sq,
        unique_worlds: unique.len(),
        total_worlds: sampler.total_worlds(),
    };
    (moves, diagnostics)
}

/// Belief-weighted PIMC with cached neural play through the end of each deal.
pub fn solve_neural_rollout_pimc_serial(
    net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
    rollout_mode: NeuralSelectMode,
) -> Vec<PimcMoveStats> {
    solve_neural_pimc(
        net,
        game,
        history,
        n_worlds,
        seed,
        beta,
        rollout_mode,
        false,
    )
}

/// Belief-weighted PIMC with neural value estimates after the current trick.
/// From trick 7 onward (zero-based), use exact scores from full neural rollouts.
/// At earlier leaves, match points use the unit-stake estimate P(win) - P(loss).
pub fn solve_neural_depth1_pimc_serial(
    net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
    rollout_mode: NeuralSelectMode,
) -> Vec<PimcMoveStats> {
    solve_neural_pimc(net, game, history, n_worlds, seed, beta, rollout_mode, true)
}

#[allow(clippy::too_many_arguments)]
fn solve_neural_pimc(
    net: &NeuralNet,
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    n_worlds: usize,
    seed: u64,
    beta: f64,
    rollout_mode: NeuralSelectMode,
    depth1: bool,
) -> Vec<PimcMoveStats> {
    assert!(beta.is_finite() && beta >= 0.0);
    assert!(u32::try_from(n_worlds).is_ok(), "world count exceeds u32");
    let legal_mask = game.state.legal_moves();
    let mut stats = [WeightedStats::default(); 40];
    let finish = |stats: [WeightedStats; 40]| {
        card_ids(legal_mask)
            .map(|card| stats[card as usize].finish(card))
            .collect()
    };
    if legal_mask == 0 || n_worlds == 0 {
        return finish(stats);
    }
    let Some((sampler, unknown_mask)) = public_world_sampler(game, history) else {
        return finish(stats);
    };

    let ego = game.state.current_player;
    let trump = game.state.trump;
    let observation = NeuralObservation::encode(game, history);
    let root_played = observation.played_mask;
    let root_gru = NeuralRolloutState::from_history(net, history, trump);
    let root_output = net
        .forward_encoded(&root_gru.h[ego as usize], &observation)
        .0;
    let candidates = sample_belief_worlds(
        &sampler,
        unknown_mask,
        game,
        &root_output.belief_probs,
        n_worlds,
        seed,
    );
    let max_ll = max_log_likelihood(&candidates);
    let stop_trick = if depth1 && game.state.trick_number < 7 {
        game.state.trick_number + 1
    } else {
        10
    };
    let root_hand_hash = GameState::new(game.state.hands, trump, ego).hash;
    for world in candidates {
        let weight = (beta * (world.log_likelihood - max_ll)).exp();
        let mut world_game = *game;
        world_game.state.hands = world.hands;
        world_game.state.hash ^= root_hand_hash ^ GameState::new(world.hands, trump, ego).hash;
        for card in card_ids(legal_mask) {
            let mut rollout = world_game;
            let mut gru = root_gru;
            let mut played = root_played;
            play_neural_rollout_card(net, &mut rollout, &mut gru, &mut played, card);
            while rollout.state.trick_number < stop_trick && !rollout.state.is_terminal() {
                let seat = rollout.state.current_player as usize;
                let next = net.select_card_fast(&gru.h[seat], &rollout, played, rollout_mode);
                play_neural_rollout_card(net, &mut rollout, &mut gru, &mut played, next);
            }
            let stats = &mut stats[card as usize];
            if rollout.state.is_terminal() {
                let points = if ego & 1 == 0 {
                    rollout.state.team_02_score
                } else {
                    rollout.state.team_13_score
                };
                stats.add(points, weight);
            } else {
                let seat = rollout.state.current_player;
                let value = net.forward_from_gru(&gru.h[seat as usize], &rollout, played);
                let mut win = f64::from(value.state_win_prob);
                let mut loss = f64::from(value.state_loss_prob);
                let mut points = f64::from(value.state_pts_ev) * 120.0;
                if seat & 1 != ego & 1 {
                    std::mem::swap(&mut win, &mut loss);
                    points = 120.0 - points;
                }
                stats.add_expected(
                    points,
                    win,
                    f64::from(value.state_tie_prob),
                    win - loss,
                    weight,
                );
            }
        }
    }
    finish(stats)
}

fn play_neural_rollout_card(
    net: &NeuralNet,
    game: &mut SuecaSimulatorGame,
    gru: &mut NeuralRolloutState,
    played: &mut u64,
    card: u8,
) {
    let seat = game.state.current_player;
    let trump = game.state.trump;
    let pos = game.current_trick_len as u8;
    game.play_card(card);
    gru.step(net, card, seat, trump, pos);
    *played |= 1 << canonical_card(card, trump);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::random_deal;
    use crate::pimc::{sample_world, solve_pimc_rollout_stats_serial_with_policy};
    use crate::rng::LcgRng;
    use rand::random;

    fn nonzero_net() -> NeuralNet {
        nonzero_net_for(WeightFormat::V1)
    }

    #[test]
    fn from_bytes_round_trips_v2_and_rejects_malformed_weights() {
        let net = nonzero_net_for(WeightFormat::V2);
        let (magic, version) = net.format.header();
        let mut payload = magic.to_vec();
        payload.extend(version.to_le_bytes());
        payload.extend(net.weights.iter().flat_map(|weight| weight.to_le_bytes()));

        let decoded = NeuralNet::from_bytes(&payload).unwrap();
        assert_eq!(decoded.format.header(), (magic, version));
        assert!(
            decoded
                .weights
                .iter()
                .zip(&net.weights)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(decoded.weights.len(), net.weights.len());

        let error = |bytes: &[u8]| NeuralNet::from_bytes(bytes).err().unwrap().kind();
        assert_eq!(error(&payload[..11]), io::ErrorKind::UnexpectedEof);
        assert_eq!(
            error(&payload[..payload.len() - 1]),
            io::ErrorKind::UnexpectedEof
        );
        payload.push(0);
        assert_eq!(error(&payload), io::ErrorKind::InvalidData);
        payload.pop();

        payload[0] = b'X';
        assert_eq!(error(&payload), io::ErrorKind::InvalidData);
        payload[0] = magic[0];
        payload[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(error(&payload), io::ErrorKind::InvalidData);
        payload[8..12].copy_from_slice(&version.to_le_bytes());

        for weight in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            payload[12..16].copy_from_slice(&weight.to_le_bytes());
            assert_eq!(error(&payload), io::ErrorKind::InvalidData);
        }
    }

    fn nonzero_net_for(format: WeightFormat) -> NeuralNet {
        let mut rng = LcgRng::new(0x5EED);
        let mut net = NeuralNet::zeros(format);
        for weight in &mut net.weights {
            *weight = ((rng.next_u64() >> 48) as f32 / 65_536.0 - 0.5) * 0.2;
        }
        net
    }

    fn assert_output_bits_eq(a: NeuralOutput, b: NeuralOutput) {
        assert_eq!(
            a.belief_probs.map(|row| row.map(f32::to_bits)),
            b.belief_probs.map(|row| row.map(f32::to_bits)),
        );
        assert_eq!(a.q_pts.map(f32::to_bits), b.q_pts.map(f32::to_bits));
        assert_eq!(
            a.q_win_prob.map(f32::to_bits),
            b.q_win_prob.map(f32::to_bits)
        );
        assert_eq!(
            a.policy_logits.map(f32::to_bits),
            b.policy_logits.map(f32::to_bits)
        );
        assert_eq!(a.state_win_prob.to_bits(), b.state_win_prob.to_bits());
        assert_eq!(a.state_tie_prob.to_bits(), b.state_tie_prob.to_bits());
        assert_eq!(a.state_loss_prob.to_bits(), b.state_loss_prob.to_bits());
        assert_eq!(a.state_pts_ev.to_bits(), b.state_pts_ev.to_bits());
    }

    fn deal(rng: &mut LcgRng) -> SuecaSimulatorGame {
        let state = random_deal(rng);
        SuecaSimulatorGame::new(state.hands, state.trump, state.current_player)
    }

    fn advance(game: &mut SuecaSimulatorGame, history: &mut PlayHistory) {
        let seat = game.state.current_player;
        let card = select_card_with_policy(game, seat, RolloutPolicy::FeedAndLead);
        assert_ne!(game.state.legal_moves() & (1 << card), 0);
        history.push(card, seat);
        game.play_card(card);
    }

    #[test]
    fn canonical_coordinates_are_bijections() {
        for trump in 0..4 {
            assert_eq!(canonical_suit(trump, trump), 0);
            for suit in 0..4 {
                assert_eq!(engine_suit(canonical_suit(suit, trump), trump), suit);
            }
            for card in 0..40 {
                let canonical = canonical_card(card, trump);
                assert_eq!(engine_card(canonical, trump), card);
                assert_eq!(canonical % 10, card % 10);
                assert_eq!(canonical / 10, canonical_suit(card / 10, trump));
                assert_eq!(canonical_mask(1 << card, trump), 1 << canonical);
            }
            assert_eq!(canonical_mask(DECK_MASK, trump), DECK_MASK);
            let mask = 0x21_3568_9ABC;
            assert_eq!(
                canonical_mask(canonical_mask(mask, trump), (4 - trump) & 3),
                mask
            );
        }
        for ego in 0..4 {
            let mut seen = 0;
            let mut seat = ego;
            for expected in 0..4 {
                let relative = rel_seat(seat, ego);
                assert_eq!(relative, expected);
                seen |= 1 << relative;
                seat = crate::engine::next_player_after(seat);
            }
            assert_eq!(seen, 0b1111);
        }
    }

    #[test]
    fn hidden_hand_permutations_preserve_observation_and_output() {
        let net = nonzero_net();
        let mut rng = LcgRng::new(0x0B5E_2E);
        let mut compared_later_states = 0;
        for _ in 0..100 {
            let mut game = deal(&mut rng);
            let mut history = PlayHistory::new();
            for ply in 0..40 {
                if [0, 7, 18, 29].contains(&ply) {
                    let ego = game.state.current_player;
                    let original = NeuralObservation::encode(&game, &history);
                    let in_hands = game.state.hands.into_iter().fold(0, |all, hand| all | hand);
                    let unknown: Vec<_> =
                        card_ids(in_hands & !game.state.hands[ego as usize]).collect();
                    let mut hands = [0; 4];
                    let mut seed = rng.next_u64();
                    let changed = (0..10).any(|_| {
                        sample_world(
                            ego,
                            game.state.hands[ego as usize],
                            &unknown,
                            game.voids,
                            history.remaining_hand_sizes(),
                            &mut hands,
                            &mut seed,
                        ) && hands != game.state.hands
                    });
                    if ply == 0 {
                        assert!(changed);
                    }
                    if changed {
                        compared_later_states += usize::from(ply != 0);
                        let mut permuted = game;
                        permuted.state.hands = hands;
                        // Apply the hand-hash delta while retaining the public state's hash.
                        let hash = |hands| GameState::new(hands, game.state.trump, ego).hash;
                        permuted.state.hash ^= hash(game.state.hands) ^ hash(hands);
                        assert_eq!(original, NeuralObservation::encode(&permuted, &history));
                        assert_output_bits_eq(
                            net.forward(&game, &history),
                            net.forward(&permuted, &history),
                        );
                    }
                }
                advance(&mut game, &mut history);
            }
            assert!(game.state.is_terminal());
        }
        assert!(compared_later_states >= 100);
    }

    #[test]
    fn both_weight_formats_round_trip_exactly() {
        let mut game = deal(&mut LcgRng::new(901));
        let mut history = PlayHistory::new();
        for _ in 0..15 {
            advance(&mut game, &mut history);
        }

        for (format, header) in [
            (WeightFormat::V1, b"SUECANN1\x01\0\0\0"),
            (WeightFormat::V2, b"SUECANN2\x02\0\0\0"),
        ] {
            let net = nonzero_net_for(format);
            let path = std::env::temp_dir().join(format!(
                "sueca-neural-test-{}-{:016x}.bin",
                std::process::id(),
                random::<u64>(),
            ));
            net.save(&path).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let loaded = NeuralNet::load(&path);
            std::fs::remove_file(&path).unwrap();
            assert_eq!(&bytes[..12], header);
            let loaded = loaded.unwrap();
            assert_eq!(net.weights.len(), loaded.weights.len());
            assert!(
                net.weights
                    .iter()
                    .zip(&loaded.weights)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let output = loaded.forward(&game, &history);
            let total = output.state_win_prob + output.state_tie_prob + output.state_loss_prob;
            assert!((total - 1.0).abs() < 1e-6);
            match format {
                WeightFormat::V1 => {
                    assert_eq!(output.state_tie_prob, 0.0);
                    assert_eq!(output.state_loss_prob, 1.0 - output.state_win_prob);
                }
                WeightFormat::V2 => assert!(output.state_tie_prob > 0.0),
            }
            assert_output_bits_eq(net.forward(&game, &history), output);
        }
    }

    #[test]
    fn cached_gru_matches_full_forward_at_every_decision() {
        for format in [WeightFormat::V1, WeightFormat::V2] {
            let net = nonzero_net_for(format);
            let mut rng = LcgRng::new(0xCA_C4_ED);
            for _ in 0..20 {
                let mut game = deal(&mut rng);
                let mut history = PlayHistory::new();
                let mut gru = NeuralRolloutState::new();
                let mut played = 0;
                let trump = game.state.trump;
                while !game.state.is_terminal() {
                    let seat = game.state.current_player;
                    let hidden = &gru.h[seat as usize];
                    assert_output_bits_eq(
                        net.forward(&game, &history),
                        net.forward_from_gru(hidden, &game, played),
                    );
                    for mode in [
                        NeuralSelectMode::QHybrid,
                        NeuralSelectMode::QPoints,
                        NeuralSelectMode::Policy,
                    ] {
                        assert_eq!(
                            net.select_card_neural(&game, &history, mode),
                            net.select_card_fast(hidden, &game, played, mode),
                        );
                    }
                    let card = select_card_with_policy(&game, seat, RolloutPolicy::FeedAndLead);
                    history.push(card, seat);
                    play_neural_rollout_card(&net, &mut game, &mut gru, &mut played, card);
                    if history.len == 19 || game.state.is_terminal() {
                        assert_eq!(
                            gru.h,
                            NeuralRolloutState::from_history(&net, &history, trump).h
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn neural_rollouts_return_finite_legal_stats_deterministically() {
        let net = nonzero_net_for(WeightFormat::V2);
        let mut game = deal(&mut LcgRng::new(42));
        let mut history = PlayHistory::new();
        for _ in 0..28 {
            advance(&mut game, &mut history);
        }
        for seed in [11, 42] {
            let solve = |solver: fn(_, _, _, _, _, _, _) -> Vec<PimcMoveStats>| {
                solver(
                    &net,
                    &game,
                    &history,
                    8,
                    seed,
                    0.75,
                    NeuralSelectMode::QHybrid,
                )
            };
            let a = solve(solve_neural_rollout_pimc_serial);
            let b = solve(solve_neural_rollout_pimc_serial);
            let depth1 = solve(solve_neural_depth1_pimc_serial);
            let legal: Vec<_> = card_ids(game.state.legal_moves()).collect();
            assert_eq!(a.iter().map(|stat| stat.card).collect::<Vec<_>>(), legal);
            for ((a, b), depth1) in a.iter().zip(b).zip(depth1) {
                let fields = |s: PimcMoveStats| {
                    assert_eq!(s.worlds, 8);
                    [
                        s.points_ev,
                        s.points_se,
                        s.strict_win_prob,
                        s.tie_prob,
                        s.match_points_ev,
                    ]
                };
                assert_eq!(a.card, b.card);
                assert_eq!(a.card, depth1.card);
                assert!(fields(*a).iter().all(|value| value.is_finite()));
                assert_eq!(fields(*a), fields(b));
                assert_eq!(fields(*a), fields(depth1));
            }
        }
    }

    #[test]
    fn depth1_values_preserve_ties_when_the_leader_changes_teams() {
        let mut net = NeuralNet::zeros(WeightFormat::V2);
        let bias_start = net.weights.len() - 4;
        net.weights[bias_start..].copy_from_slice(&[1.0, 0.0, -1.0, 0.25]);
        let [win, tie, loss] = softmax3([1.0, 0.0, -1.0]).map(f64::from);
        let mut rng = LcgRng::new(14);
        let mut seen = [false; 2];
        for _ in 0..8 {
            let mut game = deal(&mut rng);
            let mut history = PlayHistory::new();
            for _ in 0..3 {
                advance(&mut game, &mut history);
            }
            for stat in solve_neural_depth1_pimc_serial(
                &net,
                &game,
                &history,
                3,
                5,
                0.5,
                NeuralSelectMode::Policy,
            ) {
                let mut after = game;
                after.play_card(stat.card);
                let opponent = after.state.current_player & 1 != game.state.current_player & 1;
                seen[usize::from(opponent)] = true;
                assert_eq!(stat.worlds, 3);
                assert_eq!(stat.points_ev, if opponent { 90.0 } else { 30.0 });
                assert!((stat.strict_win_prob - if opponent { loss } else { win }).abs() < 1e-12);
                assert!((stat.tie_prob - tie).abs() < 1e-12);
            }
        }
        assert_eq!(seen, [true; 2]);
    }

    #[test]
    fn zero_beta_matches_serial_rollout_pimc() {
        let net = nonzero_net();
        let mut rng = LcgRng::new(903);
        let mut compared_nonforced = 0;
        for _ in 0..4 {
            let mut game = deal(&mut rng);
            let mut history = PlayHistory::new();
            while !game.state.is_terminal() {
                if history.len % 3 == 0 {
                    let seed = rng.next_u64();
                    let policy = RolloutPolicy::FeedAndLead;
                    let (a, diagnostics) = solve_belief_pimc_serial_with_diag(
                        &net, &game, &history, 8, seed, 0.0, 1, policy,
                    );
                    let b = solve_pimc_rollout_stats_serial_with_policy(&game, 8, seed, policy);
                    assert_eq!(a.len(), b.len());
                    compared_nonforced += usize::from(a.len() > 1);
                    if a.len() > 1 {
                        assert_eq!(diagnostics.ess, 8.0);
                        assert!((1..=8).contains(&diagnostics.unique_worlds));
                        assert!(diagnostics.unique_worlds as u64 <= diagnostics.total_worlds);
                    }
                    for (a, b) in a.iter().zip(b) {
                        assert_eq!((a.card, a.worlds), (b.card, b.worlds));
                        for (x, y) in [
                            (a.points_ev, b.points_ev),
                            (a.points_se, b.points_se),
                            (a.strict_win_prob, b.strict_win_prob),
                            (a.tie_prob, b.tie_prob),
                            (a.match_points_ev, b.match_points_ev),
                        ] {
                            assert!((x - y).abs() <= 1e-9, "card {}: {x} != {y}", a.card);
                        }
                    }
                }
                advance(&mut game, &mut history);
            }
        }
        assert!(compared_nonforced >= 10);
    }
}
