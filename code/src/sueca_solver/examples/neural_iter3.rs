#[allow(dead_code)]
mod strategy;

#[allow(dead_code)]
#[path = "."]
mod dataset {
    include!("neural_dataset.rs");

    pub(super) fn matched_record(
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        final_own_points: u8,
        stats: Vec<sueca_solver::pimc::PimcMoveStats>,
    ) -> [u8; RECORD_BYTES] {
        let trump = game.state.trump;
        let best_card = select_best_move(&stats, late_strict_win(game)).unwrap();
        let mut q_points = [0.0; 40];
        let mut q_win = [0.0; 40];
        for stat in stats {
            let card = usize::from(canonical_card(stat.card, trump));
            q_points[card] = (stat.points_ev / 120.0) as f32;
            q_win[card] = stat.strict_win_prob as f32;
        }
        Record {
            observation: NeuralObservation::encode(game, history),
            best_card: canonical_card(best_card, trump),
            final_own_points,
            final_win: u8::from(final_own_points > TIE_POINTS),
            hidden_owner: hidden_owners(game),
            q_points,
            q_win,
        }
        .to_bytes()
    }

    pub(super) const MATCHED_FORMAT: super::Format = super::Format {
        magic: MAGIC,
        bytes: RECORD_BYTES as u32,
    };
}

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use strategy::{TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::CARD_POINTS;
use sueca_solver::heuristic::{RolloutPolicy::FeedAndLead, select_card_with_policy};
use sueca_solver::iter3::{
    FastRolloutNet, Iter3SearchDiag, PerfectCriticNet, solve_critic_depth1_pimc_serial_with_diag,
    solve_fast_rollout_pimc_serial_with_diag,
};
use sueca_solver::neural::{
    MAX_SEQ_LEN, NeuralNet, NeuralObservation, NeuralRolloutState, NeuralSelectMode::QHybrid,
    PlayHistory, canonical_card, canonical_mask, canonical_suit, rel_seat,
    solve_belief_pimc_serial_with_diag, solve_neural_depth1_pimc_serial,
    solve_neural_rollout_pimc_serial,
};
use sueca_solver::pimc::{
    ExactWorldSampler, PimcMoveStats, net_match_points, select_best_move,
    solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const BETAS: [f64; 5] = [0.0, 0.25, 0.50, 0.75, 1.0];
const POPULATION_WORLDS: usize = 32;
const BASELINE_WORLDS: usize = 128;
const DEAL_BATCH: usize = 256;

fn cards(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        let card = mask.trailing_zeros();
        if mask == 0 {
            return None;
        }
        mask &= mask - 1;
        Some(card as u8)
    })
}

fn eligible(game: &SuecaSimulatorGame, last_trick: u8) -> bool {
    game.state.trick_number <= last_trick && game.state.legal_moves().count_ones() > 1
}

#[derive(Clone, Copy)]
struct Root {
    game: SuecaSimulatorGame,
    history: PlayHistory,
    seed: u64,
}

impl Root {
    fn best(&self, stats: &[PimcMoveStats]) -> u8 {
        select_best_move(stats, dataset::late_strict_win(&self.game)).unwrap()
    }

    fn advance(&mut self, card: u8) {
        let seat = self.game.state.current_player;
        play_legal(&mut self.game, card);
        self.history.push(card, seat);
    }
}

#[derive(Clone, Copy)]
enum Player<'a> {
    Feed,
    Corrected(usize),
    Direct(&'a NeuralNet),
    FastDirect(&'a FastRolloutNet),
    Search(Search<'a>, usize),
}

impl Player<'_> {
    fn select(self, root: &Root) -> u8 {
        let game = &root.game;
        let legal = game.state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        match self {
            Self::Feed => select_card_with_policy(game, game.state.current_player, FeedAndLead),
            Self::Direct(net) => net.select_card_neural(game, &root.history, QHybrid),
            Self::FastDirect(net) => net.select_card(game, played_mask(root)),
            Self::Corrected(worlds) => root.best(&solve_pimc_rollout_stats_serial_with_policy(
                game,
                worlds,
                root.seed,
                FeedAndLead,
            )),
            Self::Search(search, worlds) => root.best(&search.solve(root, worlds).0),
        }
    }
}

fn played_mask(root: &Root) -> u64 {
    root.history.cards[..root.history.len]
        .iter()
        .fold(0, |mask, &card| {
            mask | (1 << canonical_card(card, root.game.state.trump))
        })
}

#[derive(Clone, Copy)]
enum SearchKind<'a> {
    Belief,
    Critic(&'a FastRolloutNet, &'a PerfectCriticNet),
    Fast(&'a FastRolloutNet),
}

#[derive(Clone, Copy)]
struct Search<'a> {
    net: &'a NeuralNet,
    beta: f64,
    kind: SearchKind<'a>,
}

impl Search<'_> {
    fn label(self) -> &'static str {
        match self.kind {
            SearchKind::Belief => "v2b Belief(FeedAndLead)",
            SearchKind::Critic(..) => "CriticDepth1PIMC",
            SearchKind::Fast(_) => "FastRolloutPIMC",
        }
    }

    fn solve(self, root: &Root, worlds: usize) -> (Vec<PimcMoveStats>, Iter3SearchDiag) {
        let (game, history, seed) = (&root.game, &root.history, root.seed);
        match self.kind {
            SearchKind::Belief => {
                let (stats, diag) = solve_belief_pimc_serial_with_diag(
                    self.net,
                    game,
                    history,
                    worlds,
                    seed,
                    self.beta,
                    1,
                    FeedAndLead,
                );
                let rollout_calls = stats.iter().map(|stat| u64::from(stat.worlds)).sum::<u64>()
                    * (39 - history.len as u64);
                (
                    stats,
                    Iter3SearchDiag {
                        ess: diag.ess,
                        unique_worlds: diag.unique_worlds,
                        total_worlds: u128::from(diag.total_worlds),
                        rollout_calls,
                        ..Iter3SearchDiag::default()
                    },
                )
            }
            SearchKind::Critic(rollout, critic) => solve_critic_depth1_pimc_serial_with_diag(
                self.net, rollout, critic, game, history, worlds, seed, self.beta,
            ),
            SearchKind::Fast(rollout) => solve_fast_rollout_pimc_serial_with_diag(
                self.net, rollout, game, history, worlds, seed, self.beta,
            ),
        }
    }
}

// The belief solver exposes ESS and the number of unique worlds. Replay its
// draws to measure peak normalized mass after merging identical deals, as in iter3.
fn belief_draws(net: &NeuralNet, root: &Root, worlds: usize) -> Vec<([u64; 4], f64)> {
    let observation = NeuralObservation::encode(&root.game, &root.history);
    let state = &root.game.state;
    let ego = state.current_player;
    let unknown: Vec<_> = cards(canonical_mask(
        observation.unseen_mask,
        (4 - state.trump) & 3,
    ))
    .collect();
    let sampler = ExactWorldSampler::new(
        ego,
        state.hands[ego as usize],
        &unknown,
        root.game.voids,
        root.history.remaining_hand_sizes().map(usize::from),
    )
    .expect("actual deal is a feasible world");
    let beliefs = net.forward_observation(&observation).belief_probs;
    let log_probs: [[f64; 3]; 40] = beliefs.map(|row| row.map(|p| f64::from(p.max(1e-4)).ln()));
    (0..worlds)
        .map(|index| {
            // Keep the draw index mapping in sync with pimc::world_seed.
            let mut seed = root
                .seed
                .wrapping_add((index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let hands = sampler.sample(&mut seed);
            let log_likelihood = unknown
                .iter()
                .map(|&card| {
                    let owner = hands
                        .iter()
                        .position(|hand| hand & (1 << card) != 0)
                        .unwrap();
                    let canon = canonical_card(card, state.trump) as usize;
                    log_probs[canon][usize::from(rel_seat(owner as u8, ego)) - 1]
                })
                .sum();
            (hands, log_likelihood)
        })
        .collect()
}

fn peak_weight(draws: &[([u64; 4], f64)], beta: f64) -> f64 {
    let max_ll = draws
        .iter()
        .map(|draw| draw.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = draws
        .iter()
        .map(|draw| (beta * (draw.1 - max_ll)).exp())
        .collect();
    let total = weights.iter().sum::<f64>();
    let mut mass = HashMap::new();
    for (&(hands, _), weight) in draws.iter().zip(weights) {
        *mass.entry(hands).or_insert(0.0) += weight / total;
    }
    mass.into_values().fold(0.0, f64::max)
}

#[derive(Clone, Copy)]
struct CachedPlay {
    game: SuecaSimulatorGame,
    gru: NeuralRolloutState,
    played: u64,
}

impl CachedPlay {
    fn new(game: SuecaSimulatorGame) -> Self {
        Self {
            game,
            gru: NeuralRolloutState::new(),
            played: 0,
        }
    }

    fn greedy(&self, net: &NeuralNet) -> u8 {
        net.select_card_fast(
            &self.gru.h[self.game.state.current_player as usize],
            &self.game,
            self.played,
            QHybrid,
        )
    }

    fn advance(&mut self, net: &NeuralNet, card: u8) {
        let (seat, trump, pos) = (
            self.game.state.current_player,
            self.game.state.trump,
            self.game.current_trick_len as u8,
        );
        play_legal(&mut self.game, card);
        if !self.game.state.is_terminal() {
            self.gru.step(net, card, seat, trump, pos);
        }
        self.played |= 1 << canonical_card(card, trump);
    }
}

fn population<'a>(net: &'a NeuralNet, id: usize, rng: &mut StdRng) -> [Player<'a>; 2] {
    let direct = Player::Direct(net);
    let corrected = Player::Corrected(POPULATION_WORLDS);
    let opponent = match id % 10 {
        0..=3 => return [direct, direct],
        4..=5 => corrected,
        6..=7 => return [corrected, corrected],
        _ => Player::Feed,
    };
    if rng.random_bool(0.5) {
        [opponent, direct]
    } else {
        [direct, opponent]
    }
}

struct Trajectory {
    roots: Vec<Root>,
    terminal: SuecaSimulatorGame,
}

fn mixed_trajectory(
    net: &NeuralNet,
    id: usize,
    seed: u64,
    samples: usize,
    last_trick: u8,
) -> Trajectory {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut root = Root {
        game: random_deal(&mut rng),
        history: PlayHistory::new(),
        seed: 0,
    };
    let players = population(net, id, &mut rng);
    let mut cache = players
        .iter()
        .any(|p| matches!(p, Player::Direct(_)))
        .then(|| CachedPlay::new(root.game));
    let mut roots = Vec::new();
    while !root.game.state.is_terminal() {
        root.seed = rng.random();
        if eligible(&root.game, last_trick) {
            roots.push(root);
        }
        let player = players[usize::from(root.game.state.current_player & 1)];
        let card = match player {
            Player::Direct(net) => cache.as_ref().unwrap().greedy(net),
            _ => player.select(&root),
        };
        root.advance(card);
        if let Some(cache) = &mut cache {
            cache.advance(net, card);
        }
    }
    roots.shuffle(&mut rng);
    roots.truncate(samples);
    roots.sort_unstable_by_key(|root| root.history.len);
    for root in &mut roots {
        root.seed = rng.random();
    }
    Trajectory {
        roots,
        terminal: root.game,
    }
}

#[derive(Clone, Copy)]
struct Format {
    magic: &'static [u8; 8],
    bytes: u32,
}

const ROLLOUT: Format = Format {
    magic: b"SUECRLD1",
    bytes: 212,
};
const CRITIC: Format = Format {
    magic: b"SUECCRT1",
    bytes: 44,
};

fn read_array<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

struct DatasetWriter {
    out: BufWriter<File>,
    format: Format,
    count: u32,
}

impl DatasetWriter {
    fn create(path: &Path, format: Format) -> io::Result<Self> {
        let mut out = BufWriter::new(File::create_new(path)?);
        out.write_all(format.magic)?;
        out.write_all(&1u32.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&format.bytes.to_le_bytes())?;
        Ok(Self {
            out,
            format,
            count: 0,
        })
    }

    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        assert_eq!(bytes.len(), self.format.bytes as usize);
        self.out.write_all(bytes)?;
        self.count += 1;
        Ok(())
    }

    fn finish(mut self) -> io::Result<u32> {
        self.out.seek(SeekFrom::Start(12))?;
        self.out.write_all(&self.count.to_le_bytes())?;
        self.out.flush()?;
        Ok(self.count)
    }
}

fn open_dataset(path: &Path, format: Format) -> io::Result<(BufReader<File>, u32)> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut input = BufReader::new(file);
    let magic = read_array::<8>(&mut input)?;
    let version = u32::from_le_bytes(read_array(&mut input)?);
    let count = u32::from_le_bytes(read_array(&mut input)?);
    let bytes = u32::from_le_bytes(read_array(&mut input)?);
    if &magic != format.magic
        || version != 1
        || bytes != format.bytes
        || count == 0
        || len != 20 + u64::from(count) * u64::from(bytes)
    {
        return Err(invalid(format!(
            "invalid dataset header or size in {}",
            path.display()
        )));
    }
    Ok((input, count))
}

#[derive(Debug, PartialEq)]
struct RolloutRecord {
    observation: NeuralObservation,
    target_card: u8,
    teacher_q: [f32; 40],
    deal_id: u32,
}

impl RolloutRecord {
    fn new(net: &NeuralNet, root: &Root, deal_id: u32) -> Self {
        let observation = NeuralObservation::encode(&root.game, &root.history);
        let prediction = net.forward(&root.game, &root.history);
        let late = root.game.state.trick_number >= 5;
        let primary = if late {
            &prediction.q_win_prob
        } else {
            &prediction.q_pts
        };
        let priority = |card: u8| {
            let i = usize::from(card);
            (primary[i], if late { prediction.q_pts[i] } else { 0.0 })
        };
        let target_card = cards(observation.legal_mask)
            .max_by(|&a, &b| {
                let (a_primary, a_secondary) = priority(a);
                let (b_primary, b_secondary) = priority(b);
                a_primary
                    .total_cmp(&b_primary)
                    .then_with(|| a_secondary.total_cmp(&b_secondary))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();
        let teacher_q = std::array::from_fn(|card| {
            if observation.legal_mask & (1 << card) != 0 {
                primary[card]
            } else {
                0.0
            }
        });
        Self {
            observation,
            target_card,
            teacher_q,
            deal_id,
        }
    }

    fn to_bytes(&self) -> [u8; ROLLOUT.bytes as usize] {
        let mut bytes = [0; ROLLOUT.bytes as usize];
        let mut out = bytes.as_mut_slice();
        let o = &self.observation;
        for mask in [o.ego_hand, o.played_mask, o.legal_mask, o.unseen_mask] {
            out.write_all(&mask.to_le_bytes()).unwrap();
        }
        out.write_all(&o.voids_rel).unwrap();
        out.write_all(&o.current_trick_cards).unwrap();
        out.write_all(&[
            o.current_trick_len,
            o.current_trick_winner_rel,
            o.trick_number,
            o.trick_points,
            o.own_score,
            o.opp_score,
            self.target_card,
            0,
            0,
        ])
        .unwrap();
        for q in self.teacher_q {
            out.write_all(&q.to_le_bytes()).unwrap();
        }
        out.write_all(&self.deal_id.to_le_bytes()).unwrap();
        assert!(out.is_empty());
        bytes
    }

    fn read(input: &mut impl Read) -> io::Result<Self> {
        let ego_hand = u64::from_le_bytes(read_array(input)?);
        let played_mask = u64::from_le_bytes(read_array(input)?);
        let legal_mask = u64::from_le_bytes(read_array(input)?);
        let unseen_mask = u64::from_le_bytes(read_array(input)?);
        let voids_rel = read_array(input)?;
        let current_trick_cards: [u8; 3] = read_array(input)?;
        let [
            current_trick_len,
            current_trick_winner_rel,
            trick_number,
            trick_points,
            own_score,
            opp_score,
            target_card,
            pad0,
            pad1,
        ] = read_array(input)?;
        let mut teacher_q = [0.0; 40];
        for q in &mut teacher_q {
            *q = f32::from_le_bytes(read_array(input)?);
        }
        let deal_id = u32::from_le_bytes(read_array(input)?);
        if (ego_hand | played_mask | legal_mask | unseen_mask) >> 40 != 0
            || current_trick_len > 3
            || current_trick_winner_rel > 4
            || current_trick_cards[..usize::from(current_trick_len)]
                .iter()
                .any(|&c| c >= 40)
            || target_card >= 40
            || legal_mask & (1 << target_card) == 0
            || pad0 != 0
            || pad1 != 0
        {
            return Err(invalid("invalid SUECRLD1 record"));
        }
        let observation = NeuralObservation {
            seq_len: 0,
            history_cards: [40; MAX_SEQ_LEN],
            history_seats: [4; MAX_SEQ_LEN],
            ego_hand,
            played_mask,
            legal_mask,
            unseen_mask,
            voids_rel,
            current_trick_cards,
            current_trick_len,
            current_trick_winner_rel,
            trick_number,
            trick_points,
            own_score,
            opp_score,
        };
        Ok(Self {
            observation,
            target_card,
            teacher_q,
            deal_id,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CriticRecord {
    hands_rel: [u64; 4],
    voids_rel: [u8; 4],
    leader_score: u8,
    opp_score: u8,
    completed_tricks: u8,
    final_leader_pts: u8,
    deal_id: u32,
}

impl CriticRecord {
    fn new(game: &SuecaSimulatorGame, terminal: &SuecaSimulatorGame, deal_id: u32) -> Self {
        let state = &game.state;
        let leader = state.current_player;
        let seats = std::array::from_fn::<_, 4, _>(|rel| usize::from((leader + 4 - rel as u8) & 3));
        let [even, odd] = [state.team_02_score, state.team_13_score];
        let (leader_score, opp_score) = if leader & 1 == 0 {
            (even, odd)
        } else {
            (odd, even)
        };
        Self {
            hands_rel: seats.map(|seat| canonical_mask(state.hands[seat], state.trump)),
            voids_rel: seats.map(|seat| {
                (0..4).fold(0, |mask, suit| {
                    mask | (((game.voids[seat] >> suit) & 1) << canonical_suit(suit, state.trump))
                })
            }),
            leader_score,
            opp_score,
            completed_tricks: state.trick_number,
            final_leader_pts: team_points(&terminal.state, leader),
            deal_id,
        }
    }

    fn to_bytes(&self) -> [u8; CRITIC.bytes as usize] {
        let mut bytes = [0; CRITIC.bytes as usize];
        let mut out = bytes.as_mut_slice();
        for hand in self.hands_rel {
            out.write_all(&hand.to_le_bytes()).unwrap();
        }
        out.write_all(&self.voids_rel).unwrap();
        out.write_all(&[
            self.leader_score,
            self.opp_score,
            self.completed_tricks,
            self.final_leader_pts,
        ])
        .unwrap();
        out.write_all(&self.deal_id.to_le_bytes()).unwrap();
        assert!(out.is_empty());
        bytes
    }

    fn read(input: &mut impl Read) -> io::Result<Self> {
        let mut hands_rel = [0; 4];
        for hand in &mut hands_rel {
            *hand = u64::from_le_bytes(read_array(input)?);
        }
        let voids_rel = read_array(input)?;
        let [leader_score, opp_score, completed_tricks, final_leader_pts] = read_array(input)?;
        let deal_id = u32::from_le_bytes(read_array(input)?);
        if hands_rel.iter().any(|hand| hand >> 40 != 0)
            || u16::from(leader_score) + u16::from(opp_score) > 120
            || completed_tricks >= 10
        {
            return Err(invalid("invalid SUECCRT1 record"));
        }
        Ok(Self {
            hands_rel,
            voids_rel,
            leader_score,
            opp_score,
            completed_tricks,
            final_leader_pts,
            deal_id,
        })
    }

    fn parity_output(&self, net: &PerfectCriticNet) -> sueca_solver::iter3::CriticOutput {
        // The serialized state is already ordered as seats 0, 3, 2, 1, with trump 0.
        let mut game = SuecaSimulatorGame::new(
            [
                self.hands_rel[0],
                self.hands_rel[3],
                self.hands_rel[2],
                self.hands_rel[1],
            ],
            0,
            0,
        );
        game.voids = [
            self.voids_rel[0],
            self.voids_rel[3],
            self.voids_rel[2],
            self.voids_rel[1],
        ];
        game.state.team_02_score = self.leader_score;
        game.state.team_13_score = self.opp_score;
        game.state.trick_number = self.completed_tricks;
        net.evaluate(&game)
    }
}

fn critic_deal(net: &NeuralNet, deal_id: u32, seed: u64, branches: usize) -> Vec<CriticRecord> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut main = CachedPlay::new(random_deal(&mut rng));
    let mut snapshots = Vec::new();
    let mut boundaries = Vec::with_capacity(9);
    while !main.game.state.is_terminal() {
        let card = main.greedy(net);
        if eligible(&main.game, 6) {
            snapshots.push((main, card));
        }
        main.advance(net, card);
        if main.game.current_trick_len == 0 && !main.game.state.is_terminal() {
            boundaries.push(main.game);
        }
    }

    let mut records: Vec<_> = boundaries
        .iter()
        .map(|game| CriticRecord::new(game, &main.game, deal_id))
        .collect();
    snapshots.shuffle(&mut rng);
    snapshots.truncate(branches);
    snapshots.sort_unstable_by_key(|(play, _)| {
        usize::from(play.game.state.trick_number) * 4 + play.game.current_trick_len
    });
    for (mut branch, greedy) in snapshots {
        let legal = branch.game.state.legal_moves() & !(1 << greedy);
        let index = rng.random_range(0..legal.count_ones());
        let alternative = cards(legal).nth(index as usize).unwrap();
        boundaries.clear();
        branch.advance(net, alternative);
        while !branch.game.state.is_terminal() {
            if branch.game.current_trick_len == 0 && boundaries.len() < 3 {
                boundaries.push(branch.game);
            }
            let card = branch.greedy(net);
            branch.advance(net, card);
        }
        records.extend(
            boundaries
                .iter()
                .map(|game| CriticRecord::new(game, &branch.game, deal_id)),
        );
    }
    records
}

fn write_splits<const N: usize>(
    paths: [PathBuf; 2],
    splits: [Range<usize>; 2],
    format: Format,
    seed: u64,
    max_records_per_deal: usize,
    generate: impl Fn(usize, u64) -> Vec<[u8; N]> + Sync,
) -> io::Result<()> {
    for split in &splits {
        validate_record_count(split.len(), max_records_per_deal)?;
    }
    let [mut train, mut val] = create_pair(&paths, format)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let start = Instant::now();
    for (split, writer) in splits.into_iter().zip([&mut train, &mut val]) {
        for_each_deal_batch(split, &mut rng, &generate, |records| {
            for record in records {
                writer.write(&record)?;
            }
            Ok(())
        })?;
    }
    println!(
        "Wrote {} train and {} validation {} records | seed={seed}",
        train.finish()?,
        val.finish()?,
        String::from_utf8_lossy(format.magic)
    );
    eprintln!(
        "Data generation | {:.3}s wall clock",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn for_each_deal_batch<T: Send>(
    range: Range<usize>,
    rng: &mut StdRng,
    generate: impl Fn(usize, u64) -> T + Sync,
    mut consume: impl FnMut(T) -> io::Result<()>,
) -> io::Result<()> {
    for first in (range.start..range.end).step_by(DEAL_BATCH) {
        let seeds: Vec<u64> = (first..(first + DEAL_BATCH).min(range.end))
            .map(|_| rng.random())
            .collect();
        let batch: Vec<_> = seeds
            .par_iter()
            .enumerate()
            .map(|(i, &seed)| generate(first + i, seed))
            .collect();
        for deal in batch {
            consume(deal)?;
        }
    }
    Ok(())
}

fn create_pair(paths: &[PathBuf; 2], format: Format) -> io::Result<[DatasetWriter; 2]> {
    if paths[0] == paths[1] {
        return Err(invalid("output paths must be distinct"));
    }
    // Check both paths before opening either so a known collision cannot leave a partial pair.
    for path in paths {
        match path.symlink_metadata() {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    path.display().to_string(),
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok([
        DatasetWriter::create(&paths[0], format)?,
        DatasetWriter::create(&paths[1], format)?,
    ])
}

fn validate_record_count(deals: usize, max_records_per_deal: usize) -> io::Result<()> {
    if !deals
        .checked_mul(max_records_per_deal)
        .is_some_and(|count| u32::try_from(count).is_ok())
    {
        return Err(invalid("potential record count exceeds u32"));
    }
    Ok(())
}

type Deal = (SuecaSimulatorGame, u64);
type MatchMetrics = [f64; 4];

fn locked_deals(rng: &mut StdRng, count: usize) -> Vec<Deal> {
    (0..count)
        .map(|_| (random_deal(rng), rng.random()))
        .collect()
}

#[derive(Default)]
struct DealMean {
    count: usize,
    mean: f64,
    m2: f64,
}

impl DealMean {
    fn add(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn summary(&self, scale: f64) -> String {
        let n = self.count as f64;
        let se = (self.m2.max(0.0) / ((n - 1.0) * n)).sqrt();
        interval(self.mean, se, self.count, scale)
    }
}

fn interval(mean: f64, se: f64, clusters: usize, scale: f64) -> String {
    let mean = scale * mean;
    match clusters {
        0 => "n/a".to_owned(),
        1 => format!("{mean:.6} [n/a]"),
        _ => {
            let half = 1.96 * scale * se;
            format!("{mean:.6} [{:.6}, {:.6}]", mean - half, mean + half)
        }
    }
}

#[derive(Default)]
struct DecisionTiming {
    count: usize,
    elapsed: Duration,
}

impl DecisionTiming {
    fn add(&mut self, other: Self) {
        self.count += other.count;
        self.elapsed += other.elapsed;
    }
}

fn play_match(
    (game, seed): Deal,
    players: [Player<'_>; 2],
    orientation: u8,
    measure: bool,
) -> (MatchMetrics, DecisionTiming) {
    let mut root = Root {
        game,
        history: PlayHistory::new(),
        seed,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut timing = DecisionTiming::default();
    while !root.game.state.is_terminal() {
        let team = (root.game.state.current_player ^ orientation) & 1;
        root.seed = rng.random();
        let start = (measure && team == 0 && !root.game.state.legal_moves().is_power_of_two())
            .then(Instant::now);
        let card = players[usize::from(team)].select(&root);
        if let Some(start) = start {
            timing.elapsed += start.elapsed();
            timing.count += 1;
        }
        root.advance(card);
    }
    let points = team_points(&root.game.state, orientation);
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    (
        [
            f64::from(points),
            win,
            win - loss,
            f64::from(net_match_points(points)),
        ],
        timing,
    )
}

fn matchup(
    deals: &[Deal],
    label: &str,
    players: [Player<'_>; 2],
    measure: bool,
    out: &mut impl Write,
) -> io::Result<f64> {
    let start = Instant::now();
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| {
            let [(a, mut timing), (b, timing_b)] =
                [0, 1].map(|orientation| play_match(deal, players, orientation, measure));
            timing.add(timing_b);
            (
                std::array::from_fn::<_, 4, _>(|i| (a[i] + b[i]) / 2.0),
                timing,
            )
        })
        .collect();
    let mut means = std::array::from_fn::<_, 4, _>(|_| DealMean::default());
    let mut timing = DecisionTiming::default();
    for (outcome, pair_timing) in outcomes {
        for (mean, value) in means.iter_mut().zip(outcome) {
            mean.add(value);
        }
        timing.add(pair_timing);
    }
    writeln!(out, "{label} ({} paired deals)", deals.len())?;
    for ((metric, scale, unit), estimate) in [
        ("Card points", 1.0, ""),
        ("Strict wins", 100.0, "%"),
        ("Win margin", 100.0, "pp"),
        ("Net match points", 1.0, ""),
    ]
    .into_iter()
    .zip(&means)
    {
        writeln!(out, "  {metric:<17} {}{unit}", estimate.summary(scale))?;
    }
    if measure {
        let ms = 1000.0 * timing.elapsed.as_secs_f64() / timing.count as f64;
        eprintln!(
            "{label} | {} challenger non-forced decisions | {ms:.6} mean ms/decision | {:.3}s wall clock",
            timing.count,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(means[2].mean)
}

struct Diagnostics<const N: usize> {
    sum: [f64; N],
    count: usize,
}

impl<const N: usize> Diagnostics<N> {
    fn new() -> Self {
        Self {
            sum: [0.0; N],
            count: 0,
        }
    }

    fn add(&mut self, values: [f64; N]) {
        for (sum, value) in self.sum.iter_mut().zip(values) {
            *sum += value;
        }
        self.count += 1;
    }

    fn mean(&self) -> [f64; N] {
        self.sum.map(|sum| sum / self.count as f64)
    }
}

fn belief_player(net: &NeuralNet, worlds: usize, beta: f64) -> Player<'_> {
    Player::Search(
        Search {
            net,
            beta,
            kind: SearchKind::Belief,
        },
        worlds,
    )
}

fn beta_sweep(
    v1: &NeuralNet,
    v2b: &NeuralNet,
    count: usize,
    worlds: usize,
    seed: u64,
) -> io::Result<()> {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let deals = locked_deals(&mut rng, count);
    println!("Beta sweep | seed={seed} | worlds={worlds}");
    println!("Both seat orientations per deal. Deal-clustered normal 95% confidence intervals.");
    let mut best = [0.0; 2];
    let mut out = io::stdout().lock();
    for ((name, net), chosen) in [("v1", v1), ("v2b", v2b)].into_iter().zip(&mut best) {
        let mut best_margin = f64::NEG_INFINITY;
        for beta in BETAS {
            let label = format!("{name} beta={beta:.2} vs Corrected PIMC");
            let margin = matchup(
                &deals,
                &label,
                [belief_player(net, worlds, beta), Player::Corrected(worlds)],
                false,
                &mut out,
            )?;
            if margin > best_margin {
                best_margin = margin;
                *chosen = beta;
            }
        }
    }

    let diagnostic_deals = locked_deals(&mut rng, 500);
    for (label, player) in [
        ("v2b QHybrid", Player::Direct(v2b)),
        ("Corrected PIMC(32)", Player::Corrected(32)),
    ] {
        beta_diagnostics(v2b, &diagnostic_deals, label, player, worlds, &mut out)?;
    }
    let [v1_beta, v2b_beta] = best;
    matchup(
        &deals,
        &format!("v2b beta={v2b_beta:.2} vs v1 beta={v1_beta:.2}"),
        [
            belief_player(v2b, worlds, v2b_beta),
            belief_player(v1, worlds, v1_beta),
        ],
        false,
        &mut out,
    )?;
    eprintln!(
        "Beta sweep | {:.3}s wall clock",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn beta_diagnostics(
    net: &NeuralNet,
    deals: &[Deal],
    label: &str,
    player: Player<'_>,
    worlds: usize,
    out: &mut impl Write,
) -> io::Result<()> {
    let roots: Vec<_> = deals
        .par_iter()
        .map(|&(game, seed)| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut root = Root {
                game,
                history: PlayHistory::new(),
                seed,
            };
            let mut values = Vec::new();
            while !root.game.state.is_terminal() {
                root.seed = rng.random();
                if eligible(&root.game, 8) {
                    let trick = root.game.state.trick_number;
                    let phase = match trick {
                        0..=2 => 0,
                        3..=4 => 1,
                        _ => 2,
                    };
                    let draws = belief_draws(net, &root, worlds);
                    let mut baseline_card = 40;
                    let rows = BETAS.map(|beta| {
                        let search = Search {
                            net,
                            beta,
                            kind: SearchKind::Belief,
                        };
                        let (stats, diag) = search.solve(&root, worlds);
                        let card = root.best(&stats);
                        if beta == 0.0 {
                            baseline_card = card;
                        }
                        [
                            diag.ess,
                            diag.ess / worlds as f64,
                            peak_weight(&draws, beta),
                            diag.unique_worlds as f64,
                            f64::from(card != baseline_card),
                        ]
                    });
                    values.push((phase, rows));
                }
                root.advance(player.select(&root));
            }
            values
        })
        .collect();
    let mut groups = BETAS.map(|_| std::array::from_fn::<_, 4, _>(|_| Diagnostics::new()));
    for (phase, rows) in roots.into_iter().flatten() {
        for (group, row) in groups.iter_mut().zip(rows) {
            group[phase].add(row);
            group[3].add(row);
        }
    }
    writeln!(
        out,
        "Belief diagnostics on {label} self-play ({} deals)",
        deals.len()
    )?;
    for (beta, phases) in BETAS.into_iter().zip(groups) {
        for (phase, group) in ["Early", "Mid", "Late", "Overall"].into_iter().zip(phases) {
            let [ess, fraction, peak, unique, change] = group.mean();
            writeln!(
                out,
                "  beta={beta:.2} {phase:<7} roots={} ESS={ess:.6} ESS/worlds={fraction:.6} max_weight={peak:.6} unique_worlds={unique:.6} action_change_rate={change:.6}",
                group.count
            )?;
        }
    }
    Ok(())
}

fn mixed_roots(
    net: &NeuralNet,
    rng: &mut StdRng,
    count: usize,
    last_trick: u8,
) -> Vec<(usize, Root)> {
    let mut roots = Vec::with_capacity(count);
    let mut first = 0;
    while roots.len() < count {
        let batch_size = (count - roots.len()).div_ceil(8).clamp(1, DEAL_BATCH);
        let seeds: Vec<u64> = (0..batch_size).map(|_| rng.random()).collect();
        let batch: Vec<_> = seeds
            .par_iter()
            .enumerate()
            .map(|(i, &seed)| mixed_trajectory(net, first + i, seed, 8, last_trick).roots)
            .collect();
        for (i, deal) in batch.into_iter().enumerate() {
            let remaining = count - roots.len();
            roots.extend(
                deal.into_iter()
                    .take(remaining)
                    .map(|root| (first + i, root)),
            );
        }
        first += batch_size;
    }
    roots
}

fn latency_report(label: &str, durations: &mut [Duration], elapsed: Duration) -> f64 {
    durations.sort_unstable();
    let n = durations.len();
    let ms = |duration: Duration| 1000.0 * duration.as_secs_f64();
    let percentile = |p: usize| ms(durations[(n * p).div_ceil(100) - 1]);
    let mean = ms(durations.iter().sum()) / n as f64;
    let rate = n as f64 / elapsed.as_secs_f64();
    eprintln!(
        "{label} | {n} roots | {rate:.3} records/s | ms/decision mean={mean:.6} p50={:.6} p95={:.6}",
        percentile(50),
        percentile(95)
    );
    mean
}

fn throughput(search: Search<'_>, roots: &[(usize, Root)], worlds: usize) -> f64 {
    let label = format!("{}({worlds})", search.label());
    let start = Instant::now();
    let (mut durations, mut diags): (Vec<_>, Vec<_>) = roots
        .par_iter()
        .map(|(_, root)| {
            let start = Instant::now();
            let (stats, diag) = search.solve(root, worlds);
            let card = root.best(&stats);
            std::hint::black_box(card);
            (start.elapsed(), diag)
        })
        .unzip();
    let mean = latency_report(&label, &mut durations, start.elapsed());
    if matches!(search.kind, SearchKind::Belief) {
        diags
            .par_iter_mut()
            .zip(roots.par_iter())
            .for_each(|(diag, (_, root))| {
                diag.max_weight = peak_weight(&belief_draws(search.net, root, worlds), search.beta);
            });
    }
    let mut values = Diagnostics::new();
    for diag in diags {
        values.add([
            diag.ess,
            diag.max_weight,
            diag.unique_worlds as f64,
            diag.rollout_calls as f64,
            diag.critic_calls as f64,
        ]);
    }
    let [ess, max_weight, unique, rollouts, critics] = values.mean();
    println!(
        "{label} | roots={} ESS={ess:.6} max_weight={max_weight:.6} unique_worlds={unique:.6} rollout_calls={rollouts:.6} critic_calls={critics:.6}",
        values.count
    );
    mean
}

fn calibration_time(search: Search<'_>, roots: &[(usize, Root)], worlds: usize) -> f64 {
    let player = Player::Search(search, worlds);
    let start = Instant::now();
    let mut times: Vec<_> = roots
        .par_iter()
        .map(|(_, root)| {
            let start = Instant::now();
            std::hint::black_box(player.select(root));
            start.elapsed()
        })
        .collect();
    latency_report(
        &format!("Calibration {}({worlds})", search.label()),
        &mut times,
        start.elapsed(),
    )
}

#[derive(Clone, Copy)]
enum TrickWinner {
    Ego,
    Partner,
    Opponent,
}

fn actual_winner(net: &NeuralNet, mut play: CachedPlay, card: u8) -> TrickWinner {
    let ego = play.game.state.current_player;
    play.advance(net, card);
    while play.game.current_trick_len != 0 {
        play.advance(net, play.greedy(net));
    }
    match rel_seat(play.game.state.current_player, ego) {
        0 => TrickWinner::Ego,
        2 => TrickWinner::Partner,
        _ => TrickWinner::Opponent,
    }
}

struct Regret {
    late: bool,
    values: [f64; 4],
    best_winner: TrickWinner,
    old_winner: TrickWinner,
    strong_hand: bool,
}

fn mechanism_root(net: &NeuralNet, root: &Root, searches: [Search<'_>; 3], beta: f64) -> Regret {
    let worlds = 16;
    let (game, history, seed) = (&root.game, &root.history, root.seed);
    let truth = solve_neural_rollout_pimc_serial(net, game, history, worlds, seed, beta, QHybrid);
    let best = root.best(&truth);
    let old = solve_neural_depth1_pimc_serial(net, game, history, worlds, seed, beta, QHybrid);
    let old_card = root.best(&old);
    let [belief, critic, fast] = searches.map(|search| root.best(&search.solve(root, worlds).0));
    let late = game.state.trick_number >= 5;
    let value = |card| {
        let s = truth.iter().find(|s| s.card == card).unwrap();
        if late { s.strict_win_prob } else { s.points_ev }
    };
    let best_value = value(best);
    let actual = CachedPlay {
        game: *game,
        gru: NeuralRolloutState::from_history(net, history, game.state.trump),
        played: played_mask(root),
    };
    let points: u8 = cards(game.state.hands[game.state.current_player as usize])
        .map(|card| CARD_POINTS[usize::from(card)])
        .sum();
    Regret {
        late,
        values: [old_card, critic, fast, belief].map(|card| (best_value - value(card)).max(0.0)),
        best_winner: actual_winner(net, actual, best),
        old_winner: actual_winner(net, actual, old_card),
        strong_hand: points >= 15,
    }
}

fn clustered_regret<T>(
    roots: &[(usize, Regret)],
    metric: impl Fn(&Regret) -> Option<f64>,
    scale: f64,
    label: T,
) where
    T: std::fmt::Display,
{
    let mut clusters: Vec<(usize, f64, usize)> = Vec::new();
    for (id, root) in roots {
        if let Some(value) = metric(root) {
            if let Some((_, sum, count)) = clusters.last_mut().filter(|(last, ..)| last == id) {
                *sum += value;
                *count += 1;
            } else {
                clusters.push((*id, value, 1));
            }
        }
    }
    let n: usize = clusters.iter().map(|cluster| cluster.2).sum();
    let mean = clusters.iter().map(|cluster| cluster.1).sum::<f64>() / n as f64;
    // The per-deal residual accounts for unequal numbers of qualifying roots per deal.
    let rss = clusters
        .iter()
        .map(|&(_, sum, count)| (sum - count as f64 * mean).powi(2))
        .sum::<f64>();
    let g = clusters.len() as f64;
    let se = (rss * g / (g - 1.0)).sqrt() / n as f64;
    println!(
        "  {label} | roots={n} deals={} | {}",
        clusters.len(),
        interval(mean, se, clusters.len(), scale)
    );
}

fn mechanism_check(net: &NeuralNet, rng: &mut StdRng, searches: [Search<'_>; 3], beta: f64) {
    let start = Instant::now();
    let roots = mixed_roots(net, rng, 2048, 6);
    let regrets: Vec<_> = roots
        .par_iter()
        .map(|(id, root)| (*id, mechanism_root(net, root, searches, beta)))
        .collect();
    println!("Stage 2 — ground-truth regret (16 worlds)");
    for (index, label) in ["OldDepth1", "CriticDepth1", "FastRollout", "Belief"]
        .into_iter()
        .enumerate()
    {
        clustered_regret(
            &regrets,
            |root| (!root.late).then_some(root.values[index]),
            1.0,
            format_args!("{label} early card points"),
        );
        clustered_regret(
            &regrets,
            |root| root.late.then_some(root.values[index]),
            100.0,
            format_args!("{label} late strict wins (pp)"),
        );
    }
    let strata: [(&str, fn(&Regret) -> bool); 7] = [
        ("Overall", |_| true),
        (
            "Non-ego winner (ground-truth best or OldDepth1 move)",
            |r| {
                !matches!(r.best_winner, TrickWinner::Ego)
                    || !matches!(r.old_winner, TrickWinner::Ego)
            },
        ),
        ("Ground-truth best winner ego", |r| {
            matches!(r.best_winner, TrickWinner::Ego)
        }),
        ("Ground-truth best winner partner", |r| {
            matches!(r.best_winner, TrickWinner::Partner)
        }),
        ("Ground-truth best winner opponent", |r| {
            matches!(r.best_winner, TrickWinner::Opponent)
        }),
        ("Ego hand points >= 15", |r| r.strong_hand),
        ("Ego hand points < 15", |r| !r.strong_hand),
    ];
    println!("OldDepth1 minus CriticDepth1 paired deal-clustered 95% intervals");
    for (label, keep) in strata {
        let difference = |r: &Regret| r.values[0] - r.values[1];
        clustered_regret(
            &regrets,
            |r| {
                keep(r).then(|| {
                    if r.late {
                        difference(r)
                    } else {
                        difference(r) / 120.0
                    }
                })
            },
            100.0,
            format_args!("{label}, pooled (percentage of objective range)"),
        );
        clustered_regret(
            &regrets,
            |r| (keep(r) && !r.late).then(|| difference(r)),
            1.0,
            format_args!("{label}, early card points"),
        );
        clustered_regret(
            &regrets,
            |r| (keep(r) && r.late).then(|| difference(r)),
            100.0,
            format_args!("{label}, late strict wins (pp)"),
        );
    }
    eprintln!("Stage 2 | {:.3}s wall clock", start.elapsed().as_secs_f64());
}

fn pilot(
    net: &NeuralNet,
    rollout: &FastRolloutNet,
    critic: &PerfectCriticNet,
    worlds: usize,
    beta: f64,
    seed: u64,
) -> io::Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let searches = [
        SearchKind::Belief,
        SearchKind::Critic(rollout, critic),
        SearchKind::Fast(rollout),
    ]
    .map(|kind| Search { net, beta, kind });
    let baseline = Player::Search(searches[0], BASELINE_WORLDS);
    let out = &mut io::stdout();
    writeln!(
        out,
        "Pilot | seed={seed} | challenger worlds={worlds} | beta={beta:.4}"
    )?;
    writeln!(
        out,
        "Both seat orientations per deal. Deal-clustered normal 95% confidence intervals."
    )?;
    let direct = locked_deals(&mut rng, 1000);
    for (label, opponent) in [
        ("FeedAndLead", Player::Feed),
        ("v2b Direct", Player::Direct(net)),
    ] {
        matchup(
            &direct,
            &format!("FastRolloutNet vs {label}"),
            [Player::FastDirect(rollout), opponent],
            false,
            out,
        )?;
    }

    writeln!(out, "Stage 1 — throughput and diagnostics")?;
    let roots = mixed_roots(net, &mut rng, 4096, 8);
    let [baseline_ms, critic_ms, fast_ms] = std::array::from_fn(|i| {
        throughput(
            searches[i],
            &roots,
            if i == 0 { BASELINE_WORLDS } else { worlds },
        )
    });
    mechanism_check(net, &mut rng, searches, beta);

    writeln!(out, "Stage 3 — teacher strength")?;
    let teacher_deals = locked_deals(&mut rng, 1500);
    for (search, ms) in [(searches[1], critic_ms), (searches[2], fast_ms)] {
        let name = search.label();
        matchup(
            &teacher_deals,
            &format!("{name}({worlds}) vs v2b Belief128"),
            [Player::Search(search, worlds), baseline],
            true,
            out,
        )?;

        if (ms / baseline_ms - 1.0).abs() <= 0.05 {
            eprintln!("{name}({worlds}) is within 5% of baseline mean latency");
            continue;
        }
        let mut matched =
            ((BASELINE_WORLDS as f64 * baseline_ms / ms).round() as usize).clamp(4, 512);
        let calibration = &roots[..512];
        let mut verified_ms = calibration_time(search, calibration, matched);
        if (verified_ms / baseline_ms - 1.0).abs() > 0.05 {
            let adjusted =
                ((matched as f64 * baseline_ms / verified_ms).round() as usize).clamp(4, 512);
            if adjusted != matched {
                matched = adjusted;
                verified_ms = calibration_time(search, calibration, matched);
            }
        }
        let error = 100.0 * (verified_ms / baseline_ms - 1.0);
        eprintln!("{name}({matched}) calibrated latency difference: {error:+.2}% vs v2b Belief128");
        matchup(
            &teacher_deals,
            &format!("Matched compute | {name}({matched}) vs v2b Belief128"),
            [Player::Search(search, matched), baseline],
            true,
            &mut io::stderr(),
        )?;
    }
    Ok(())
}

fn generate_matched(
    search: Search<'_>,
    paths: [PathBuf; 2],
    deals: usize,
    samples: usize,
    worlds: usize,
    seed: u64,
) -> io::Result<()> {
    validate_record_count(deals, samples.min(36))?;
    let [mut control, mut treatment] = create_pair(&paths, dataset::MATCHED_FORMAT)?;
    let start = Instant::now();
    let baseline = Search {
        kind: SearchKind::Belief,
        ..search
    };
    let mut rng = StdRng::seed_from_u64(seed);
    for_each_deal_batch(
        0..deals,
        &mut rng,
        |id, seed| {
            let trajectory = mixed_trajectory(search.net, id, seed, samples, 8);
            trajectory
                .roots
                .into_iter()
                .map(|root| {
                    let points =
                        team_points(&trajectory.terminal.state, root.game.state.current_player);
                    [baseline, search].map(|arm| {
                        dataset::matched_record(
                            &root.game,
                            &root.history,
                            points,
                            arm.solve(&root, worlds).0,
                        )
                    })
                })
                .collect::<Vec<_>>()
        },
        |pairs| {
            for [a, b] in pairs {
                control.write(&a)?;
                treatment.write(&b)?;
            }
            Ok(())
        },
    )?;
    let count = control.finish()?;
    assert_eq!(treatment.finish()?, count);
    println!(
        "Wrote {count} matched SUECADS1 records per file from {deals} deals | mode={} | worlds={worlds} | beta={:.4} | seed={seed}",
        search.label(),
        search.beta
    );
    eprintln!(
        "Matched generation | {:.3}s wall clock",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parity_rollout(net: &FastRolloutNet, path: &Path) -> io::Result<()> {
    let (mut input, count) = open_dataset(path, ROLLOUT)?;
    for i in 0..count.min(8) {
        let record = RolloutRecord::read(&mut input)?;
        let logits = net.forward_state(&record.observation.state_features());
        let choice = cards(record.observation.legal_mask)
            .reduce(|a, b| {
                if logits[b as usize] > logits[a as usize] {
                    b
                } else {
                    a
                }
            })
            .unwrap();
        println!(
            "{}",
            serde_json::json!({"record": i, "logits0_4": &logits[..4], "choice": choice})
        );
    }
    Ok(())
}

fn parity_critic(net: &PerfectCriticNet, path: &Path) -> io::Result<()> {
    let (mut input, count) = open_dataset(path, CRITIC)?;
    for i in 0..count.min(8) {
        let value = CriticRecord::read(&mut input)?.parity_output(net);
        println!(
            "{}",
            serde_json::json!({"record": i,
            "probs": [value.win_prob, value.tie_prob, value.loss_prob],
            "pts_ev": value.points_ev, "mp_ev": value.match_points_ev})
        );
    }
    Ok(())
}

const USAGE: &str = "usage:
  neural_iter3 beta-sweep <v1_weights> <v2b_weights> [deals=1500] [worlds=128] [seed=20261301]
  neural_iter3 gen-rollout-data <v2b_weights> <train_out.bin> <val_out.bin> [train_deals=80000] [val_deals=5000] [samples_per_deal=8] [seed=20261302]
  neural_iter3 gen-critic-data <v2b_weights> <train_out.bin> <val_out.bin> [train_deals=80000] [val_deals=5000] [branches_per_deal=4] [seed=20261303]
  neural_iter3 parity-rollout <weights> <dataset>
  neural_iter3 parity-critic <weights> <dataset>
  neural_iter3 pilot <v2b_weights> <rollout_weights> <critic_weights> [worlds=128] [beta=0.50] [seed=20261304]
  neural_iter3 generate-matched <v2b_weights> <rollout_weights> <critic_weights> <control_out.bin> <treatment_out.bin> [deals=80000] [samples=8] [worlds=128] [beta=0.50] [mode=critic|fast_rollout] [seed=20261305]";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

struct Args(std::iter::Skip<std::env::ArgsOs>);

impl Args {
    fn path(&mut self, name: &str) -> io::Result<PathBuf> {
        self.0
            .next()
            .map(PathBuf::from)
            .ok_or_else(|| invalid(format!("missing {name}\n{USAGE}")))
    }

    fn number<T: std::str::FromStr>(&mut self, name: &str, default: T) -> io::Result<T> {
        self.0.next().map_or(Ok(default), |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| invalid(format!("invalid {name}")))
        })
    }

    fn positive(&mut self, name: &str, default: u32) -> io::Result<usize> {
        let value = self.number(name, default)?;
        if value == 0 {
            return Err(invalid(format!("{name} must be positive")));
        }
        Ok(value as usize)
    }

    fn beta(&mut self) -> io::Result<f64> {
        let value = self.number("beta", 0.50_f64)?;
        if value.is_finite() && value >= 0.0 {
            Ok(value)
        } else {
            Err(invalid("beta must be finite and nonnegative"))
        }
    }

    fn finish(mut self) -> io::Result<()> {
        if self.0.next().is_some() {
            Err(invalid(format!("unexpected argument\n{USAGE}")))
        } else {
            Ok(())
        }
    }
}

fn deal_splits(train: usize, val: usize) -> io::Result<[Range<usize>; 2]> {
    let end = train
        .checked_add(val)
        .filter(|&end| u32::try_from(end).is_ok())
        .ok_or_else(|| invalid("combined deal count exceeds u32"))?;
    Ok([0..train, train..end])
}

fn main() -> io::Result<()> {
    let mut args = Args(std::env::args_os().skip(1));
    let subcommand = args.0.next();
    match subcommand.as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("beta-sweep") => {
            let v1 = args.path("v1_weights")?;
            let v2b = args.path("v2b_weights")?;
            let deals = args.positive("deals", 1500)?;
            let worlds = args.positive("worlds", 128)?;
            let seed = args.number("seed", 20_261_301_u64)?;
            args.finish()?;
            beta_sweep(
                &NeuralNet::load(v1)?,
                &NeuralNet::load(v2b)?,
                deals,
                worlds,
                seed,
            )
        }
        Some(command @ ("gen-rollout-data" | "gen-critic-data")) => {
            let is_rollout = command == "gen-rollout-data";
            let weights = args.path("v2b_weights")?;
            let paths = [args.path("train_out.bin")?, args.path("val_out.bin")?];
            let train = args.positive("train_deals", 80_000)?;
            let val = args.positive("val_deals", 5000)?;
            let splits = deal_splits(train, val)?;
            let samples = if is_rollout {
                args.positive("samples_per_deal", 8)?
            } else {
                args.number::<u32>("branches_per_deal", 4)? as usize
            };
            let seed = args.number(
                "seed",
                if is_rollout {
                    20_261_302_u64
                } else {
                    20_261_303
                },
            )?;
            args.finish()?;
            let net = NeuralNet::load(weights)?;
            if is_rollout {
                write_splits(paths, splits, ROLLOUT, seed, samples.min(36), |id, seed| {
                    mixed_trajectory(&net, id, seed, samples, 8)
                        .roots
                        .iter()
                        .map(|root| RolloutRecord::new(&net, root, id as u32).to_bytes())
                        .collect()
                })
            } else {
                write_splits(
                    paths,
                    splits,
                    CRITIC,
                    seed,
                    9 + 3 * samples.min(28),
                    |id, seed| {
                        critic_deal(&net, id as u32, seed, samples)
                            .iter()
                            .map(CriticRecord::to_bytes)
                            .collect()
                    },
                )
            }
        }
        Some(command @ ("parity-rollout" | "parity-critic")) => {
            let weights = args.path("weights")?;
            let dataset = args.path("dataset")?;
            args.finish()?;
            if command == "parity-rollout" {
                parity_rollout(&FastRolloutNet::load(weights)?, &dataset)
            } else {
                parity_critic(&PerfectCriticNet::load(weights)?, &dataset)
            }
        }
        Some(command @ ("pilot" | "generate-matched")) => {
            let v2b_weights = args.path("v2b_weights")?;
            let rollout_weights = args.path("rollout_weights")?;
            let critic_weights = args.path("critic_weights")?;
            if command == "pilot" {
                let worlds = args.positive("worlds", 128)?;
                let beta = args.beta()?;
                let seed = args.number("seed", 20_261_304_u64)?;
                args.finish()?;
                pilot(
                    &NeuralNet::load(v2b_weights)?,
                    &FastRolloutNet::load(rollout_weights)?,
                    &PerfectCriticNet::load(critic_weights)?,
                    worlds,
                    beta,
                    seed,
                )
            } else {
                let paths = [
                    args.path("control_out.bin")?,
                    args.path("treatment_out.bin")?,
                ];
                let deals = args.positive("deals", 80_000)?;
                let samples = args.positive("samples", 8)?;
                let worlds = args.positive("worlds", 128)?;
                let beta = args.beta()?;
                let mode = args.0.next().unwrap_or_else(|| OsString::from("critic"));
                let seed = args.number("seed", 20_261_305_u64)?;
                args.finish()?;
                let net = NeuralNet::load(v2b_weights)?;
                let rollout = FastRolloutNet::load(rollout_weights)?;
                let critic;
                let kind = match mode.to_str() {
                    Some("critic") => {
                        critic = PerfectCriticNet::load(critic_weights)?;
                        SearchKind::Critic(&rollout, &critic)
                    }
                    Some("fast_rollout") => SearchKind::Fast(&rollout),
                    _ => return Err(invalid("mode must be critic or fast_rollout")),
                };
                generate_matched(
                    Search {
                        net: &net,
                        beta,
                        kind,
                    },
                    paths,
                    deals,
                    samples,
                    worlds,
                    seed,
                )
            }
        }
        Some("compare-critics") => {
            let net_a = NeuralNet::load(args.path("net_a")?)?;
            let roll_a = FastRolloutNet::load(args.path("rollout_a")?)?;
            let crit_a = PerfectCriticNet::load(args.path("critic_a")?)?;
            let net_b = NeuralNet::load(args.path("net_b")?)?;
            let roll_b = FastRolloutNet::load(args.path("rollout_b")?)?;
            let crit_b = PerfectCriticNet::load(args.path("critic_b")?)?;
            let deals_count = args.positive("deals", 3_000)?;
            let worlds = args.positive("worlds", 128)?;
            let beta = args.beta()?;
            let seed = args.number("seed", 20_261_405_u64)?;
            args.finish()?;
            let mut rng = StdRng::seed_from_u64(seed);
            let deals = locked_deals(&mut rng, deals_count);
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Compare critics | seed={seed} | worlds={worlds} | beta={beta:.4}"
            )?;
            writeln!(
                out,
                "Both seat orientations per deal. Deal-clustered normal 95% confidence intervals."
            )?;
            let critic_a = Player::Search(
                Search {
                    net: &net_a,
                    beta,
                    kind: SearchKind::Critic(&roll_a, &crit_a),
                },
                worlds,
            );
            let critic_b = Player::Search(
                Search {
                    net: &net_b,
                    beta,
                    kind: SearchKind::Critic(&roll_b, &crit_b),
                },
                worlds,
            );
            matchup(
                &deals,
                "CriticA vs CriticB",
                [critic_a, critic_b],
                true,
                &mut out,
            )?;
            matchup(
                &deals,
                "CriticA vs NetA Belief(FeedAndLead)",
                [critic_a, belief_player(&net_a, worlds, beta)],
                true,
                &mut out,
            )?;
            matchup(
                &deals,
                "RolloutA vs NetA Direct",
                [Player::FastDirect(&roll_a), Player::Direct(&net_a)],
                false,
                &mut out,
            )?;
            Ok(())
        }
        _ => Err(invalid(USAGE)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_solver::iter3::state_features_from_game;

    #[test]
    fn rollout_record_is_212_bytes_and_round_trips() {
        let net = NeuralNet::new_zeros();
        let trajectory = mixed_trajectory(&net, 0, 40, 36, 8);
        for root in trajectory.roots {
            let record = RolloutRecord::new(&net, &root, 0x1234_5678);
            let bytes = record.to_bytes();
            assert_eq!(bytes.len(), 212);
            assert_eq!(bytes[45], record.target_card);
            assert_eq!(&bytes[46..48], &[0, 0]);
            assert_eq!(&bytes[208..], &0x1234_5678_u32.to_le_bytes());
            assert_eq!(
                record.target_card,
                canonical_card(
                    net.select_card_neural(&root.game, &root.history, QHybrid),
                    root.game.state.trump
                )
            );
            for (card, q) in record.teacher_q.into_iter().enumerate() {
                let active = root.game.state.trick_number >= 5
                    && record.observation.legal_mask & (1 << card) != 0;
                let expected: f32 = if active { 0.5 } else { 0.0 };
                assert_eq!(
                    &bytes[48 + 4 * card..52 + 4 * card],
                    &expected.to_le_bytes()
                );
                assert_eq!(q, expected);
            }
            let mut input = bytes.as_slice();
            let decoded = RolloutRecord::read(&mut input).unwrap();
            assert!(input.is_empty());
            assert_eq!(decoded.to_bytes(), bytes);
            assert_eq!(
                decoded.observation.state_features(),
                state_features_from_game(&root.game, played_mask(&root))
            );
        }
    }

    #[test]
    fn critic_record_is_44_bytes_and_round_trips() {
        let record = CriticRecord {
            hands_rel: [1 << 2, 1 << 13, 1 << 24, 1 << 39],
            voids_rel: [8, 4, 0, 2],
            leader_score: 38,
            opp_score: 41,
            completed_tricks: 9,
            final_leader_pts: 79,
            deal_id: 0x1234_5678,
        };
        let bytes = record.to_bytes();
        assert_eq!(bytes.len(), 44);
        assert_eq!(&bytes[..8], &(1u64 << 2).to_le_bytes());
        assert_eq!(&bytes[24..32], &(1u64 << 39).to_le_bytes());
        assert_eq!(&bytes[32..40], &[8, 4, 0, 2, 38, 41, 9, 79]);
        assert_eq!(&bytes[40..], &0x1234_5678_u32.to_le_bytes());
        let mut input = bytes.as_slice();
        assert_eq!(CriticRecord::read(&mut input).unwrap(), record);
        assert!(input.is_empty());
        assert_eq!(
            record
                .parity_output(&PerfectCriticNet::new_zeros())
                .points_ev,
            58.5
        );
    }

    #[test]
    fn critic_generation_has_disjoint_deal_ids_and_counterfactual_branches() {
        let net = NeuralNet::new_zeros();
        let [train, val] = deal_splits(2, 1).unwrap();
        for (split, expected_ids) in [(train, vec![0, 1]), (val, vec![2])] {
            let mut seen = Vec::new();
            for id in split {
                let seed = 51 + id as u64;
                let id = id as u32;
                let main = critic_deal(&net, id, seed, 0);
                let branched = critic_deal(&net, id, seed, 4);
                assert_eq!(main.len(), 9);
                assert_eq!(&branched[..9], main);
                assert_eq!(branched.len(), 9 + 3 * 4);
                for (i, record) in main.iter().enumerate() {
                    assert_eq!(record.completed_tricks, i as u8 + 1);
                }
                for branch in branched[9..].chunks_exact(3) {
                    let first = &branch[0];
                    let baseline = &main[usize::from(first.completed_tricks) - 1];
                    assert_ne!(first.hands_rel, baseline.hands_rel);
                    for (i, record) in branch.iter().enumerate() {
                        assert_eq!(record.completed_tricks, first.completed_tricks + i as u8);
                        assert_eq!(
                            record.hands_rel.map(u64::count_ones),
                            [10 - u32::from(record.completed_tricks); 4]
                        );
                        assert!(
                            (record.leader_score..=120 - record.opp_score)
                                .contains(&record.final_leader_pts)
                        );
                    }
                }
                assert!(branched.iter().all(|record| record.deal_id == id));
                seen.push(id);
            }
            assert_eq!(seen, expected_ids);
        }
    }

    #[test]
    fn randomized_team_parity_covers_both_orientations() {
        let net = NeuralNet::new_zeros();
        for id in [4, 5, 8, 9] {
            let mut orientations = [false; 2];
            for seed in 0..32 {
                let mut rng = StdRng::seed_from_u64(seed);
                let players = population(&net, id, &mut rng);
                let team = players
                    .iter()
                    .position(|p| matches!(p, Player::Direct(_)))
                    .unwrap();
                assert!(!matches!(players[1 - team], Player::Direct(_)));
                orientations[team] = true;
            }
            assert_eq!(orientations, [true; 2]);
        }
    }
}
