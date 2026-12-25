#[allow(dead_code)]
mod strategy;

use std::error::Error;
use std::fmt::Write as _;
use std::fs::{File, create_dir_all};
use std::io::{self, BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use strategy::{eligible_moves_any_trick, play_legal, random_deal};
use sueca_solver::engine::{CARD_POINTS, GameState, next_player_after};
use sueca_solver::heuristic::{RolloutPolicy::FeedAndLead, select_card_with_policy};
use sueca_solver::iter3::{FastRolloutNet, PerfectCriticNet, solve_critic_depth1_pimc_serial};
use sueca_solver::neural::{NeuralNet, NeuralSelectMode::QHybrid, PlayHistory};
use sueca_solver::pimc::{
    PimcMoveStats, PimcObjective, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const LAST_TRICK: u8 = 8;
const BATCH_SIZE: usize = 256;
const FILE_NAMES: [&str; 5] = [
    "leading",
    "feeding",
    "trump_vs_discard",
    "following",
    "objectives",
];
const LEAD_CATEGORIES: [&str; 11] = [
    "ace_nt",
    "seven_nt",
    "trump",
    "low_nt",
    "mid_nt",
    "singleton_low_nt",
    "nonsingleton_low_nt",
    "partner_void_suit",
    "other_non_ace",
    "other_non_trump",
    "other_non_seven",
];

fn headers() -> [String; 5] {
    let mut leading = concat!(
        "deal_id,trick_number,own_score,opp_score,score_diff,own_trumps,out_trumps,trump_majority,",
        "has_trump_ace,has_trump_seven,nontrump_aces,nontrump_sevens,nontrump_voids,own_hand_pts,",
        "partner_known_void_any,opp_known_void_any"
    )
    .to_owned();
    for category in LEAD_CATEGORIES {
        write!(
            leading,
            ",{category}_available,{category}_q_pts,{category}_q_win,{category}_q_mp"
        )
        .unwrap();
    }
    leading.push_str(concat!(
        ",ace_opp_known_void,ace_partner_known_void,ace_suit_unseen,seven_is_boss,",
        "seven_has_ace_guard,seven_opp_known_void,best_trump_lead_rank,has_boss_nontrump,best_category"
    ));
    for contrast in [
        "ace_vs_other",
        "trump_vs_nt",
        "seven_vs_other",
        "singlow_vs_nonsinglow",
        "pvoid_vs_other",
    ] {
        write!(
            leading,
            ",d_{contrast}_pts,d_{contrast}_win,d_{contrast}_mp"
        )
        .unwrap();
    }
    [
        leading,
        concat!(
            "deal_id,trick_number,trick_pos,following_suit,own_score,opp_score,score_diff,trick_points,",
            "own_trumps,out_trumps,partner_card_pts,partner_win_trump,partner_win_boss,",
            "fourth_opp_known_void_led,fourth_opp_known_void_trump,fourth_opp_can_trump,",
            "high_feed_pts,high_feed_is_ace,high_feed_is_seven,high_feed_creates_void,high_feed_is_boss,",
            "d_high_vs_low_pts,d_high_vs_low_win,d_high_vs_low_mp,best_is_high_pts,best_is_high_win,",
            "d_ace_or_seven_vs_low_pts,d_ace_or_seven_vs_low_win,d_ace_or_seven_vs_low_mp"
        )
        .to_owned(),
        concat!(
            "deal_id,trick_number,trick_pos,own_score,opp_score,score_diff,trick_points,",
            "winning_card_is_trump,own_trumps,out_trumps,own_trump_is_last,trump_card_pts,",
            "trump_card_rank,discard_card_pts,discard_creates_void,later_opps_to_act,",
            "later_opp_known_void_led,partner_to_act,partner_known_void_led,",
            "d_trump_vs_disc_pts,d_trump_vs_disc_win,d_trump_vs_disc_mp"
        )
        .to_owned(),
        concat!(
            "deal_id,situation,trick_number,trick_pos,led_is_trump,own_score,opp_score,score_diff,",
            "trick_points,current_winner_pts,current_winner_is_boss,win_card_pts,win_card_is_ace,",
            "win_card_is_seven,win_card_is_boss,duck_card_pts,out_in_suit,out_trumps,",
            "later_opp_known_void_suit,d_win_vs_duck_pts,d_win_vs_duck_win,d_win_vs_duck_mp"
        )
        .to_owned(),
        concat!(
            "deal_id,trick_number,trick_pos,own_score,opp_score,score_diff,own_trumps,out_trumps,",
            "num_legal,agree_pts_win,agree_pts_mp,agree_win_mp,regret_win_of_pts_choice,",
            "regret_mp_of_pts_choice,regret_pts_of_win_choice,regret_mp_of_win_choice,",
            "regret_win_of_mp_choice,best_pts_ev,best_win_prob,best_mp_ev"
        )
        .to_owned(),
    ]
}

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

fn bit(card: u8) -> u64 {
    1 << card
}

fn suit(card: u8) -> u8 {
    card / 10
}

fn rank(card: u8) -> u8 {
    card % 10
}

fn points(card: u8) -> u8 {
    CARD_POINTS[card as usize]
}

fn suit_mask(suit: u8) -> u64 {
    0x3ff << (10 * suit)
}

fn is_boss_in_suit(card: u8, unseen_mask: u64) -> bool {
    unseen_mask & suit_mask(suit(card)) & !((bit(card) << 1) - 1) == 0
}

fn known_void(game: &SuecaSimulatorGame, seat: u8, suit: u8) -> bool {
    (game.voids[seat as usize] >> suit) & 1 != 0
}

#[derive(Clone, Copy)]
enum Objective {
    Points,
    Win,
    Match,
}

const OBJECTIVES: [Objective; 3] = [Objective::Points, Objective::Win, Objective::Match];

impl Objective {
    fn value(self, stats: &PimcMoveStats) -> f64 {
        match self {
            Self::Points => stats.points_ev,
            Self::Win => stats.strict_win_prob,
            Self::Match => stats.match_points_ev,
        }
    }
}

fn best_for_mask(stats: &[PimcMoveStats], mask: u64, obj: Objective) -> Option<&PimcMoveStats> {
    stats
        .iter()
        .filter(|s| mask & bit(s.card) != 0)
        .max_by(|a, b| {
            obj.value(a)
                .total_cmp(&obj.value(b))
                .then_with(|| a.points_ev.total_cmp(&b.points_ev))
                .then_with(|| b.card.cmp(&a.card))
        })
}

fn hybrid_objective(trick_number: u8) -> Objective {
    if trick_number <= 4 {
        Objective::Points
    } else {
        Objective::Win
    }
}

fn best_hybrid(stats: &[PimcMoveStats], trick_number: u8) -> &PimcMoveStats {
    best_for_mask(stats, DECK, hybrid_objective(trick_number)).unwrap()
}

fn append_q(row: &mut String, value: Option<f64>) {
    match value {
        Some(q) => write!(row, ",{q:.6}").unwrap(),
        None => row.push_str(",nan"),
    }
}

fn append_delta(row: &mut String, a: &PimcMoveStats, b: &PimcMoveStats) {
    for obj in OBJECTIVES {
        append_q(row, Some(obj.value(a) - obj.value(b)));
    }
}

#[derive(Clone, Copy)]
struct Root {
    game: SuecaSimulatorGame,
    history: PlayHistory,
}

struct Decision<'a> {
    id: usize,
    game: &'a SuecaSimulatorGame,
    stats: &'a [PimcMoveStats],
    seat: u8,
    partner: u8,
    hand: u64,
    unseen: u64,
    legal: u64,
    trump: u8,
    led: u8,
    trick: u8,
    pos: usize,
    own_score: u8,
    opp_score: u8,
    score_diff: i16,
    own_trumps: u32,
    out_trumps: u32,
}

impl<'a> Decision<'a> {
    fn new(id: usize, root: &'a Root, stats: &'a [PimcMoveStats]) -> Self {
        let game = &root.game;
        let state = &game.state;
        let seat = state.current_player;
        let hand = state.hands[seat as usize];
        let played = root.history.cards[..root.history.len]
            .iter()
            .fold(0, |mask, &card| mask | bit(card));
        let unseen = DECK & !hand & !played;
        let trump = state.trump;
        let (own_score, opp_score) = if seat & 1 == 0 {
            (state.team_02_score, state.team_13_score)
        } else {
            (state.team_13_score, state.team_02_score)
        };
        Self {
            id,
            game,
            stats,
            seat,
            partner: seat ^ 2,
            hand,
            unseen,
            legal: state.legal_moves(),
            trump,
            led: state.led_suit,
            trick: state.trick_number,
            pos: game.current_trick_len,
            own_score,
            opp_score,
            score_diff: i16::from(own_score) - i16::from(opp_score),
            own_trumps: (hand & suit_mask(trump)).count_ones(),
            out_trumps: (unseen & suit_mask(trump)).count_ones(),
        }
    }

    fn stats_for(&self, card: u8) -> &PimcMoveStats {
        self.stats.iter().find(|stat| stat.card == card).unwrap()
    }

    fn suit_count(&self, card_suit: u8) -> u32 {
        (self.hand & suit_mask(card_suit)).count_ones()
    }

    fn boss(&self, card: u8) -> bool {
        is_boss_in_suit(card, self.unseen)
    }

    fn winner(&self) -> u8 {
        self.game.state.current_trick_best_card
    }

    fn partner_winning(&self) -> bool {
        self.game.state.current_trick_winner == self.partner
    }

    fn beats_winner(&self, card: u8) -> bool {
        GameState::beats_card(card, self.winner(), self.trump, self.led)
    }

    fn later_seats(&self) -> impl Iterator<Item = u8> {
        std::iter::successors(Some(next_player_after(self.seat)), |&seat| {
            Some(next_player_after(seat))
        })
        .take(3 - self.pos)
    }

    fn later_opps(&self) -> impl Iterator<Item = u8> {
        self.later_seats()
            .filter(|&seat| (seat ^ self.seat) & 1 != 0)
    }

    fn opp_known_void(&self, card_suit: u8) -> bool {
        [self.seat ^ 1, self.seat ^ 3]
            .into_iter()
            .any(|seat| known_void(self.game, seat, card_suit))
    }

    fn follows(&self) -> bool {
        self.suit_count(self.led) > 0
    }

    fn lead_category(&self, card: u8) -> usize {
        if suit(card) == self.trump {
            return 2;
        }
        match rank(card) {
            9 => 0,
            8 => 1,
            0..=4 => 3,
            _ => 4,
        }
    }

    fn leading(&self) -> Option<String> {
        if self.pos != 0 {
            return None;
        }

        let mut masks = [0; LEAD_CATEGORIES.len()];
        for card in cards(self.legal) {
            let category = self.lead_category(card);
            let card_suit = suit(card);
            masks[category] |= bit(card);
            if category == 3 {
                let low_category = if self.suit_count(card_suit) == 1 {
                    5
                } else {
                    6
                };
                masks[low_category] |= bit(card);
            }
            if card_suit != self.trump && known_void(self.game, self.partner, card_suit) {
                masks[7] |= bit(card);
            }
        }
        let [
            aces,
            sevens,
            trumps,
            _,
            _,
            singleton,
            nonsingleton,
            partner_void,
            ..,
        ] = masks;
        masks[8] = self.legal & !aces;
        masks[9] = self.legal & !trumps;
        masks[10] = self.legal & !sevens;

        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.id,
            self.trick,
            self.own_score,
            self.opp_score,
            self.score_diff,
            self.own_trumps,
            self.out_trumps,
            u8::from(self.own_trumps > self.out_trumps),
            u8::from(trumps & bit(10 * self.trump + 9) != 0),
            u8::from(trumps & bit(10 * self.trump + 8) != 0),
            aces.count_ones(),
            sevens.count_ones(),
            (0..4)
                .filter(|&s| s != self.trump && self.suit_count(s) == 0)
                .count(),
            cards(self.hand).map(points).sum::<u8>(),
            u8::from(self.game.voids[self.partner as usize] != 0),
            u8::from((0..4).any(|s| self.opp_known_void(s))),
        );

        for mask in masks {
            write!(row, ",{}", u8::from(mask != 0)).unwrap();
            for obj in OBJECTIVES {
                append_q(
                    &mut row,
                    best_for_mask(self.stats, mask, obj).map(|s| obj.value(s)),
                );
            }
        }

        let representative =
            |mask| best_for_mask(self.stats, mask, hybrid_objective(self.trick)).map(|s| s.card);
        let ace = representative(aces);
        let seven = representative(sevens);
        let best_card = best_hybrid(self.stats, self.trick).card;
        write!(
            row,
            ",{},{},{},{},{},{},{},{},{}",
            u8::from(ace.is_some_and(|c| self.opp_known_void(suit(c)))),
            u8::from(ace.is_some_and(|c| known_void(self.game, self.partner, suit(c)))),
            ace.map_or(0, |c| (self.unseen & suit_mask(suit(c))).count_ones()),
            u8::from(seven.is_some_and(|c| self.boss(c))),
            u8::from(seven.is_some_and(|c| self.hand & bit(c + 1) != 0)),
            u8::from(seven.is_some_and(|c| self.opp_known_void(suit(c)))),
            representative(trumps).map_or(-1, |c| i16::from(rank(c))),
            u8::from(cards(masks[9]).any(|c| self.boss(c))),
            LEAD_CATEGORIES[self.lead_category(best_card)],
        )
        .unwrap();

        for (a, b) in [
            (aces, masks[8]),
            (trumps, masks[9]),
            (sevens, masks[10]),
            (singleton, nonsingleton),
            (partner_void, self.legal & !partner_void),
        ] {
            for obj in OBJECTIVES {
                let delta = best_for_mask(self.stats, a, obj)
                    .zip(best_for_mask(self.stats, b, obj))
                    .map(|(a, b)| obj.value(a) - obj.value(b));
                append_q(&mut row, delta);
            }
        }
        Some(row)
    }

    fn feeding(&self) -> Option<String> {
        if self.pos < 2 || !self.partner_winning() {
            return None;
        }
        let nontrump = self.legal & !suit_mask(self.trump);
        let high_priority = |&card: &u8| (points(card), rank(card), std::cmp::Reverse(card));
        let high = cards(nontrump)
            .filter(|&c| points(c) >= 2)
            .max_by_key(high_priority)?;
        let low = cards(nontrump)
            .filter(|&c| points(c) == 0)
            .min_by_key(|&c| (rank(c), c))?;
        let ace_or_seven = cards(nontrump)
            .filter(|&c| rank(c) >= 8)
            .max_by_key(high_priority);
        let winner = self.winner();
        let fourth = self.later_opps().next();
        let void_led = fourth.is_some_and(|seat| known_void(self.game, seat, self.led));
        let void_trump = fourth.is_some_and(|seat| known_void(self.game, seat, self.trump));
        let can_trump = void_led && !void_trump && self.out_trumps != 0;

        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.id,
            self.trick,
            self.pos,
            u8::from(self.follows()),
            self.own_score,
            self.opp_score,
            self.score_diff,
            self.game.trick_points,
            self.own_trumps,
            self.out_trumps,
            points(winner),
            u8::from(suit(winner) == self.trump),
            u8::from(self.boss(winner)),
            u8::from(void_led),
            u8::from(void_trump),
            u8::from(can_trump),
            points(high),
            u8::from(rank(high) == 9),
            u8::from(rank(high) == 8),
            u8::from(self.suit_count(suit(high)) == 1),
            u8::from(self.boss(high)),
        );
        let low_stats = self.stats_for(low);
        append_delta(&mut row, self.stats_for(high), low_stats);
        for obj in [Objective::Points, Objective::Win] {
            let best = best_for_mask(self.stats, self.legal, obj).unwrap().card;
            write!(row, ",{}", u8::from(best == high)).unwrap();
        }
        if let Some(card) = ace_or_seven {
            append_delta(&mut row, self.stats_for(card), low_stats);
        } else {
            row.push_str(",nan,nan,nan");
        }
        Some(row)
    }

    fn trump_vs_discard(&self) -> Option<String> {
        let (trump, discard) = eligible_moves_any_trick(&self.game.state)?;
        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.id,
            self.trick,
            self.pos,
            self.own_score,
            self.opp_score,
            self.score_diff,
            self.game.trick_points,
            u8::from(suit(self.winner()) == self.trump),
            self.own_trumps,
            self.out_trumps,
            u8::from(self.own_trumps == 1),
            points(trump),
            rank(trump),
            points(discard),
            u8::from(self.suit_count(suit(discard)) == 1),
            self.later_opps().count(),
            u8::from(
                self.later_opps()
                    .any(|s| known_void(self.game, s, self.led))
            ),
            u8::from(self.later_seats().any(|s| s == self.partner)),
            u8::from(known_void(self.game, self.partner, self.led)),
        );
        append_delta(&mut row, self.stats_for(trump), self.stats_for(discard));
        Some(row)
    }

    fn following(&self) -> Option<String> {
        if self.pos == 0 || !self.follows() {
            return None;
        }
        let winning = cards(self.legal).filter(|&card| self.beats_winner(card));
        let (situation, win) = if self.partner_winning() {
            ("overtake_partner", winning.max()?)
        } else {
            ("beat_opponent", winning.min()?)
        };
        let duck = cards(self.legal).find(|&card| !self.beats_winner(card))?;
        let winner = self.winner();
        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.id,
            situation,
            self.trick,
            self.pos,
            u8::from(self.led == self.trump),
            self.own_score,
            self.opp_score,
            self.score_diff,
            self.game.trick_points,
            points(winner),
            u8::from(self.boss(winner)),
            points(win),
            u8::from(rank(win) == 9),
            u8::from(rank(win) == 8),
            u8::from(self.boss(win)),
            points(duck),
            (self.unseen & suit_mask(self.led)).count_ones(),
            self.out_trumps,
            u8::from(
                self.later_opps()
                    .any(|s| known_void(self.game, s, self.led))
            ),
        );
        append_delta(&mut row, self.stats_for(win), self.stats_for(duck));
        Some(row)
    }

    fn objectives(&self) -> String {
        let [pts, win, mp] =
            OBJECTIVES.map(|obj| best_for_mask(self.stats, self.legal, obj).unwrap());
        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            self.id,
            self.trick,
            self.pos,
            self.own_score,
            self.opp_score,
            self.score_diff,
            self.own_trumps,
            self.out_trumps,
            self.legal.count_ones(),
            u8::from(pts.card == win.card),
            u8::from(pts.card == mp.card),
            u8::from(win.card == mp.card),
        );
        for value in [
            win.strict_win_prob - pts.strict_win_prob,
            mp.match_points_ev - pts.match_points_ev,
            pts.points_ev - win.points_ev,
            mp.match_points_ev - win.match_points_ev,
            win.strict_win_prob - mp.strict_win_prob,
            pts.points_ev,
            win.strict_win_prob,
            mp.match_points_ev,
        ] {
            append_q(&mut row, Some(value));
        }
        row
    }

    fn rows(&self) -> [Option<String>; 5] {
        [
            self.leading(),
            self.feeding(),
            self.trump_vs_discard(),
            self.following(),
            Some(self.objectives()),
        ]
    }
}

struct Models {
    v3: NeuralNet,
    rollout: FastRolloutNet,
    critic: PerfectCriticNet,
}

struct Config {
    deals: usize,
    samples_per_deal: usize,
    worlds: usize,
    beta: f64,
    seed: u64,
}

fn sample_roots(v3: &NeuralNet, id: usize, config: &Config) -> Vec<(Root, u64)> {
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(id as u64));
    let mut root = Root {
        game: random_deal(&mut rng),
        history: PlayHistory::new(),
    };
    let v3_team: u8 = rng.random_range(0..2);
    let mut roots = Vec::new();
    while root.game.state.trick_number <= LAST_TRICK {
        let seat = root.game.state.current_player;
        let legal = root.game.state.legal_moves();
        let card = if legal.is_power_of_two() {
            legal.trailing_zeros() as u8
        } else {
            roots.push(root);
            match (id % 4, seat & 1 == v3_team) {
                (0..=1, _) | (_, true) => v3.select_card_neural(&root.game, &root.history, QHybrid),
                (2, false) => {
                    let stats = solve_pimc_rollout_stats_serial_with_policy(
                        &root.game,
                        32,
                        rng.random(),
                        FeedAndLead,
                    );
                    let obj = match hybrid_objective(root.game.state.trick_number) {
                        Objective::Points => PimcObjective::CardPoints,
                        _ => PimcObjective::StrictWin,
                    };
                    select_best_move(&stats, obj).unwrap()
                }
                (_, false) => select_card_with_policy(&root.game, seat, FeedAndLead),
            }
        };
        play_legal(&mut root.game, card);
        root.history.push(card, seat);
    }
    roots.shuffle(&mut rng);
    roots.truncate(config.samples_per_deal);
    roots.sort_unstable_by_key(|root| root.history.len);
    roots.into_iter().map(|root| (root, rng.random())).collect()
}

fn deal_rows(models: &Models, config: &Config, id: usize) -> Vec<[Option<String>; 5]> {
    sample_roots(&models.v3, id, config)
        .into_iter()
        .map(|(root, q_seed)| {
            let stats = solve_critic_depth1_pimc_serial(
                &models.v3,
                &models.rollout,
                &models.critic,
                &root.game,
                &root.history,
                config.worlds,
                q_seed,
                config.beta,
            );
            Decision::new(id, &root, &stats).rows()
        })
        .collect()
}

fn generate(models: &Models, config: &Config, out_dir: &Path) -> io::Result<[usize; 5]> {
    create_dir_all(out_dir)?;
    let mut outputs = Vec::with_capacity(FILE_NAMES.len());
    for (name, header) in FILE_NAMES.into_iter().zip(headers()) {
        let mut writer = BufWriter::new(File::create(out_dir.join(format!("{name}.csv")))?);
        writeln!(writer, "{header}")?;
        outputs.push(writer);
    }

    let mut counts = [0; 5];
    for start in (0..config.deals).step_by(BATCH_SIZE) {
        let end = start.saturating_add(BATCH_SIZE).min(config.deals);
        let batch: Vec<_> = (start..end)
            .into_par_iter()
            .map(|id| deal_rows(models, config, id))
            .collect();
        for deal in batch {
            for rows in deal {
                for ((writer, count), row) in outputs.iter_mut().zip(&mut counts).zip(rows) {
                    if let Some(row) = row {
                        writeln!(writer, "{row}")?;
                        *count += 1;
                    }
                }
            }
        }
    }

    for output in &mut outputs {
        output.flush()?;
    }
    Ok(counts)
}

const USAGE: &str = "strategy_discovery <v3_weights> <rollout_weights> <critic_weights> <out_dir> \
                    [deals=30000] [samples_per_deal=6] [worlds=128] [beta=0.50] [seed=20261501]";

fn parse_arg<T: std::str::FromStr>(
    arg: Option<&std::ffi::OsString>,
    default: T,
    name: &str,
) -> io::Result<T> {
    match arg {
        None => Ok(default),
        Some(arg) => arg.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid {name}: {arg:?}"),
            )
        }),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    if !(4..=9).contains(&args.len()) {
        return Err(USAGE.into());
    }
    let config = Config {
        deals: parse_arg(args.get(4), 30_000, "deals")?,
        samples_per_deal: parse_arg(args.get(5), 6, "samples_per_deal")?,
        worlds: parse_arg(args.get(6), 128, "worlds")?,
        beta: parse_arg(args.get(7), 0.50, "beta")?,
        seed: parse_arg(args.get(8), 20_261_501, "seed")?,
    };
    if config.worlds == 0 || u32::try_from(config.worlds).is_err() {
        return Err("worlds must be between 1 and u32::MAX".into());
    }
    if !config.beta.is_finite() || config.beta < 0.0 {
        return Err("beta must be finite and nonnegative".into());
    }

    let start = Instant::now();
    let models = Models {
        v3: NeuralNet::load(PathBuf::from(&args[0]))?,
        rollout: FastRolloutNet::load(PathBuf::from(&args[1]))?,
        critic: PerfectCriticNet::load(PathBuf::from(&args[2]))?,
    };
    let loaded = start.elapsed();
    let counts = generate(&models, &config, Path::new(&args[3]))?;
    eprintln!(
        "Loaded weights in {:.3}s. Generated CSVs in {:.3}s.",
        loaded.as_secs_f64(),
        (start.elapsed() - loaded).as_secs_f64(),
    );
    println!("deals={}, sampled_decisions={}", config.deals, counts[4]);
    for (name, count) in FILE_NAMES.into_iter().zip(counts) {
        println!("{name}.csv rows={count}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_solver::pimc::ExactWorldSampler;

    fn zero_models() -> Models {
        Models {
            v3: NeuralNet::new_zeros(),
            rollout: FastRolloutNet::new_zeros(),
            critic: PerfectCriticNet::new_zeros(),
        }
    }

    fn config() -> Config {
        Config {
            deals: 10,
            samples_per_deal: 6,
            worlds: 4,
            beta: 0.5,
            seed: 20_261_501,
        }
    }

    #[test]
    fn boss_card_detection_tracks_played_and_held_higher_cards() {
        let mut root = Root {
            game: SuecaSimulatorGame::new([bit(8) | bit(19), bit(9), 0, 0], 3, 0),
            history: PlayHistory::new(),
        };
        let decision = Decision::new(0, &root, &[]);
        assert!(!decision.boss(8));
        assert!(decision.boss(9));
        assert!(decision.boss(18));
        assert!(!decision.boss(17));

        root.history.push(9, 1);
        let decision = Decision::new(0, &root, &[]);
        assert!(decision.boss(8));
        assert!(!decision.boss(17));

        root.history.push(18, 2);
        let decision = Decision::new(0, &root, &[]);
        assert!(decision.boss(17));
    }

    #[test]
    fn dilemma_extractors_never_leak_hidden_hands() {
        let models = zero_models();
        let mut config = config();
        config.samples_per_deal = 36;
        let mut seen = [false; 5];
        let mut observed_alternate_world = [false; 5];
        let mut situations = [false; 2];
        for id in 0..config.deals {
            for (root, mut seed) in sample_roots(&models.v3, id, &config) {
                let legal = root.game.state.legal_moves();
                let stats: Vec<_> = cards(legal)
                    .map(|card| PimcMoveStats {
                        card,
                        worlds: 1,
                        points_ev: f64::from(card),
                        points_se: 0.0,
                        strict_win_prob: f64::from(39 - card) / 40.0,
                        tie_prob: 0.0,
                        match_points_ev: f64::from(rank(card)) / 10.0,
                    })
                    .collect();
                let decision = Decision::new(id, &root, &stats);
                let unknown: Vec<_> = cards(decision.unseen).collect();
                let sampler = ExactWorldSampler::new(
                    decision.seat,
                    decision.hand,
                    &unknown,
                    root.game.voids,
                    root.history.remaining_hand_sizes().map(usize::from),
                )
                .unwrap();
                let rows = decision.rows();
                let mut alternate = root;
                alternate.game.state.hands = sampler.sample(&mut seed);
                assert_eq!(
                    rows,
                    Decision::new(id, &alternate, &stats).rows(),
                    "deal {id}, ply {}",
                    root.history.len,
                );
                for (i, row) in rows.iter().enumerate() {
                    if row.is_some() {
                        seen[i] = true;
                        observed_alternate_world[i] |=
                            root.game.state.hands != alternate.game.state.hands;
                    }
                }
                if let Some(row) = &rows[3] {
                    match row.split(',').nth(1).unwrap() {
                        "overtake_partner" => situations[0] = true,
                        "beat_opponent" => situations[1] = true,
                        situation => panic!("unexpected following situation: {situation}"),
                    }
                }
            }
        }
        assert_eq!(seen, [true; 5]);
        assert_eq!(observed_alternate_world, [true; 5]);
        assert_eq!(situations, [true; 2]);
    }

    #[test]
    fn smoke_run_is_deterministic_across_threads() {
        let directory = std::env::temp_dir().join(format!(
            "sueca-strategy-discovery-{}-{}",
            std::process::id(),
            rand::random::<u64>(),
        ));
        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = TempDir(directory);
        let models = zero_models();
        let config = config();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let counts = pool
                .install(|| generate(&models, &config, &directory.0.join(threads.to_string())))
                .unwrap();
            assert_eq!(counts[4], config.deals * config.samples_per_deal);
        }
        for (name, expected_header) in FILE_NAMES.into_iter().zip(headers()) {
            let path = format!("{name}.csv");
            let one = std::fs::read_to_string(directory.0.join("1").join(&path)).unwrap();
            let four = std::fs::read_to_string(directory.0.join("4").join(&path)).unwrap();
            assert_eq!(one, four, "{name}");
            let mut lines = one.lines();
            let header = lines.next().unwrap();
            assert_eq!(header, expected_header);
            let columns = header.split(',').count();
            let mut last_id = 0;
            for row in lines {
                assert_eq!(row.split(',').count(), columns, "{name}: {row}");
                let id = row.split(',').next().unwrap().parse::<usize>().unwrap();
                assert!((last_id..config.deals).contains(&id));
                last_id = id;
            }
        }
    }
}
