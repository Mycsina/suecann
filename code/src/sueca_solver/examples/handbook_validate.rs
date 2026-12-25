#[allow(dead_code)]
mod strategy;

use std::io;
use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::handbook::{HandbookConfig, SurgicalConfig, SurgicalRule};
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::neural::{NeuralNet, NeuralSelectMode, PlayHistory};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const DEFAULT_SEED: u64 = 20_261_601;
const CLEAN_CONFIRM_SEED: u64 = 20_261_701;
const PIMC_WORLDS: usize = 32;
#[derive(Clone, Copy)]
enum Player<'a> {
    Rollout(RolloutPolicy),
    Handbook(HandbookConfig),
    Surgical(SurgicalConfig),
    Neural(&'a NeuralNet),
    CorrectedPimc,
}

impl Player<'_> {
    fn choose(
        self,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        played_mask: u64,
        hand_seed: u64,
    ) -> u8 {
        let state = &game.state;
        let legal = state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        match self {
            Self::Rollout(policy) => select_card_with_policy(game, state.current_player, policy),
            Self::Handbook(config) => config.choose(game, played_mask),
            Self::Surgical(config) => config.choose(game, played_mask),
            Self::Neural(net) => net.select_card_neural(game, history, NeuralSelectMode::QHybrid),
            Self::CorrectedPimc => {
                let seed = derive_seed(
                    hand_seed,
                    [
                        state.trick_number,
                        state.cards_played_in_trick,
                        state.current_player,
                    ]
                    .map(u64::from),
                );
                let stats = solve_pimc_rollout_stats_serial_with_policy(
                    game,
                    PIMC_WORLDS,
                    seed,
                    RolloutPolicy::FeedAndLead,
                );
                let objective = if state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::StrictWin
                };
                select_best_move(&stats, objective).expect("non-terminal state has a legal move")
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Arm {
    label: &'static str,
    player: Player<'static>,
}

const H0: Arm = Arm {
    label: "H0",
    player: Player::Rollout(RolloutPolicy::HeuristicCurrent),
};
const FEED_AND_LEAD: Arm = Arm {
    label: "FeedAndLead",
    player: Player::Rollout(RolloutPolicy::FeedAndLead),
};
const H1: HandbookConfig = HandbookConfig {
    h1_trump: true,
    h2_feed: false,
    h3_lead: false,
    h4_follow: false,
};
const H12: HandbookConfig = HandbookConfig {
    h2_feed: true,
    ..H1
};
const H123: HandbookConfig = HandbookConfig {
    h3_lead: true,
    ..H12
};
const H_ALL: HandbookConfig = HandbookConfig {
    h4_follow: true,
    ..H123
};
const HB_1: Arm = Arm {
    label: "HB_1",
    player: Player::Handbook(H1),
};
const HB_12: Arm = Arm {
    label: "HB_12",
    player: Player::Handbook(H12),
};
const HB_123: Arm = Arm {
    label: "HB_123",
    player: Player::Handbook(H123),
};
const HB_ALL: Arm = Arm {
    label: "HB_All",
    player: Player::Handbook(H_ALL),
};

const F_SINGLETON: Arm = Arm {
    label: "F+SingletonVoid",
    player: Player::Surgical(SurgicalConfig {
        singleton_void: true,
        ..SurgicalConfig::NONE
    }),
};
const F_ANTI_SEVEN: Arm = Arm {
    label: "F+AntiNakedSeven",
    player: Player::Surgical(SurgicalConfig {
        anti_naked_seven: true,
        ..SurgicalConfig::NONE
    }),
};
const F_TRUMP4: Arm = Arm {
    label: "F+Trump4Plus",
    player: Player::Surgical(SurgicalConfig {
        trump_4_plus: true,
        ..SurgicalConfig::NONE
    }),
};
const F_SMART_FEED: Arm = Arm {
    label: "F+SmartFeed3rd",
    player: Player::Surgical(SurgicalConfig {
        smart_feed_3rd: true,
        ..SurgicalConfig::NONE
    }),
};
const F_H4: Arm = Arm {
    label: "F+H4Follow",
    player: Player::Surgical(SurgicalConfig {
        h4_follow: true,
        ..SurgicalConfig::NONE
    }),
};
const F_PLUS4: Arm = Arm {
    label: "F+Best4",
    player: Player::Surgical(SurgicalConfig {
        singleton_void: true,
        anti_naked_seven: true,
        trump_4_plus: false,
        smart_feed_3rd: true,
        h4_follow: true,
        ..SurgicalConfig::NONE
    }),
};
const F_ALL5: Arm = Arm {
    label: "F+All5",
    player: Player::Surgical(SurgicalConfig::ALL5),
};
const F_CLEAN2: Arm = Arm {
    label: "F+Clean2",
    player: Player::Surgical(SurgicalConfig::CLEAN2),
};
const F_CLEAN3: Arm = Arm {
    label: "F+Clean3",
    player: Player::Surgical(SurgicalConfig::CLEAN3),
};
const CLEAN_ARMS: &[Arm] = &[FEED_AND_LEAD, F_CLEAN2, F_CLEAN3, F_ALL5];
const CLEAN_CONTRASTS: &[(usize, usize)] = &[(1, 0), (2, 0), (3, 0), (1, 3), (2, 1)];
const SURGICAL_LADDER: &[Arm] = &[
    FEED_AND_LEAD,
    F_SINGLETON,
    F_ANTI_SEVEN,
    F_TRUMP4,
    F_SMART_FEED,
    F_H4,
    F_PLUS4,
    F_ALL5,
];
const SURGICAL_CONTRASTS: &[(usize, usize)] =
    &[(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)];

const LADDER: &[Arm] = &[H0, FEED_AND_LEAD, HB_1, HB_12, HB_123, HB_ALL];
const SHORT_LADDER: &[Arm] = &[H0, FEED_AND_LEAD, HB_ALL];
const LADDER_CONTRASTS: &[(usize, usize)] = &[(2, 0), (3, 2), (4, 3), (5, 4), (5, 1)];
const SHORT_CONTRASTS: &[(usize, usize)] = &[(2, 0), (2, 1)];

#[derive(Clone, Copy)]
enum Adoption {
    TwoSeat,
    OneSeat,
}

impl Adoption {
    fn focal_seats(self) -> std::ops::Range<u8> {
        match self {
            Self::TwoSeat => 0..2,
            Self::OneSeat => 0..4,
        }
    }

    fn adopts(self, seat: u8, focal: u8) -> bool {
        match self {
            Self::TwoSeat => seat % 2 == focal,
            Self::OneSeat => seat == focal,
        }
    }
}

fn derive_seed(seed: u64, fields: impl IntoIterator<Item = u64>) -> u64 {
    fields.into_iter().fold(seed, |seed, field| {
        let x = (seed ^ field).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    })
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    arm: Arm,
    reference: Player<'_>,
    adoption: Adoption,
    focal: u8,
    seed: u64,
    mut overrides: Option<&mut OverrideCounts>,
) -> u8 {
    let mut history = PlayHistory::new();
    let mut played_mask = 0;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let player = if adoption.adopts(seat, focal) {
            arm.player
        } else {
            reference
        };
        let card = match (player, overrides.as_deref_mut()) {
            (Player::Surgical(config), Some(counts)) => {
                let decision = config.choose_with_trace(&game, played_mask);
                counts.record(
                    !game.state.legal_moves().is_power_of_two(),
                    decision.override_rule,
                );
                decision.card
            }
            _ => player.choose(&game, &history, played_mask, seed),
        };
        play_legal(&mut game, card);
        history.push(card, seat);
        played_mask |= 1 << card;
    }
    team_points(&game.state, focal)
}

#[derive(Clone, Copy, Default)]
struct OverrideCounts {
    total: u64,
    non_forced: u64,
    by_rule: [u64; Self::RULES.len()],
}

impl OverrideCounts {
    const RULES: [SurgicalRule; 5] = [
        SurgicalRule::Trump4Plus,
        SurgicalRule::SingletonVoid,
        SurgicalRule::AntiNakedSeven,
        SurgicalRule::H4Follow,
        SurgicalRule::SmartFeed3rd,
    ];

    fn record(&mut self, non_forced: bool, rule: Option<SurgicalRule>) {
        self.total += 1;
        self.non_forced += u64::from(non_forced);
        if let Some(rule) = rule {
            let index = Self::RULES.iter().position(|&entry| entry == rule).unwrap();
            self.by_rule[index] += 1;
        }
    }

    fn add(&mut self, other: Self) {
        self.total += other.total;
        self.non_forced += other.non_forced;
        for (total, count) in self.by_rule.iter_mut().zip(other.by_rule) {
            *total += count;
        }
    }
}

const METRICS: [(&str, f64); 4] = [
    ("Card points", 1.0),
    ("Strict win (%)", 100.0),
    ("Win margin (pp)", 100.0),
    ("Net match points", 1.0),
];
type Metrics = [f64; METRICS.len()];

fn hand_metrics(points: u8) -> Metrics {
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    [
        f64::from(points),
        win,
        win - loss,
        f64::from(net_match_points(points)),
    ]
}

struct Benchmark<'a> {
    label: &'static str,
    reference: Player<'a>,
    adoption: Adoption,
    arms: &'static [Arm],
    contrasts: &'static [(usize, usize)],
}

struct ArmResult {
    metrics: Metrics,
    overrides: OverrideCounts,
}

fn print_row(label: &str, rows: &[Vec<ArmResult>], arm: usize, control: Option<usize>) {
    let mut effects: [PairedDifferences; METRICS.len()] = Default::default();
    for row in rows {
        for (index, effect) in effects.iter_mut().enumerate() {
            let baseline = control.map_or(0.0, |control| row[control].metrics[index]);
            effect.add(row[arm].metrics[index] - baseline);
        }
    }
    print!("| {label} |");
    for ((_, scale), effect) in METRICS.into_iter().zip(effects) {
        print!(" {} |", effect.summary(rows.len(), scale));
    }
    println!();
}

impl Benchmark<'_> {
    fn run(&self, index: usize, num_deals: usize, base_seed: u64, trace_overrides: bool) {
        let start = Instant::now();
        let seed = derive_seed(base_seed, [index as u64]);
        let mut rng = StdRng::seed_from_u64(seed);
        let deals: Vec<_> = (0..num_deals).map(|_| random_deal(&mut rng)).collect();
        let hands_per_deal = self.adoption.focal_seats().len();
        let rows: Vec<Vec<ArmResult>> = deals
            .par_iter()
            .enumerate()
            .map(|(deal_idx, &game)| {
                self.arms
                    .iter()
                    .map(|&arm| {
                        let mut totals = [0.0; METRICS.len()];
                        let mut overrides = OverrideCounts::default();
                        for focal in self.adoption.focal_seats() {
                            let hand_seed = derive_seed(seed, [deal_idx as u64, u64::from(focal)]);
                            let points = play_hand(
                                game,
                                arm,
                                self.reference,
                                self.adoption,
                                focal,
                                hand_seed,
                                trace_overrides.then_some(&mut overrides),
                            );
                            for (total, metric) in totals.iter_mut().zip(hand_metrics(points)) {
                                *total += metric;
                            }
                        }
                        ArmResult {
                            metrics: totals.map(|metric| metric / hands_per_deal as f64),
                            overrides,
                        }
                    })
                    .collect()
            })
            .collect();

        println!(
            "\n{index}. {} | {num_deals} paired deals | {hands_per_deal} hands per deal per arm",
            self.label
        );
        print!("\n| Arm or paired contrast |");
        for (name, _) in METRICS {
            print!(" {name} |");
        }
        println!("\n| --- | ---: | ---: | ---: | ---: |");
        for (index, arm) in self.arms.iter().enumerate() {
            print_row(arm.label, &rows, index, None);
        }
        for &(arm, control) in self.contrasts {
            let label = format!(
                "{} minus {}",
                self.arms[arm].label, self.arms[control].label
            );
            print_row(&label, &rows, arm, Some(control));
        }
        if trace_overrides {
            self.print_overrides(&rows);
        }
        eprintln!(
            "Benchmark {index} | wall clock {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }

    fn print_overrides(&self, rows: &[Vec<ArmResult>]) {
        println!("\nSurgical overrides (percentages use non-forced decisions)");
        print!("\n| Arm | Total decisions | Non-forced decisions |");
        for rule in OverrideCounts::RULES {
            print!(" {rule:?} |");
        }
        println!("\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        for (index, arm) in self.arms.iter().enumerate() {
            if let Player::Surgical(_) = arm.player {
                let mut counts = OverrideCounts::default();
                for row in rows {
                    counts.add(row[index].overrides);
                }
                print!(
                    "| {} | {} | {} |",
                    arm.label, counts.total, counts.non_forced
                );
                for count in counts.by_rule {
                    let percent = 100.0 * count as f64 / counts.non_forced.max(1) as f64;
                    print!(" {count} ({percent:.3}%) |");
                }
                println!();
            }
        }
    }
}

fn main() -> io::Result<()> {
    const USAGE: &str =
        "usage: handbook_validate <v3_weights> [deals=3000] [seed] [--clean-confirm]";
    let mut clean_confirm = false;
    let mut args = std::env::args_os().skip(1).filter(|arg| {
        if arg == "--clean-confirm" {
            clean_confirm = true;
            false
        } else {
            true
        }
    });
    let weights = args.next().expect(USAGE);
    let mut parse = || {
        args.next().map(|arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .expect(USAGE)
        })
    };
    let deals = usize::try_from(parse().unwrap_or(3_000)).expect(USAGE);
    let seed = parse();
    assert!(args.next().is_none() && deals > 0, "{USAGE}");
    let seed = seed.unwrap_or(if clean_confirm {
        CLEAN_CONFIRM_SEED
    } else {
        DEFAULT_SEED
    });

    let net = NeuralNet::load(weights)?;
    let neural = Player::Neural(&net);

    println!("Sueca Handbook validation | seed={seed}");
    println!(
        "H0 is Heuristic(current). Direct uses QHybrid. Intervals are deal-clustered normal 95% CIs."
    );
    if clean_confirm {
        let benchmarks = [
            (
                "Head-to-head vs FeedAndLead",
                FEED_AND_LEAD.player,
                Adoption::TwoSeat,
            ),
            ("Head-to-head vs v3_s2 Direct", neural, Adoption::TwoSeat),
            (
                "Single-seat adoption with v3_s2 Direct partner and opponents",
                neural,
                Adoption::OneSeat,
            ),
            (
                "Head-to-head vs Corrected PIMC(32, FeedAndLead)",
                Player::CorrectedPimc,
                Adoption::TwoSeat,
            ),
        ];
        for (index, (label, reference, adoption)) in benchmarks.into_iter().enumerate() {
            Benchmark {
                label,
                reference,
                adoption,
                arms: CLEAN_ARMS,
                contrasts: CLEAN_CONTRASTS,
            }
            .run(index + 1, deals, seed, index < 2);
        }
        return Ok(());
    }
    for (index, benchmark) in [
        Benchmark {
            label: "Head-to-head vs Heuristic(current)",
            reference: H0.player,
            adoption: Adoption::TwoSeat,
            arms: LADDER,
            contrasts: LADDER_CONTRASTS,
        },
        Benchmark {
            label: "Direct head-to-head vs FeedAndLead",
            reference: FEED_AND_LEAD.player,
            adoption: Adoption::TwoSeat,
            arms: &[HB_ALL, HB_123],
            contrasts: &[],
        },
        Benchmark {
            label: "Head-to-head vs v3_s2 Direct",
            reference: neural,
            adoption: Adoption::TwoSeat,
            arms: LADDER,
            contrasts: LADDER_CONTRASTS,
        },
        Benchmark {
            label: "Single-seat adoption with v3_s2 Direct partner and opponents",
            reference: neural,
            adoption: Adoption::OneSeat,
            arms: SHORT_LADDER,
            contrasts: SHORT_CONTRASTS,
        },
        Benchmark {
            label: "Head-to-head vs Corrected PIMC(32, FeedAndLead)",
            reference: Player::CorrectedPimc,
            adoption: Adoption::TwoSeat,
            arms: SHORT_LADDER,
            contrasts: SHORT_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades on top of FeedAndLead vs FeedAndLead",
            reference: FEED_AND_LEAD.player,
            adoption: Adoption::TwoSeat,
            arms: SURGICAL_LADDER,
            contrasts: SURGICAL_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades on top of FeedAndLead vs v3_s2 Direct",
            reference: neural,
            adoption: Adoption::TwoSeat,
            arms: SURGICAL_LADDER,
            contrasts: SURGICAL_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades single-seat with v3_s2 Direct partner and opponents",
            reference: neural,
            adoption: Adoption::OneSeat,
            arms: &[FEED_AND_LEAD, F_PLUS4, F_ALL5],
            contrasts: &[(1, 0), (2, 0)],
        },
        Benchmark {
            label: "Surgical upgrades vs Corrected PIMC(32, FeedAndLead)",
            reference: Player::CorrectedPimc,
            adoption: Adoption::TwoSeat,
            arms: &[FEED_AND_LEAD, F_PLUS4, F_ALL5],
            contrasts: &[(1, 0), (2, 0)],
        },
    ]
    .into_iter()
    .enumerate()
    {
        benchmark.run(index + 1, deals, seed, false);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn situation(hands: [[u8; 4]; 4], leader: u8, prefix: &[u8]) -> (SuecaSimulatorGame, u64) {
        let hands = hands.map(|hand| hand.into_iter().fold(0, |mask, card| mask | (1 << card)));
        let mut played = ((1 << 40) - 1) & !hands.into_iter().fold(0, |mask, hand| mask | hand);
        let mut game = SuecaSimulatorGame::new(hands, 3, leader);
        game.state.trick_number = 6;
        for &card in prefix {
            play_legal(&mut game, card);
            played |= 1 << card;
        }
        (game, played)
    }

    #[test]
    fn h1_h2_h3_h4_fire_on_expected_canonical_situations() {
        let (game, played) = situation(
            [
                [0, 3, 10, 12],
                [4, 5, 13, 14],
                [6, 7, 15, 21],
                [11, 20, 30, 31],
            ],
            0,
            &[0],
        );
        assert_eq!(H0.player.choose(&game, &PlayHistory::new(), played, 0), 30);
        assert_eq!(
            H1.choose(&game, played),
            20,
            "H1 preserves trump on a zero-point trick"
        );

        let (mut game, played) = situation(
            [
                [9, 20, 30, 31],
                [2, 10, 34, 35],
                [16, 19, 32, 33],
                [1, 21, 22, 23],
            ],
            0,
            &[9, 1],
        );
        assert_eq!(
            H12.choose(&game, played),
            16,
            "H2 feeds the Jack and holds the Ace"
        );
        game.state.team_02_score = 45;
        assert_eq!(
            H12.choose(&game, played),
            19,
            "H2 feeds the Ace at the score threshold"
        );

        let (mut game, played) = situation(
            [
                [1, 10, 11, 30],
                [2, 12, 21, 31],
                [3, 13, 22, 32],
                [4, 14, 23, 33],
            ],
            0,
            &[],
        );
        game.state.trick_number = 4;
        assert_eq!(H12.choose(&game, played), 10);
        assert_eq!(H123.choose(&game, played), 1, "H3 leads the low singleton");

        let (game, played) = situation(
            [
                [0, 8, 9, 20],
                [2, 12, 21, 31],
                [7, 13, 22, 32],
                [5, 14, 23, 33],
            ],
            3,
            &[5, 7, 2],
        );
        assert_eq!(H123.choose(&game, played), 9);
        assert_eq!(
            H_ALL.choose(&game, played),
            8,
            "H4 feeds the Seven and saves the Ace"
        );
    }
}
