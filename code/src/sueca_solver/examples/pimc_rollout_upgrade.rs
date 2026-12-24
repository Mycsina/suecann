#[allow(dead_code)]
mod strategy;

use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::GameState;
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

#[derive(Clone, Copy)]
enum Player {
    Heuristic(RolloutPolicy),
    Pimc(RolloutPolicy, usize),
}

impl Player {
    fn label(self) -> String {
        match self {
            Self::Heuristic(RolloutPolicy::HeuristicCurrent) => "Heuristic(current)".to_owned(),
            Self::Heuristic(policy) => format!("{policy:?}"),
            Self::Pimc(policy, worlds) => format!("PIMC-LateStrictWin({worlds}, {policy:?})"),
        }
    }

    fn select_card(self, game: &SuecaSimulatorGame, seeds: DecisionSeed) -> u8 {
        match self {
            Self::Heuristic(policy) => {
                select_card_with_policy(game, game.state.current_player, policy)
            }
            Self::Pimc(policy, worlds) => {
                let objective = if game.state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::StrictWin
                };
                let stats = solve_pimc_rollout_stats_serial_with_policy(
                    game,
                    worlds,
                    seeds.for_state(&game.state),
                    policy,
                );
                select_best_move(&stats, objective).expect("non-terminal state has a legal move")
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DecisionSeed {
    base_seed: u64,
    deal_idx: usize,
    orientation: u8,
}

impl DecisionSeed {
    fn for_state(self, state: &GameState) -> u64 {
        [
            self.deal_idx as u64,
            u64::from(self.orientation),
            u64::from(state.trick_number),
            u64::from(state.cards_played_in_trick),
            u64::from(state.current_player),
        ]
        .into_iter()
        .fold(self.base_seed, |seed, field| splitmix64(seed ^ field))
    }
}

fn splitmix64(seed: u64) -> u64 {
    let value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    challenger: Player,
    opponent: Player,
    seeds: DecisionSeed,
) -> u8 {
    while !game.state.is_terminal() {
        let player = if game.state.current_player % 2 == seeds.orientation {
            challenger
        } else {
            opponent
        };
        let card = player.select_card(&game, seeds);
        play_legal(&mut game, card);
    }
    team_points(&game.state, seeds.orientation)
}

fn run_matchup(deals: &[SuecaSimulatorGame], base_seed: u64, challenger: Player, opponent: Player) {
    let challenger_label = challenger.label();
    let opponent_label = opponent.label();
    let start = Instant::now();
    let outcomes: Vec<[u8; 2]> = deals
        .par_iter()
        .enumerate()
        .map(|(deal_idx, &game)| {
            [0, 1].map(|orientation| {
                let seeds = DecisionSeed {
                    base_seed,
                    deal_idx,
                    orientation,
                };
                play_hand(game, challenger, opponent, seeds)
            })
        })
        .collect();
    let elapsed = start.elapsed();

    // Summarize in deal order so Rayon scheduling cannot change the results.
    let mut points = PairedDifferences::default();
    let mut wins = PairedDifferences::default();
    let mut losses = PairedDifferences::default();
    let mut win_margin = PairedDifferences::default();
    let mut match_points = PairedDifferences::default();
    let mut ties = 0;
    for hands in outcomes {
        let deal_wins = hands.iter().filter(|&&pts| pts > TIE_POINTS).count();
        let deal_losses = hands.iter().filter(|&&pts| pts < TIE_POINTS).count();
        ties += 2 - deal_wins - deal_losses;
        let [a, b] = hands;
        points.add((f64::from(a) + f64::from(b)) / 2.0);
        wins.add(deal_wins as f64 / 2.0);
        losses.add(deal_losses as f64 / 2.0);
        win_margin.add((deal_wins as f64 - deal_losses as f64) / 2.0);
        match_points.add((f64::from(net_match_points(a)) + f64::from(net_match_points(b))) / 2.0);
    }

    let n = deals.len();
    println!("\n{challenger_label} vs {opponent_label} ({n} paired deals)");
    println!("  Card points: {}", points.summary(n, 1.0));
    println!(
        "  Challenger individual strict wins: {}%",
        wins.summary(n, 100.0)
    );
    println!(
        "  Opponent individual strict wins: {}%",
        losses.summary(n, 100.0)
    );
    println!("  Individual ties: {ties}/{}", 2 * n);
    println!(
        "  Individual win margin: {} pp",
        win_margin.summary(n, 100.0)
    );
    println!("  Net match points: {}", match_points.summary(n, 1.0));
    eprintln!(
        "{challenger_label} vs {opponent_label} | Wall clock {:.3}s",
        elapsed.as_secs_f64()
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let heur_deals = args.next().map_or(50_000, |value| {
        value
            .parse::<usize>()
            .expect("heur_deals must be a positive integer")
    });
    let pimc_deals = args.next().map_or(2_000, |value| {
        value
            .parse::<usize>()
            .expect("pimc_deals must be a positive integer")
    });
    let worlds = args.next().map_or(32, |value| {
        value
            .parse::<usize>()
            .expect("worlds must be a positive integer")
    });
    let seed = args.next().map_or(741_852, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        heur_deals > 0 && pimc_deals > 0 && worlds > 0 && args.next().is_none(),
        "usage: pimc_rollout_upgrade [heur_deals] [pimc_deals] [worlds] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let deals: Vec<_> = (0..heur_deals.max(pimc_deals))
        .map(|_| random_deal(&mut rng))
        .collect();
    use RolloutPolicy::{FeedAndLead, FeedD3b, HeuristicCurrent, V2All};
    let current = Player::Heuristic(HeuristicCurrent);

    println!("PIMC rollout upgrade benchmark | worlds={worlds} | seed={seed}");
    println!("Both seat orientations per deal. Deal-clustered normal 95% confidence intervals.");
    println!("\nPart 1 | Standalone policies vs Heuristic(current)");
    for policy in [FeedD3b, FeedAndLead, V2All] {
        run_matchup(
            &deals[..heur_deals],
            seed,
            Player::Heuristic(policy),
            current,
        );
    }
    println!("\nPart 2 | PIMC-LateStrictWin vs Heuristic(current)");
    for policy in [HeuristicCurrent, FeedD3b, FeedAndLead, V2All] {
        run_matchup(
            &deals[..pimc_deals],
            seed,
            Player::Pimc(policy, worlds),
            current,
        );
    }
    println!("\nPart 3 | PIMC-LateStrictWin head-to-head");
    for (challenger, opponent) in [
        (FeedD3b, HeuristicCurrent),
        (FeedAndLead, HeuristicCurrent),
        (V2All, HeuristicCurrent),
        (V2All, FeedAndLead),
        (FeedAndLead, FeedD3b),
    ] {
        run_matchup(
            &deals[..pimc_deals],
            seed,
            Player::Pimc(challenger, worlds),
            Player::Pimc(opponent, worlds),
        );
    }
}
