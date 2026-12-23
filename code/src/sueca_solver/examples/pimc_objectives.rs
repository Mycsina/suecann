#[allow(dead_code)]
mod strategy;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::select_card_heuristic;
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial,
};
use sueca_solver::simulator::SuecaSimulatorGame;

#[derive(Clone, Copy)]
enum Player {
    HeuristicCurrent,
    Pimc(PimcObjective, usize),
    /// Uses CardPoints on tricks 1..=5 (low-variance cushion building) and
    /// StrictWin on tricks 6..=10 (threshold-aware endgame play).
    PimcLateStrictWin(usize),
    /// Uses CardPoints on tricks 1..=5 and NetMatchPoints on tricks 6..=10.
    PimcLateMatchPts(usize),
}

impl Player {
    fn label(self) -> String {
        match self {
            Self::HeuristicCurrent => "Heuristic(current)".to_string(),
            Self::Pimc(PimcObjective::CardPoints, w) => format!("PIMC-Points({w})"),
            Self::Pimc(PimcObjective::StrictWin, w) => format!("PIMC-StrictWin({w})"),
            Self::Pimc(PimcObjective::WinWithHalfTie, w) => format!("PIMC-WinHalfTie({w})"),
            Self::Pimc(PimcObjective::NetMatchPoints, w) => format!("PIMC-MatchPts({w})"),
            Self::PimcLateStrictWin(w) => format!("PIMC-LateStrictWin({w})"),
            Self::PimcLateMatchPts(w) => format!("PIMC-LateMatchPts({w})"),
        }
    }

    fn select_card(self, game: &SuecaSimulatorGame, step_seed: u64) -> u8 {
        match self {
            Self::HeuristicCurrent => select_card_heuristic(game, game.state.current_player),
            Self::Pimc(objective, worlds) => {
                let stats = solve_pimc_rollout_stats_serial(game, worlds, step_seed);
                select_best_move(&stats, objective)
                    .expect("non-terminal state has at least one legal move")
            }
            Self::PimcLateStrictWin(worlds) => {
                let objective = if game.state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::StrictWin
                };
                let stats = solve_pimc_rollout_stats_serial(game, worlds, step_seed);
                select_best_move(&stats, objective)
                    .expect("non-terminal state has at least one legal move")
            }
            Self::PimcLateMatchPts(worlds) => {
                let objective = if game.state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::NetMatchPoints
                };
                let stats = solve_pimc_rollout_stats_serial(game, worlds, step_seed);
                select_best_move(&stats, objective)
                    .expect("non-terminal state has at least one legal move")
            }
        }
    }
}

fn play_hand(mut game: SuecaSimulatorGame, team_02: Player, team_13: Player, hand_seed: u64) -> u8 {
    let mut step = 0u64;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let player = if seat % 2 == 0 { team_02 } else { team_13 };
        let step_seed = hand_seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let card = player.select_card(&game, step_seed);
        play_legal(&mut game, card);
        step += 1;
    }
    team_points(&game.state, 0)
}

#[derive(Clone, Copy)]
struct PairedDealOutcome {
    /// Challenger points when sitting at seats (0, 2).
    pts_a: u8,
    /// Challenger points when sitting at seats (1, 3).
    pts_b: u8,
}

#[derive(Default)]
struct MatchupSummary {
    deals: usize,
    hand_wins_challenger: usize,
    hand_wins_opponent: usize,
    hand_ties: usize,
    paired_wins_challenger: usize,
    paired_wins_opponent: usize,
    paired_ties: usize,
    hand_points: PairedDifferences,
    hand_point_excess: PairedDifferences,
    hand_strict_win_margin: PairedDifferences,
    hand_match_points: PairedDifferences,
    paired_win_margin: PairedDifferences,
}

impl MatchupSummary {
    fn add(&mut self, outcome: PairedDealOutcome) {
        self.deals += 1;
        let hands = [outcome.pts_a, outcome.pts_b];
        let mut deal_win_margin = 0.0;
        let mut deal_match_pts = 0.0;
        let mut deal_pts = 0.0;
        for pts in hands {
            deal_pts += f64::from(pts);
            deal_match_pts += f64::from(net_match_points(pts));
            if pts > TIE_POINTS {
                self.hand_wins_challenger += 1;
                deal_win_margin += 1.0;
            } else if pts < TIE_POINTS {
                self.hand_wins_opponent += 1;
                deal_win_margin -= 1.0;
            } else {
                self.hand_ties += 1;
            }
        }
        // Average per hand within the deal so deal-clustered CIs account for seat-swap pairing.
        let mean_pts = deal_pts / 2.0;
        self.hand_points.add(mean_pts);
        self.hand_point_excess.add(mean_pts - f64::from(TIE_POINTS));
        self.hand_strict_win_margin.add(deal_win_margin / 2.0);
        self.hand_match_points.add(deal_match_pts / 2.0);

        let sum_pts = u16::from(outcome.pts_a) + u16::from(outcome.pts_b);
        let paired_margin = match sum_pts.cmp(&(2 * u16::from(TIE_POINTS))) {
            std::cmp::Ordering::Greater => {
                self.paired_wins_challenger += 1;
                1.0
            }
            std::cmp::Ordering::Less => {
                self.paired_wins_opponent += 1;
                -1.0
            }
            std::cmp::Ordering::Equal => {
                self.paired_ties += 1;
                0.0
            }
        };
        self.paired_win_margin.add(paired_margin);
    }

    fn print(&self, challenger: &str, opponent: &str) {
        let total_hands = 2 * self.deals;
        let nh = total_hands as f64;
        let nd = self.deals as f64;
        println!("\n{challenger} vs {opponent} (paired deals={}, hands={total_hands})", self.deals);
        println!(
            "  Individual hands: wins {} ({:.2}%), losses {} ({:.2}%), ties {} ({:.2}%)",
            self.hand_wins_challenger,
            100.0 * self.hand_wins_challenger as f64 / nh,
            self.hand_wins_opponent,
            100.0 * self.hand_wins_opponent as f64 / nh,
            self.hand_ties,
            100.0 * self.hand_ties as f64 / nh,
        );
        println!(
            "  Individual-hand win margin (challenger - opponent): {} pp",
            self.hand_strict_win_margin.summary(self.deals, 100.0),
        );
        println!(
            "  Individual-hand card points: mean {}, excess over 60: {}",
            self.hand_points.summary(self.deals, 1.0),
            self.hand_point_excess.summary(self.deals, 1.0),
        );
        println!(
            "  Individual-hand net match points: {}",
            self.hand_match_points.summary(self.deals, 1.0),
        );
        println!(
            "  Paired-deal wins (mean pts > 60): {} ({:.2}%), losses {} ({:.2}%), ties {} ({:.2}%), margin {} pp",
            self.paired_wins_challenger,
            100.0 * self.paired_wins_challenger as f64 / nd,
            self.paired_wins_opponent,
            100.0 * self.paired_wins_opponent as f64 / nd,
            self.paired_ties,
            100.0 * self.paired_ties as f64 / nd,
            self.paired_win_margin.summary(self.deals, 100.0),
        );
    }
}

fn run_matchup(
    deals: &[(SuecaSimulatorGame, u64)],
    challenger: Player,
    opponent: Player,
) -> MatchupSummary {
    let outcomes: Vec<PairedDealOutcome> = deals
        .par_iter()
        .map(|&(game, deal_seed)| {
            // Pair the two orientations on the same deal; use distinct RNG streams for A and B.
            let pts_a = play_hand(game, challenger, opponent, deal_seed ^ 0xA5A5_A5A5_A5A5_A5A5);
            let opp_pts_b = play_hand(game, opponent, challenger, deal_seed ^ 0x5A5A_5A5A_5A5A_5A5A);
            PairedDealOutcome {
                pts_a,
                pts_b: 120 - opp_pts_b,
            }
        })
        .collect();
    let mut summary = MatchupSummary::default();
    for o in outcomes {
        summary.add(o);
    }
    summary
}

#[derive(Default, Clone, Copy)]
struct DisagreementBucket {
    decisions: usize,
    pts_vs_win: usize,
    pts_vs_mp: usize,
    win_vs_mp: usize,
}

impl DisagreementBucket {
    fn merge(&mut self, other: &Self) {
        self.decisions += other.decisions;
        self.pts_vs_win += other.pts_vs_win;
        self.pts_vs_mp += other.pts_vs_mp;
        self.win_vs_mp += other.win_vs_mp;
    }

    fn print(&self, label: &str) {
        if self.decisions == 0 {
            println!("  {label:<24} n=0");
            return;
        }
        let n = self.decisions as f64;
        println!(
            "  {label:<24} n={:>6} | pts!=win {:5.2}% ({:>5}) | pts!=mp {:5.2}% ({:>5}) | win!=mp {:5.2}% ({:>5})",
            self.decisions,
            100.0 * self.pts_vs_win as f64 / n,
            self.pts_vs_win,
            100.0 * self.pts_vs_mp as f64 / n,
            self.pts_vs_mp,
            100.0 * self.win_vs_mp as f64 / n,
            self.win_vs_mp,
        );
    }
}

fn measure_disagreements(deals: &[(SuecaSimulatorGame, u64)], worlds: usize) {
    let sample_deals = &deals[..deals.len().min(400)];
    let (overall, by_phase, by_score) = sample_deals
        .par_iter()
        .fold(
            || {
                (
                    DisagreementBucket::default(),
                    [DisagreementBucket::default(); 3],
                    [DisagreementBucket::default(); 3],
                )
            },
            |mut acc, &(mut game, deal_seed)| {
                let mut step = 0u64;
                while !game.state.is_terminal() {
                    let legal_count = game.state.legal_moves().count_ones();
                    let seat = game.state.current_player;
                    let step_seed = deal_seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let card = if legal_count > 1 {
                        let stats = solve_pimc_rollout_stats_serial(&game, worlds, step_seed);
                        let c_pts = select_best_move(&stats, PimcObjective::CardPoints).unwrap();
                        let c_win = select_best_move(&stats, PimcObjective::StrictWin).unwrap();
                        let c_mp = select_best_move(&stats, PimcObjective::NetMatchPoints).unwrap();

                        let phase = match game.state.trick_number {
                            0..=2 => 0,
                            3..=5 => 1,
                            _ => 2,
                        };
                        let own = if seat % 2 == 0 {
                            game.state.team_02_score
                        } else {
                            game.state.team_13_score
                        };
                        let opp = if seat % 2 == 0 {
                            game.state.team_13_score
                        } else {
                            game.state.team_02_score
                        };
                        // 0: neither team >= 60 (live hand), 1: already clinched (>60) or lost (opp>60),
                        // 2: razor edge (either team 45..=60 and neither >60)
                        let score_band = if own > 60 || opp > 60 {
                            2
                        } else if own >= 40 || opp >= 40 {
                            1
                        } else {
                            0
                        };

                        for bucket in [
                            &mut acc.0,
                            &mut acc.1[phase],
                            &mut acc.2[score_band],
                        ] {
                            bucket.decisions += 1;
                            bucket.pts_vs_win += usize::from(c_pts != c_win);
                            bucket.pts_vs_mp += usize::from(c_pts != c_mp);
                            bucket.win_vs_mp += usize::from(c_win != c_mp);
                        }
                        c_pts
                    } else {
                        game.state.legal_moves().trailing_zeros() as u8
                    };
                    play_legal(&mut game, card);
                    step += 1;
                }
                acc
            },
        )
        .reduce(
            || {
                (
                    DisagreementBucket::default(),
                    [DisagreementBucket::default(); 3],
                    [DisagreementBucket::default(); 3],
                )
            },
            |mut a, b| {
                a.0.merge(&b.0);
                for i in 0..3 {
                    a.1[i].merge(&b.1[i]);
                    a.2[i].merge(&b.2[i]);
                }
                a
            },
        );

    println!(
        "\nObjective disagreement rate on identical PIMC-{worlds} rollouts ({} deals, non-forced moves):",
        sample_deals.len()
    );
    overall.print("Overall");
    by_phase[0].print("Early (tricks 1-3)");
    by_phase[1].print("Mid (tricks 4-6)");
    by_phase[2].print("Late (tricks 7-10)");
    by_score[0].print("Score <40 both");
    by_score[1].print("Close (40-60, live)");
    by_score[2].print("Outcome clinched (>60)");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let n_deals = args.next().map_or(2_000, |v| {
        v.parse::<usize>().expect("deal count must be an integer")
    });
    let n_worlds = args.next().map_or(32, |v| {
        v.parse::<usize>().expect("worlds must be an integer")
    });
    let seed = args.next().map_or(515_023, |v| {
        v.parse::<u64>().expect("seed must be an unsigned integer")
    });
    assert!(
        n_deals > 0 && n_worlds > 0 && args.next().is_none(),
        "usage: pimc_objectives [paired_deals] [n_worlds] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let deals: Vec<(SuecaSimulatorGame, u64)> = (0..n_deals)
        .map(|_| (random_deal(&mut rng), rng.random::<u64>()))
        .collect();

    println!("Multi-objective PIMC benchmark: paired_deals={n_deals} ({} hands), n_worlds={n_worlds}, seed={seed}", 2 * n_deals);
    println!("Each deal is played in both seat orientations (0,2 vs 1,3 and swapped).");
    println!("Confidence intervals are deal-clustered normal 95% intervals.");

    let heur = Player::HeuristicCurrent;
    let pts = Player::Pimc(PimcObjective::CardPoints, n_worlds);
    let win = Player::Pimc(PimcObjective::StrictWin, n_worlds);
    let mp = Player::Pimc(PimcObjective::NetMatchPoints, n_worlds);
    let late_win = Player::PimcLateStrictWin(n_worlds);
    let late_mp = Player::PimcLateMatchPts(n_worlds);

    let matchups = [
        (pts, heur),
        (win, heur),
        (mp, heur),
        (late_win, heur),
        (win, pts),
        (mp, pts),
        (late_win, pts),
        (late_mp, pts),
        (win, mp),
    ];

    for (challenger, opponent) in matchups {
        let summary = run_matchup(&deals, challenger, opponent);
        summary.print(&challenger.label(), &opponent.label());
    }

    measure_disagreements(&deals, n_worlds);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_summary_tracks_individual_and_paired_metrics_distinctly() {
        // Deal 1: safe 61 + 61 -> both individual hands won, paired won, +1 excess, +1.0 net MP.
        // Deal 2: risky 95 + 40 -> 1 win, 1 loss, paired mean 67.5 > 60 (paired win!), +7.5 excess, +0.5 net MP.
        let mut s = MatchupSummary::default();
        s.add(PairedDealOutcome { pts_a: 61, pts_b: 61 });
        s.add(PairedDealOutcome { pts_a: 95, pts_b: 40 });
        assert_eq!(s.deals, 2);
        assert_eq!(s.hand_wins_challenger, 3);
        assert_eq!(s.hand_wins_opponent, 1);
        assert_eq!(s.hand_ties, 0);
        assert_eq!(s.paired_wins_challenger, 2);
        assert_eq!(s.paired_wins_opponent, 0);
    }

    #[test]
    fn symmetric_matchup_on_swapped_deal_conserves_points() {
        let mut rng = StdRng::seed_from_u64(42);
        let game = random_deal(&mut rng);
        let a = play_hand(game, Player::HeuristicCurrent, Player::HeuristicCurrent, 1);
        let b = play_hand(game, Player::HeuristicCurrent, Player::HeuristicCurrent, 2);
        assert_eq!(a, b);
    }
}
