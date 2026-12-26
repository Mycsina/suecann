#[allow(dead_code)]
mod strategy;

use std::io;
use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT};
use sueca_solver::handbook::SurgicalConfig;
use sueca_solver::neural::{
    NeuralNet, NeuralObservation, NeuralOutput, NeuralSelectMode, PlayHistory, canonical_card,
    engine_card, exact_public_marginals_for_game, rel_seat,
};
use sueca_solver::pimc::{ExactWorldSampler, net_match_points};
use sueca_solver::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const ACE_RANK: u8 = 9;
const SEVEN_RANK: u8 = 8;

fn select_qhybrid_from_output(
    out: &NeuralOutput,
    legal_mask: u64,
    trump: u8,
    trick_number: u8,
) -> u8 {
    let late = trick_number >= 5;
    let mut best_canon = 0u8;
    let mut best_pri = f32::NEG_INFINITY;
    let mut best_sec = f32::NEG_INFINITY;
    let mut first = true;
    let mut rem = legal_mask;
    while rem != 0 {
        let eng = rem.trailing_zeros() as u8;
        rem &= rem - 1;
        let canon = canonical_card(eng, trump);
        let (pri, sec) = if late {
            (out.q_win_prob[canon as usize], out.q_pts[canon as usize])
        } else {
            (out.q_pts[canon as usize], 0.0)
        };
        let better = if first {
            true
        } else {
            pri.total_cmp(&best_pri)
                .then_with(|| sec.total_cmp(&best_sec))
                .then_with(|| best_canon.cmp(&canon))
                .is_gt()
        };
        if better {
            first = false;
            best_canon = canon;
            best_pri = pri;
            best_sec = sec;
        }
    }
    engine_card(best_canon, trump)
}

#[derive(Clone, Copy)]
enum SliceMode {
    FullHandbook,
    LeadOnly,
    FollowOppWinning,
    FollowPartnerWinning,
    VoidPartnerWinning,
    VoidOppWinning,
    EarlyTricks0To2,
    MidTricks3To5,
    LateTricks6To9,
}

impl SliceMode {
    fn label(self) -> &'static str {
        match self {
            Self::FullHandbook => "Full Handbook (all turns)",
            Self::LeadOnly => "Swap Lead only",
            Self::FollowOppWinning => "Swap Follow (opp winning)",
            Self::FollowPartnerWinning => "Swap Follow (partner winning)",
            Self::VoidPartnerWinning => "Swap Void (partner winning)",
            Self::VoidOppWinning => "Swap Void (opp winning / ruff)",
            Self::EarlyTricks0To2 => "Swap Early tricks (1 to 3)",
            Self::MidTricks3To5 => "Swap Mid tricks (4 to 6)",
            Self::LateTricks6To9 => "Swap Late tricks (7 to 10)",
        }
    }

    fn matches(self, game: &SuecaSimulatorGame) -> bool {
        let state = &game.state;
        let seat = state.current_player;
        let hand = state.hands[usize::from(seat)];
        let is_lead = game.current_trick_len == 0;
        let can_follow = !is_lead && (hand & (0x3ffu64 << (10 * state.led_suit))) != 0;
        let partner_winning = !is_lead && state.current_trick_winner == (seat ^ 2);
        match self {
            Self::FullHandbook => true,
            Self::LeadOnly => is_lead,
            Self::FollowOppWinning => can_follow && !partner_winning,
            Self::FollowPartnerWinning => can_follow && partner_winning,
            Self::VoidPartnerWinning => !is_lead && !can_follow && partner_winning,
            Self::VoidOppWinning => !is_lead && !can_follow && !partner_winning,
            Self::EarlyTricks0To2 => state.trick_number <= 2,
            Self::MidTricks3To5 => (3..=5).contains(&state.trick_number),
            Self::LateTricks6To9 => state.trick_number >= 6,
        }
    }
}

#[derive(Clone, Copy)]
enum HistoryAblation {
    ZeroHistory,
    CurrentTrickOnly,
    ScramblePartnerHistory,
    ScrambleLeftOppHistory,
    ScrambleRightOppHistory,
    ScrambleBothOppsHistory,
}

impl HistoryAblation {
    fn label(self) -> &'static str {
        match self {
            Self::ZeroHistory => "Zero GRU history (seq_len=0)",
            Self::CurrentTrickOnly => "Current trick only (drop prior tricks)",
            Self::ScramblePartnerHistory => "Scramble Partner prior plays",
            Self::ScrambleLeftOppHistory => "Scramble Left-Opp prior plays",
            Self::ScrambleRightOppHistory => "Scramble Right-Opp prior plays",
            Self::ScrambleBothOppsHistory => "Scramble Both-Opps prior plays",
        }
    }

    fn choose(
        self,
        net: &NeuralNet,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        seed: u64,
    ) -> u8 {
        let legal = game.state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let mut obs = NeuralObservation::encode(game, history);
        let prior_len = usize::from(game.state.trick_number) * 4;
        match self {
            Self::ZeroHistory => {
                obs.seq_len = 0;
            }
            Self::CurrentTrickOnly => {
                let cur_len = game.current_trick_len;
                for i in 0..cur_len {
                    obs.history_cards[i] = obs.history_cards[prior_len + i];
                    obs.history_seats[i] = obs.history_seats[prior_len + i];
                }
                obs.seq_len = cur_len;
            }
            Self::ScramblePartnerHistory
            | Self::ScrambleLeftOppHistory
            | Self::ScrambleRightOppHistory
            | Self::ScrambleBothOppsHistory => {
                let mut rng = StdRng::seed_from_u64(
                    seed ^ ((history.len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                let match_seat = |rel: u8| match self {
                    Self::ScramblePartnerHistory => rel == 2,
                    Self::ScrambleLeftOppHistory => rel == 3,
                    Self::ScrambleRightOppHistory => rel == 1,
                    Self::ScrambleBothOppsHistory => rel == 1 || rel == 3,
                    _ => false,
                };
                let indices: Vec<usize> = (0..prior_len)
                    .filter(|&t| match_seat(obs.history_seats[t]))
                    .collect();
                if indices.len() >= 2 {
                    let mut cards: Vec<u8> =
                        indices.iter().map(|&t| obs.history_cards[t]).collect();
                    cards.shuffle(&mut rng);
                    for (&t, card) in indices.iter().zip(cards) {
                        obs.history_cards[t] = card;
                    }
                }
            }
        }
        let out = net.forward_observation(&obs);
        select_qhybrid_from_output(&out, legal, game.state.trump, game.state.trick_number)
    }
}

fn run_exp1a_phase_role_swap(net: &NeuralNet, deals: &[SuecaSimulatorGame]) {
    println!("=========================================================================");
    println!(
        "EXPERIMENT 1A: Phase & Role Swap (Handbook replacing v3_s2 on one slice, {} deals)",
        deals.len()
    );
    println!("Both focal seats use v3_s2 except on the swapped slice; opponents are v3_s2.");
    println!("=========================================================================");
    println!(
        "| {:<32} | {:>12} | {:>24} | {:>24} | {:>10} |",
        "Swapped slice", "Swapped/hand", "Card points delta", "Win margin delta (pp)", "Loss/move"
    );
    println!("| --- | ---: | ---: | ---: | ---: |");

    let modes = [
        SliceMode::FullHandbook,
        SliceMode::LeadOnly,
        SliceMode::FollowOppWinning,
        SliceMode::FollowPartnerWinning,
        SliceMode::VoidPartnerWinning,
        SliceMode::VoidOppWinning,
        SliceMode::EarlyTricks0To2,
        SliceMode::MidTricks3To5,
        SliceMode::LateTricks6To9,
    ];

    for mode in modes {
        let rows: Vec<_> = deals
            .par_iter()
            .map(|&deal| {
                let mut pts_sum = 0.0;
                let mut margin_sum = 0.0;
                let mut swapped_non_forced = 0u64;
                for focal in 0..2u8 {
                    let mut game = deal;
                    let mut history = PlayHistory::new();
                    let mut played = 0u64;
                    while !game.state.is_terminal() {
                        let s = game.state.current_player;
                        let legal = game.state.legal_moves();
                        let c = if s % 2 == focal && mode.matches(&game) {
                            if !legal.is_power_of_two() {
                                swapped_non_forced += 1;
                            }
                            SurgicalConfig::HANDBOOK_PLAY.choose(&game, played)
                        } else {
                            net.select_card_neural(&game, &history, NeuralSelectMode::QHybrid)
                        };
                        play_legal(&mut game, c);
                        history.push(c, s);
                        played |= 1u64 << c;
                    }
                    let pts = team_points(&game.state, focal);
                    let w = f64::from(pts > TIE_POINTS);
                    let l = f64::from(pts < TIE_POINTS);
                    pts_sum += f64::from(pts) - 60.0;
                    margin_sum += w - l;
                }
                (pts_sum / 2.0, margin_sum / 2.0, swapped_non_forced as f64 / 2.0)
            })
            .collect();

        let mut pts_diff = PairedDifferences::default();
        let mut margin_diff = PairedDifferences::default();
        let mut swapped_total = 0.0;
        for (p, m, sw) in &rows {
            pts_diff.add(*p);
            margin_diff.add(*m);
            swapped_total += *sw;
        }
        let n = deals.len();
        let avg_swapped = swapped_total / n as f64;
        let mean_margin_pp = (rows.iter().map(|r| r.1).sum::<f64>() / n as f64) * 100.0;
        let loss_per_move = if avg_swapped > 0.0 {
            mean_margin_pp / avg_swapped
        } else {
            0.0
        };
        println!(
            "| {:<32} | {:>12.2} | {:>24} | {:>24} | {:>+9.3}pp |",
            mode.label(),
            avg_swapped,
            pts_diff.summary(n, 1.0),
            margin_diff.summary(n, 100.0),
            loss_per_move
        );
    }
}

fn run_exp1b_history_masking(net: &NeuralNet, deals: &[SuecaSimulatorGame], seed: u64) {
    println!("\n=========================================================================");
    println!(
        "EXPERIMENT 1B: GRU History & Seat-Masking Ablations vs full v3_s2 ({} deals)",
        deals.len()
    );
    println!("State features (played_mask + voids) stay intact; only GRU history tokens change.");
    println!("=========================================================================");
    println!(
        "| {:<38} | {:>24} | {:>24} | {:>22} |",
        "History ablation (2-seat vs v3_s2)", "Card points delta", "Win margin delta (pp)", "Net match points"
    );
    println!("| --- | ---: | ---: | ---: |");

    let ablations = [
        HistoryAblation::ZeroHistory,
        HistoryAblation::CurrentTrickOnly,
        HistoryAblation::ScramblePartnerHistory,
        HistoryAblation::ScrambleLeftOppHistory,
        HistoryAblation::ScrambleRightOppHistory,
        HistoryAblation::ScrambleBothOppsHistory,
    ];

    for ab in ablations {
        let rows: Vec<_> = deals
            .par_iter()
            .enumerate()
            .map(|(idx, &deal)| {
                let mut pts_sum = 0.0;
                let mut margin_sum = 0.0;
                let mut mp_sum = 0.0;
                for focal in 0..2u8 {
                    let mut game = deal;
                    let mut history = PlayHistory::new();
                    while !game.state.is_terminal() {
                        let s = game.state.current_player;
                        let c = if s % 2 == focal {
                            ab.choose(net, &game, &history, seed ^ (idx as u64) ^ u64::from(focal))
                        } else {
                            net.select_card_neural(&game, &history, NeuralSelectMode::QHybrid)
                        };
                        play_legal(&mut game, c);
                        history.push(c, s);
                    }
                    let pts = team_points(&game.state, focal);
                    let w = f64::from(pts > TIE_POINTS);
                    let l = f64::from(pts < TIE_POINTS);
                    pts_sum += f64::from(pts) - 60.0;
                    margin_sum += w - l;
                    mp_sum += f64::from(net_match_points(pts));
                }
                (pts_sum / 2.0, margin_sum / 2.0, mp_sum / 2.0)
            })
            .collect();

        let mut pts_d = PairedDifferences::default();
        let mut mar_d = PairedDifferences::default();
        let mut mp_d = PairedDifferences::default();
        for (p, m, mp) in rows {
            pts_d.add(p);
            mar_d.add(m);
            mp_d.add(mp);
        }
        let n = deals.len();
        println!(
            "| {:<38} | {:>24} | {:>24} | {:>22} |",
            ab.label(),
            pts_d.summary(n, 1.0),
            mar_d.summary(n, 100.0),
            mp_d.summary(n, 1.0),
        );
    }
}

#[derive(Default)]
struct BeliefBucket {
    count: u64,
    net_nll: f64,
    pub_nll: f64,
}

impl BeliefBucket {
    fn add(&mut self, p_net: f64, p_pub: f64) {
        self.count += 1;
        self.net_nll += -p_net.max(1e-7).ln();
        self.pub_nll += -p_pub.max(1e-7).ln();
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.net_nll += other.net_nll;
        self.pub_nll += other.pub_nll;
    }

    fn summary(&self) -> String {
        if self.count == 0 {
            return "n=0".to_string();
        }
        let net = self.net_nll / self.count as f64;
        let pub_m = self.pub_nll / self.count as f64;
        format!(
            "n={:>7} | net={:.4} | pub={:.4} | gain={:+.4} nats",
            self.count,
            net,
            pub_m,
            net - pub_m
        )
    }
}

fn run_exp2a_belief_decomposition(net: &NeuralNet, deals: &[SuecaSimulatorGame]) {
    println!("\n=========================================================================");
    println!(
        "EXPERIMENT 2A: Partner vs Opponent Belief Decomposition ({} v3_s2 self-play deals)",
        deals.len()
    );
    println!("Negative gain (net - exact_public) means sharper inference than public voids alone.");
    println!("=========================================================================");

    // Buckets: [0]=RightOpp (rel 1), [1]=Partner (rel 2), [2]=LeftOpp (rel 3)
    // Card classes for Partner: Trumps, Aces, Sevens, Honors (K/J/Q), Zero-point
    // Triggering contexts for Partner's high cards (Trumps/Aces/Sevens):
    //   [0]=Partner led this trick (trick_len == 2), [1]=Partner just discarded off-suit in prev trick, [2]=All tricks 1..7
    #[derive(Default)]
    struct Acc {
        by_seat: [BeliefBucket; 3],
        partner_by_class: [BeliefBucket; 5],
        opps_by_class: [BeliefBucket; 5],
        partner_key_by_trigger: [BeliefBucket; 3],
    }

    let totals = deals
        .par_iter()
        .fold(Acc::default, |mut acc, &deal| {
            let mut game = deal;
            let mut history = PlayHistory::new();
            let mut played = 0u64;
            let mut last_partner_discarded = [false; 4];

            while !game.state.is_terminal() {
                let seat = game.state.current_player;
                let trump = game.state.trump;
                if game.state.trick_number >= 1 && game.state.trick_number <= 7 {
                    if let Some(pub_m) = exact_public_marginals_for_game(&game, &history) {
                        let obs = NeuralObservation::encode(&game, &history);
                        let out = net.forward_observation(&obs);
                        let unseen = DECK & !game.state.hands[usize::from(seat)] & !played;
                        let partner_seat = seat ^ 2;
                        let partner_led_this_trick =
                            game.current_trick_len == 2 && game.current_trick_seats[0] == partner_seat;

                        let mut rem = unseen;
                        while rem != 0 {
                            let card = rem.trailing_zeros() as u8;
                            rem &= rem - 1;
                            let owner = (0..4u8)
                                .find(|&p| (game.state.hands[usize::from(p)] & (1u64 << card)) != 0)
                                .unwrap();
                            let rel = rel_seat(owner, seat); // 1=RHO, 2=Partner, 3=LHO
                            let idx = usize::from(rel - 1);
                            let canon = canonical_card(card, trump) as usize;
                            let p_net = f64::from(out.belief_probs[canon][idx]);
                            let p_pub = pub_m[usize::from(card)][usize::from(owner)];

                            acc.by_seat[idx].add(p_net, p_pub);

                            let s = CARD_SUIT[usize::from(card)];
                            let r = CARD_RANK[usize::from(card)];
                            let pts = CARD_POINTS[usize::from(card)];
                            let cls = if s == trump {
                                0
                            } else if r == ACE_RANK {
                                1
                            } else if r == SEVEN_RANK {
                                2
                            } else if pts > 0 {
                                3
                            } else {
                                4
                            };
                            if rel == 2 {
                                acc.partner_by_class[cls].add(p_net, p_pub);
                                if cls <= 2 {
                                    acc.partner_key_by_trigger[2].add(p_net, p_pub);
                                    if partner_led_this_trick {
                                        acc.partner_key_by_trigger[0].add(p_net, p_pub);
                                    }
                                    if last_partner_discarded[usize::from(seat)] {
                                        acc.partner_key_by_trigger[1].add(p_net, p_pub);
                                    }
                                }
                            } else {
                                acc.opps_by_class[cls].add(p_net, p_pub);
                            }
                        }
                    }
                }

                let c = net.select_card_neural(&game, &history, NeuralSelectMode::QHybrid);
                // Track if this seat discarded off-suit (void, non-trump) for its partner's next view
                let partner_of_actor = seat ^ 2;
                let was_offsuit_discard = game.current_trick_len > 0
                    && CARD_SUIT[usize::from(c)] != game.state.led_suit
                    && CARD_SUIT[usize::from(c)] != trump;
                last_partner_discarded[usize::from(partner_of_actor)] = was_offsuit_discard;

                play_legal(&mut game, c);
                history.push(c, seat);
                played |= 1u64 << c;
            }
            acc
        })
        .reduce(Acc::default, |mut a, b| {
            for i in 0..3 {
                a.by_seat[i].merge(&b.by_seat[i]);
                a.partner_key_by_trigger[i].merge(&b.partner_key_by_trigger[i]);
            }
            for i in 0..5 {
                a.partner_by_class[i].merge(&b.partner_by_class[i]);
                a.opps_by_class[i].merge(&b.opps_by_class[i]);
            }
            a
        });

    let seat_names = ["Right opponent (rel 1)", "Partner        (rel 2)", "Left opponent  (rel 3)"];
    println!("\nBy unseen card owner:");
    for (name, bucket) in seat_names.iter().zip(&totals.by_seat) {
        println!("  {name}: {}", bucket.summary());
    }

    let class_names = ["Trumps", "Non-trump Aces", "Non-trump Sevens", "K / J / Q", "Zero-point"];
    println!("\nPartner cards by class (vs Opponents):");
    for (i, name) in class_names.iter().enumerate() {
        println!("  {name:<18} Partner  -> {}", totals.partner_by_class[i].summary());
        println!("  {name:<18} Opp avg  -> {}", totals.opps_by_class[i].summary());
    }

    let trigger_names = [
        "Right after Partner led this trick",
        "Right after Partner discarded off-suit",
        "All tricks 1..7 baseline",
    ];
    println!("\nPartner key cards (Trumps, Aces, Sevens) by recent Partner action:");
    for (name, bucket) in trigger_names.iter().zip(&totals.partner_key_by_trigger) {
        println!("  {name:<40} {}", bucket.summary());
    }
}

fn format_card(card: u8) -> String {
    let suits = ["H", "D", "C", "S"];
    let ranks = ["2", "3", "4", "5", "6", "Q", "J", "K", "7", "A"];
    format!("{}{}", ranks[usize::from(CARD_RANK[usize::from(card)])], suits[usize::from(CARD_SUIT[usize::from(card)])])
}

fn run_exp2b_pure_signaling_value(net: &NeuralNet, deals: &[SuecaSimulatorGame], seed: u64) {
    println!("\n=========================================================================");
    println!(
        "EXPERIMENT 2B: Pure Partner Signaling Value ({} deals, tricks 0 to 4, 24 common worlds)",
        deals.len()
    );
    println!("Compare v3_s2's top move vs 2nd-best move under Full v3_s2 Partner vs History-Blind Partner.");
    println!("Positive signal_val means the chosen move earns extra equity ONLY when Partner reads history.");
    println!("=========================================================================");

    struct SignalEvent {
        trick: u8,
        trick_len: usize,
        phase: &'static str,
        chosen: u8,
        alt: u8,
        trump: u8,
        delta_full_pts: f64,
        delta_blind_pts: f64,
        signal_pts: f64,
    }

    let events: Vec<SignalEvent> = deals
        .par_iter()
        .enumerate()
        .flat_map_iter(|(deal_idx, &deal)| {
            let mut game = deal;
            let mut history = PlayHistory::new();
            let mut played = 0u64;
            let mut rng = StdRng::seed_from_u64(seed ^ ((deal_idx as u64).wrapping_mul(0x517c_c1b7)));
            let mut deal_events = Vec::new();

            // Sample up to 2 non-forced decisions per deal on tricks 0..=4
            let target_tricks = [deal_idx % 5, (deal_idx + 2) % 5];

            while !game.state.is_terminal() && game.state.trick_number <= 4 {
                let seat = game.state.current_player;
                let legal = game.state.legal_moves();
                let trump = game.state.trump;
                let chosen = net.select_card_neural(&game, &history, NeuralSelectMode::QHybrid);

                if seat == 0
                    && !legal.is_power_of_two()
                    && target_tricks.contains(&usize::from(game.state.trick_number))
                {
                    let obs = NeuralObservation::encode(&game, &history);
                    let out = net.forward_observation(&obs);
                    // Find 2nd best legal card under early points Q-head
                    let mut legal_vec = Vec::new();
                    let mut rem = legal;
                    while rem != 0 {
                        let c = rem.trailing_zeros() as u8;
                        rem &= rem - 1;
                        if c != chosen {
                            let canon = canonical_card(c, trump) as usize;
                            legal_vec.push((out.q_pts[canon], c));
                        }
                    }
                    legal_vec.sort_by(|a, b| b.0.total_cmp(&a.0));
                    if let Some(&(_, alt)) = legal_vec.first() {
                        // Sample 24 common hidden worlds consistent with seat 0's public view
                        let my_hand = game.state.hands[0];
                        let unknown_mask = DECK & !my_hand & !played;
                        let mut unknown = [0u8; 40];
                        let mut ulen = 0;
                        let mut urem = unknown_mask;
                        while urem != 0 {
                            unknown[ulen] = urem.trailing_zeros() as u8;
                            ulen += 1;
                            urem &= urem - 1;
                        }
                        let sizes = history.remaining_hand_sizes().map(usize::from);
                        if let Some(sampler) = ExactWorldSampler::new(
                            0,
                            my_hand,
                            &unknown[..ulen],
                            game.voids,
                            sizes,
                        ) {
                            let mut rng_u64 = (seed ^ (deal_idx as u64)).wrapping_add(17);
                            let mut sum_full = 0.0;
                            let mut sum_blind = 0.0;
                            let worlds = 24usize;
                            for _ in 0..worlds {
                                rng_u64 = rng_u64
                                    .wrapping_mul(6364136223846793005)
                                    .wrapping_add(1442695040888963407);
                                let hands = sampler.sample(&mut rng_u64);
                                let mut world = game;
                                world.state.hands = hands;

                                let rollout = |first_card: u8, blind_partner: bool| -> f64 {
                                    let mut g = world;
                                    let mut h = history;
                                    play_legal(&mut g, first_card);
                                    h.push(first_card, 0);
                                    while !g.state.is_terminal() {
                                        let p = g.state.current_player;
                                        let c = if blind_partner && p == 2 {
                                            HistoryAblation::ZeroHistory.choose(net, &g, &h, 0)
                                        } else {
                                            net.select_card_neural(&g, &h, NeuralSelectMode::QHybrid)
                                        };
                                        play_legal(&mut g, c);
                                        h.push(c, p);
                                    }
                                    f64::from(team_points(&g.state, 0))
                                };

                                let full_chosen = rollout(chosen, false);
                                let full_alt = rollout(alt, false);
                                let blind_chosen = rollout(chosen, true);
                                let blind_alt = rollout(alt, true);
                                sum_full += full_chosen - full_alt;
                                sum_blind += blind_chosen - blind_alt;
                            }
                            let delta_full_pts = sum_full / worlds as f64;
                            let delta_blind_pts = sum_blind / worlds as f64;
                            let phase = if game.current_trick_len == 0 {
                                "lead"
                            } else if (my_hand & (0x3ffu64 << (10 * game.state.led_suit))) != 0 {
                                "follow"
                            } else {
                                "void"
                            };
                            deal_events.push(SignalEvent {
                                trick: game.state.trick_number,
                                trick_len: game.current_trick_len,
                                phase,
                                chosen,
                                alt,
                                trump,
                                delta_full_pts,
                                delta_blind_pts,
                                signal_pts: delta_full_pts - delta_blind_pts,
                            });
                        }
                    }
                }

                let _ = &mut rng;
                play_legal(&mut game, chosen);
                history.push(chosen, seat);
                played |= 1u64 << chosen;
            }
            deal_events
        })
        .collect();

    let mut all_sig = PairedDifferences::default();
    let mut lead_sig = PairedDifferences::default();
    let mut follow_sig = PairedDifferences::default();
    let mut void_sig = PairedDifferences::default();
    let mut lead_n = 0;
    let mut follow_n = 0;
    let mut void_n = 0;
    let mut flips_to_negative = 0usize;

    for e in &events {
        all_sig.add(e.signal_pts);
        if e.delta_full_pts > 0.5 && e.delta_blind_pts < -0.5 {
            flips_to_negative += 1;
        }
        match e.phase {
            "lead" => {
                lead_sig.add(e.signal_pts);
                lead_n += 1;
            }
            "follow" => {
                follow_sig.add(e.signal_pts);
                follow_n += 1;
            }
            _ => {
                void_sig.add(e.signal_pts);
                void_n += 1;
            }
        }
    }

    println!(
        "Sampled {} non-forced states (tricks 1 to 5):",
        events.len()
    );
    println!(
        "  Overall signaling bonus (full minus blind partner): {}",
        all_sig.summary(events.len(), 1.0)
    );
    if lead_n > 0 {
        println!(
            "  Lead states   (n={lead_n:>4}): {}",
            lead_sig.summary(lead_n, 1.0)
        );
    }
    if follow_n > 0 {
        println!(
            "  Follow states (n={follow_n:>4}): {}",
            follow_sig.summary(follow_n, 1.0)
        );
    }
    if void_n > 0 {
        println!(
            "  Void states   (n={void_n:>4}): {}",
            void_sig.summary(void_n, 1.0)
        );
    }
    println!(
        "  Pure signaling flips (full > +0.5 pts AND blind < -0.5 pts): {} / {} ({:.2}%)",
        flips_to_negative,
        events.len(),
        100.0 * flips_to_negative as f64 / events.len().max(1) as f64
    );

    let mut sorted: Vec<&SignalEvent> = events.iter().collect();
    sorted.sort_by(|a, b| b.signal_pts.total_cmp(&a.signal_pts));
    println!("\nTop 10 highest-signaling-bonus states:");
    println!("| Trick | Pos | Phase  | Trump | Chosen | Alt | Full delta | Blind delta | Signal bonus |");
    println!("| ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: |");
    let suit_names = ["H", "D", "C", "S"];
    for e in sorted.into_iter().take(10) {
        println!(
            "| {:>5} | {:>3} | {:<6} | {:<5} | {:<6} | {:<3} | {:>+10.2} | {:>+11.2} | {:>+12.2} |",
            e.trick + 1,
            e.trick_len + 1,
            e.phase,
            suit_names[usize::from(e.trump)],
            format_card(e.chosen),
            format_card(e.alt),
            e.delta_full_pts,
            e.delta_blind_pts,
            e.signal_pts,
        );
    }
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let weights = args
        .next()
        .expect("usage: cooperation_and_gap <v3_s2_weights> [deals=3000] [seed=20261901]");
    let deals_n: usize = args.next().map_or(3000, |s| s.parse().unwrap());
    let seed: u64 = args.next().map_or(20_261_901, |s| s.parse().unwrap());

    let net = NeuralNet::load(weights)?;
    let t0 = Instant::now();

    let mut rng1 = StdRng::seed_from_u64(seed);
    let deals1: Vec<_> = (0..deals_n).map(|_| random_deal(&mut rng1)).collect();
    run_exp1a_phase_role_swap(&net, &deals1);
    run_exp1b_history_masking(&net, &deals1, seed + 1);

    let mut rng2 = StdRng::seed_from_u64(seed + 100);
    let deals2: Vec<_> = (0..deals_n.min(1500)).map(|_| random_deal(&mut rng2)).collect();
    run_exp2a_belief_decomposition(&net, &deals2);

    let mut rng3 = StdRng::seed_from_u64(seed + 200);
    let deals3: Vec<_> = (0..deals_n.min(600)).map(|_| random_deal(&mut rng3)).collect();
    run_exp2b_pure_signaling_value(&net, &deals3, seed + 201);

    eprintln!(
        "\nCompleted Experiments 1 & 2 in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
