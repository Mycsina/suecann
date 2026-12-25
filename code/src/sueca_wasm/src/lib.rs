use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use serde::Serialize;
use sueca_solver::belief::encode_belief_state;
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT};
use sueca_solver::handbook::{analyze_turn, SurgicalConfig};
use sueca_solver::heuristic::{outputs_to_knobs, resolve_card_phi_utility};
use sueca_solver::neural::{
    canonical_card, engine_card, NeuralNet, NeuralObservation, NeuralSelectMode, PlayHistory,
};
use sueca_solver::simulator::SuecaSimulatorGame;
use sueca_wann::genome::JsonGenomeJoint;
use sueca_wann::wann_network::RustWannNetwork;
use wasm_bindgen::prelude::*;

const DECK_MASK: u64 = (1u64 << 40) - 1;
const ACE_RANK: u8 = 9;
const SEVEN_RANK: u8 = 8;

/// Bot type IDs shared with the frontend.
pub const BOT_NEURAL_V3: u8 = 0;
pub const BOT_HANDBOOK: u8 = 1;
pub const BOT_HARD_HEURISTIC: u8 = 2;
pub const BOT_WANN_LEGACY: u8 = 3;
pub const BOT_INITIAL_HEURISTIC: u8 = 4;

/// Validated compact handbook bundle (FeedAndLead + SingletonVoid + Trump4Plus + Safe3rdFollowFeed + SmartDiscard).
const HANDBOOK_CONFIG: SurgicalConfig = SurgicalConfig::HANDBOOK_PLAY;

#[wasm_bindgen]
pub struct SuecaLabSession {
    game: SuecaSimulatorGame,
    history: PlayHistory,
    played_mask: u64,
    neural_net: Option<NeuralNet>,
    lead_brain: RustWannNetwork,
    follow_brain: RustWannNetwork,
    scratchpad: Vec<f64>,
    sweep_weights: Vec<f64>,
    last_trick: Option<WasmLastTrick>,
    bot_types: [u8; 4],
}

#[derive(Serialize, Clone)]
pub struct WasmLastTrick {
    pub cards: [u8; 4],
    pub seats: [u8; 4],
    pub winner: u8,
    pub points: u8,
}

#[derive(Serialize)]
pub struct WasmGameState {
    pub trump: u8,
    pub player_hand: Vec<u8>,
    pub legal_moves: Vec<u8>,
    pub other_hands_sizes: [usize; 4],
    pub other_hands: [Vec<u8>; 4],
    pub current_trick: Vec<u8>,
    pub current_trick_seats: Vec<u8>,
    pub current_trick_winner: Option<u8>,
    pub trick_points: u8,
    pub led_suit: u8,
    pub current_player: u8,
    pub team_02_score: u8,
    pub team_13_score: u8,
    pub trick_number: u8,
    pub voids: [u8; 4],
    pub is_over: bool,
    pub winner_team: Option<u8>,
    pub game_points_02: u8,
    pub game_points_13: u8,
    pub last_trick: Option<WasmLastTrick>,
    pub neural_loaded: bool,
    pub bot_types: [u8; 4],
    pub played_cards_count: usize,
}

#[derive(Serialize)]
pub struct LegalCardEval {
    pub card: u8,
    pub q_pts: f32,
    pub q_win_prob: f32,
    pub regret_pts: f32,
    pub regret_win_pp: f32,
}

#[derive(Serialize)]
pub struct HiddenCardBelief {
    pub card: u8,
    pub suit: u8,
    pub rank: u8,
    pub is_trump: bool,
    pub seat1_prob: f32,
    pub seat2_prob: f32,
    pub seat3_prob: f32,
}

#[derive(Serialize)]
pub struct HumanCoachSnapshot {
    pub trick_number: u8,
    pub seat_in_trick: u8,
    pub forced: bool,
    pub phase: &'static str,
    pub handbook_card: u8,
    pub base_card: u8,
    pub primary_rule: &'static str,
    pub dilemmas: Vec<&'static str>,
    pub own_trumps: u8,
    pub out_trumps: u8,
    pub trick_points: u8,
    pub partner_winning: bool,
    pub partner_secure: bool,
    pub neural_loaded: bool,
    pub neural_objective: &'static str,
    pub neural_card: Option<u8>,
    pub coach_disagrees: bool,
    pub state_win_prob: Option<f32>,
    pub state_tie_prob: Option<f32>,
    pub state_loss_prob: Option<f32>,
    pub state_pts_ev: Option<f32>,
    pub legal_evals: Vec<LegalCardEval>,
    pub hidden_beliefs: Vec<HiddenCardBelief>,
}

fn deal_from_seed(seed: u64) -> SuecaSimulatorGame {
    let mut rng = Pcg64::seed_from_u64(seed);
    let mut deck: Vec<u8> = (0..40).collect();
    deck.shuffle(&mut rng);

    let mut hands = [0u64; 4];
    for player in 0..4 {
        for card_idx in 0..10 {
            let card = deck[player * 10 + card_idx];
            hands[player] |= 1u64 << card;
        }
    }

    let trump = (seed % 4) as u8;
    let first_player = ((seed / 4) % 4) as u8;
    SuecaSimulatorGame::new(hands, trump, first_player)
}

#[wasm_bindgen]
impl SuecaLabSession {
    #[wasm_bindgen(constructor)]
    pub fn new(genome_json: &str, seed: u64) -> Result<SuecaLabSession, String> {
        let genome_joint: JsonGenomeJoint = serde_json::from_str(genome_json)
            .map_err(|e| format!("Failed to parse genome JSON: {}", e))?;

        let lead_genome = genome_joint
            .lead
            .ok_or_else(|| "Lead genome missing in JSON".to_string())?
            .to_genome();
        let follow_genome = genome_joint
            .follow
            .ok_or_else(|| "Follow genome missing in JSON".to_string())?
            .to_genome();

        let lead_brain = lead_genome.to_rust_wann();
        let follow_brain = follow_genome.to_rust_wann();

        let max_nodes = lead_brain.num_nodes.max(follow_brain.num_nodes);
        let scratchpad = vec![0.0f64; max_nodes];
        let sweep_weights = vec![-2.0, -1.0, -0.5, 0.5, 1.0, 2.0];

        Ok(Self {
            game: deal_from_seed(seed),
            history: PlayHistory::new(),
            played_mask: 0,
            neural_net: None,
            lead_brain,
            follow_brain,
            scratchpad,
            sweep_weights,
            last_trick: None,
            bot_types: [BOT_NEURAL_V3; 4],
        })
    }

    /// Load SUECANN2 weights once and reuse them across subsequent deals.
    pub fn load_neural_weights(&mut self, bytes: &[u8]) -> Result<(), String> {
        let net = NeuralNet::from_bytes(bytes)
            .map_err(|e| format!("Failed to load neural weights: {}", e))?;
        self.neural_net = Some(net);
        Ok(())
    }

    pub fn is_neural_loaded(&self) -> bool {
        self.neural_net.is_some()
    }

    /// Start a fresh deal using the given seed without reloading neural or WANN weights.
    pub fn reset_deal(&mut self, seed: u64) {
        self.game = deal_from_seed(seed);
        self.history = PlayHistory::new();
        self.played_mask = 0;
        self.last_trick = None;
    }

    pub fn set_bot_types(&mut self, bot1: u8, bot2: u8, bot3: u8) {
        self.bot_types[1] = bot1;
        self.bot_types[2] = bot2;
        self.bot_types[3] = bot3;
    }

    pub fn get_state_json(&self) -> String {
        let trump = self.game.state.trump;

        let mut player_hand = Vec::new();
        let mut temp = self.game.state.hands[0];
        while temp != 0 {
            player_hand.push(temp.trailing_zeros() as u8);
            temp &= temp - 1;
        }
        player_hand.sort_by(|&a, &b| {
            let suit_a = CARD_SUIT[a as usize];
            let suit_b = CARD_SUIT[b as usize];
            let trump_a = suit_a == trump;
            let trump_b = suit_b == trump;
            if trump_a != trump_b {
                trump_b.cmp(&trump_a)
            } else if suit_a != suit_b {
                suit_a.cmp(&suit_b)
            } else {
                CARD_RANK[a as usize].cmp(&CARD_RANK[b as usize])
            }
        });

        let legal_moves = if self.game.state.current_player == 0 && !self.game.state.is_terminal() {
            let mut moves = Vec::new();
            let mut temp_l = self.game.state.legal_moves();
            while temp_l != 0 {
                moves.push(temp_l.trailing_zeros() as u8);
                temp_l &= temp_l - 1;
            }
            moves
        } else {
            Vec::new()
        };

        let mut other_hands_sizes = [0; 4];
        for (idx, size) in other_hands_sizes.iter_mut().enumerate() {
            *size = self.game.state.hands[idx].count_ones() as usize;
        }

        let mut other_hands = [const { Vec::new() }; 4];
        if self.game.state.is_terminal() {
            for (idx, hand_vec) in other_hands.iter_mut().enumerate() {
                let mut temp_h = self.game.state.hands[idx];
                while temp_h != 0 {
                    hand_vec.push(temp_h.trailing_zeros() as u8);
                    temp_h &= temp_h - 1;
                }
            }
        }

        let current_trick = self.game.current_trick[0..self.game.current_trick_len].to_vec();
        let current_trick_seats =
            self.game.current_trick_seats[0..self.game.current_trick_len].to_vec();
        let current_trick_winner = if self.game.current_trick_len > 0 {
            Some(self.game.state.current_trick_winner)
        } else {
            None
        };

        let led_suit = if self.game.current_trick_len > 0 {
            CARD_SUIT[self.game.current_trick[0] as usize]
        } else {
            4
        };

        let is_over = self.game.state.is_terminal();
        let mut winner_team = None;
        let mut game_points_02 = 0;
        let mut game_points_13 = 0;
        if is_over {
            let s02 = self.game.state.team_02_score;
            let s13 = self.game.state.team_13_score;
            if s02 > s13 {
                winner_team = Some(0);
            } else if s13 > s02 {
                winner_team = Some(1);
            }

            let compute_gp = |pts: u8| -> u8 {
                if pts == 120 {
                    4
                } else if pts >= 91 {
                    2
                } else if pts >= 61 {
                    1
                } else {
                    0
                }
            };
            game_points_02 = compute_gp(s02);
            game_points_13 = compute_gp(s13);
        }

        let state = WasmGameState {
            trump,
            player_hand,
            legal_moves,
            other_hands_sizes,
            other_hands,
            current_trick,
            current_trick_seats,
            current_trick_winner,
            trick_points: self.game.trick_points,
            led_suit,
            current_player: self.game.state.current_player,
            team_02_score: self.game.state.team_02_score,
            team_13_score: self.game.state.team_13_score,
            trick_number: self.game.state.trick_number,
            voids: self.game.voids,
            is_over,
            winner_team,
            game_points_02,
            game_points_13,
            last_trick: self.last_trick.clone(),
            neural_loaded: self.neural_net.is_some(),
            bot_types: self.bot_types,
            played_cards_count: self.history.len,
        };

        serde_json::to_string(&state).unwrap_or_default()
    }

    pub fn play_player_card(&mut self, card: u8) -> Result<(), String> {
        if self.game.state.is_terminal() {
            return Err("Game is already over".to_string());
        }
        if self.game.state.current_player != 0 {
            return Err("It is not the player's turn".to_string());
        }
        if card >= 40 {
            return Err(format!("Invalid card ID: {}", card));
        }

        let hand_mask = self.game.state.hands[0];
        if (hand_mask & (1u64 << card)) == 0 {
            return Err("Card not in hand".to_string());
        }

        let legal_mask = self.game.state.legal_moves();
        if (legal_mask & (1u64 << card)) == 0 {
            return Err("Card is not follow-suit legal".to_string());
        }

        self.play_card_and_capture(card);
        Ok(())
    }

    pub fn play_bot_turn(&mut self) -> Result<u8, String> {
        if self.game.state.is_terminal() {
            return Err("Game is already over".to_string());
        }
        let seat = self.game.state.current_player;
        if seat == 0 {
            return Err("Waiting for player move".to_string());
        }
        if seat > 3 {
            return Err(format!("Invalid current_player seat: {}", seat));
        }

        let legal_before = self.game.state.legal_moves();
        if legal_before == 0 {
            return Err(format!(
                "Bot at seat {} has no legal moves (trick_len={}, hand_count={})",
                seat,
                self.game.current_trick_len,
                self.game.state.hands[seat as usize].count_ones()
            ));
        }

        let card = match self.bot_types[seat as usize] {
            BOT_NEURAL_V3 => {
                if let Some(net) = &self.neural_net {
                    net.select_card_neural(&self.game, &self.history, NeuralSelectMode::QHybrid)
                } else {
                    HANDBOOK_CONFIG.choose(&self.game, self.played_mask)
                }
            }
            BOT_HANDBOOK => HANDBOOK_CONFIG.choose(&self.game, self.played_mask),
            BOT_HARD_HEURISTIC => sueca_solver::heuristic::select_card_heuristic(&self.game, seat),
            BOT_INITIAL_HEURISTIC => {
                sueca_solver::heuristic::select_card_heuristic_old(&self.game, seat)
            }
            BOT_WANN_LEGACY | _ => {
                let belief = encode_belief_state(&self.game, seat);
                let network = if (belief[sueca_wann::constants::BeliefFeature::AmILeading as usize]
                    - 1.0)
                    .abs()
                    < 1e-9
                {
                    &self.lead_brain
                } else {
                    &self.follow_brain
                };

                let mut sum_outputs = [0.0f64; sueca_solver::constants::OUTPUT_COUNT];
                for &w in &self.sweep_weights {
                    network.forward(&belief, w, &mut self.scratchpad);
                    for i in 0..sueca_solver::constants::OUTPUT_COUNT {
                        sum_outputs[i] +=
                            self.scratchpad[sueca_solver::constants::OUTPUT_START + i];
                    }
                }

                let mut mean_outputs = [0.0f64; sueca_solver::constants::OUTPUT_COUNT];
                for i in 0..sueca_solver::constants::OUTPUT_COUNT {
                    mean_outputs[i] = sum_outputs[i] / (self.sweep_weights.len() as f64);
                }

                let knobs = outputs_to_knobs(&mean_outputs);
                resolve_card_phi_utility(&knobs, &self.game, seat)
            }
        };

        if (legal_before & (1u64 << card)) == 0 {
            return Err(format!(
                "Bot at seat {} selected illegal card {} (suit={}, rank={}). Legal: 0x{:016X}",
                seat,
                card,
                CARD_SUIT[card as usize],
                CARD_RANK[card as usize],
                legal_before
            ));
        }

        self.play_card_and_capture(card);
        Ok(card)
    }

    /// Public-only live coach snapshot for human seat 0.
    /// Strictly refuses non-human turns and terminal states to guarantee zero hidden-hand leakage.
    pub fn get_human_coach_snapshot(&self) -> Result<String, String> {
        if self.game.state.is_terminal() {
            return Err("Cannot evaluate coach on a terminal deal".to_string());
        }
        if self.game.state.current_player != 0 {
            return Err("Coach evaluation is restricted to the human player's turn".to_string());
        }

        let analysis = analyze_turn(&self.game, self.played_mask, HANDBOOK_CONFIG);
        let trump = self.game.state.trump;
        let late = self.game.state.trick_number >= 5;
        let neural_objective = if late { "win_prob" } else { "points" };

        let mut legal_cards = Vec::new();
        let mut legal_mask = self.game.state.legal_moves();
        while legal_mask != 0 {
            legal_cards.push(legal_mask.trailing_zeros() as u8);
            legal_mask &= legal_mask - 1;
        }
        legal_cards.sort_by_key(|&c| (CARD_SUIT[c as usize] != trump, CARD_SUIT[c as usize], CARD_RANK[c as usize]));

        let mut neural_card = None;
        let mut coach_disagrees = false;
        let mut state_win_prob = None;
        let mut state_tie_prob = None;
        let mut state_loss_prob = None;
        let mut state_pts_ev = None;
        let mut legal_evals = Vec::new();
        let mut hidden_beliefs = Vec::new();

        if let Some(net) = &self.neural_net {
            let obs = NeuralObservation::encode(&self.game, &self.history);
            let output = net.forward_observation(&obs);

            let best_canon = legal_cards
                .iter()
                .map(|&card| canonical_card(card, trump))
                .max_by(|&a, &b| {
                    let (a_pri, a_sec) = if late {
                        (output.q_win_prob[a as usize], output.q_pts[a as usize])
                    } else {
                        (output.q_pts[a as usize], 0.0)
                    };
                    let (b_pri, b_sec) = if late {
                        (output.q_win_prob[b as usize], output.q_pts[b as usize])
                    } else {
                        (output.q_pts[b as usize], 0.0)
                    };
                    a_pri
                        .total_cmp(&b_pri)
                        .then_with(|| a_sec.total_cmp(&b_sec))
                        .then_with(|| b.cmp(&a))
                })
                .expect("non-terminal human turn has at least one legal card");
            let best_engine = engine_card(best_canon, trump);
            neural_card = Some(best_engine);
            coach_disagrees = !analysis.forced && best_engine != analysis.recommended_card;

            let best_q_pts = legal_cards
                .iter()
                .map(|&c| output.q_pts[canonical_card(c, trump) as usize])
                .fold(f32::NEG_INFINITY, f32::max);
            let best_q_win = legal_cards
                .iter()
                .map(|&c| output.q_win_prob[canonical_card(c, trump) as usize])
                .fold(f32::NEG_INFINITY, f32::max);

            for &card in &legal_cards {
                let canon = canonical_card(card, trump) as usize;
                let raw_pts = output.q_pts[canon];
                let raw_win = output.q_win_prob[canon];
                legal_evals.push(LegalCardEval {
                    card,
                    q_pts: (raw_pts * 120.0).clamp(0.0, 120.0),
                    q_win_prob: raw_win.clamp(0.0, 1.0),
                    regret_pts: ((best_q_pts - raw_pts) * 120.0).max(0.0),
                    regret_win_pp: ((best_q_win - raw_win) * 100.0).max(0.0),
                });
            }

            state_win_prob = Some(output.state_win_prob.clamp(0.0, 1.0));
            state_tie_prob = Some(output.state_tie_prob.clamp(0.0, 1.0));
            state_loss_prob = Some(output.state_loss_prob.clamp(0.0, 1.0));
            state_pts_ev = Some((output.state_pts_ev * 120.0).clamp(0.0, 120.0));

            let unseen = DECK_MASK & !self.game.state.hands[0] & !self.played_mask;
            let mut tracked = Vec::new();
            let mut rem = unseen;
            while rem != 0 {
                let card = rem.trailing_zeros() as u8;
                rem &= rem - 1;
                let suit = CARD_SUIT[card as usize];
                let rank = CARD_RANK[card as usize];
                let is_trump = suit == trump;
                if is_trump || rank == ACE_RANK || rank == SEVEN_RANK {
                    tracked.push((card, suit, rank, is_trump));
                }
            }
            tracked.sort_by(|a, b| {
                b.3.cmp(&a.3)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.1.cmp(&b.1))
            });

            // rel_seat(seat, ego=0) = (4 - seat) & 3:
            //   rel 1 -> seat 3 (Opponent R), belief_probs[canon][0]
            //   rel 2 -> seat 2 (Partner),    belief_probs[canon][1]
            //   rel 3 -> seat 1 (Opponent L), belief_probs[canon][2]
            for (card, suit, rank, is_trump) in tracked {
                let canon = canonical_card(card, trump) as usize;
                let probs = output.belief_probs[canon];
                hidden_beliefs.push(HiddenCardBelief {
                    card,
                    suit,
                    rank,
                    is_trump,
                    seat1_prob: probs[2],
                    seat2_prob: probs[1],
                    seat3_prob: probs[0],
                });
            }
        }

        let snapshot = HumanCoachSnapshot {
            trick_number: self.game.state.trick_number,
            seat_in_trick: analysis.seat_in_trick,
            forced: analysis.forced,
            phase: analysis.phase,
            handbook_card: analysis.recommended_card,
            base_card: analysis.base_card,
            primary_rule: analysis.primary_rule,
            dilemmas: analysis.dilemmas,
            own_trumps: analysis.own_trumps,
            out_trumps: analysis.out_trumps,
            trick_points: analysis.trick_points,
            partner_winning: analysis.partner_winning,
            partner_secure: analysis.partner_secure,
            neural_loaded: self.neural_net.is_some(),
            neural_objective,
            neural_card,
            coach_disagrees,
            state_win_prob,
            state_tie_prob,
            state_loss_prob,
            state_pts_ev,
            legal_evals,
            hidden_beliefs,
        };

        serde_json::to_string(&snapshot).map_err(|e| format!("Serialization error: {}", e))
    }

    fn play_card_and_capture(&mut self, card: u8) {
        let acting_seat = self.game.state.current_player;
        let is_completing = self.game.current_trick_len == 3;

        let mut played_cards = [0u8; 4];
        let mut played_seats = [0u8; 4];
        if is_completing {
            for i in 0..3 {
                played_cards[i] = self.game.current_trick[i];
                played_seats[i] = self.game.current_trick_seats[i];
            }
            played_cards[3] = card;
            played_seats[3] = acting_seat;
        }

        self.history.push(card, acting_seat);
        self.played_mask |= 1u64 << card;
        self.game.play_card(card);

        if is_completing {
            let winner = self.game.state.current_player;
            let pts: u8 = played_cards.iter().map(|&c| CARD_POINTS[c as usize]).sum();
            self.last_trick = Some(WasmLastTrick {
                cards: played_cards,
                seats: played_seats,
                winner,
                points: pts,
            });
        }
    }

    /// Legacy WANN inspector evaluation. Blocked for opponent/partner seats during live play
    /// unless `allow_research` is explicitly enabled or the deal has ended.
    pub fn get_realtime_bot_eval(
        &mut self,
        seat_idx: u8,
        allow_research: bool,
    ) -> Result<String, String> {
        if seat_idx > 3 {
            return Err(format!("Invalid seat index: {}", seat_idx));
        }
        if seat_idx != 0 && !self.game.state.is_terminal() && !allow_research {
            return Err(
                "Opponent brain inspection is disabled during live play to prevent hidden-hand leakage"
                    .to_string(),
            );
        }

        let belief = encode_belief_state(&self.game, seat_idx);
        let is_leading = if self.game.current_trick_len == 0 {
            seat_idx == self.game.state.current_player
        } else {
            (belief[sueca_wann::constants::BeliefFeature::AmILeading as usize] - 1.0).abs() < 1e-9
        };
        let network = if is_leading {
            &self.lead_brain
        } else {
            &self.follow_brain
        };
        let brain_type = if is_leading { "lead" } else { "follow" };

        let mut sum_outputs = [0.0f64; sueca_solver::constants::OUTPUT_COUNT];
        for &w in &self.sweep_weights {
            network.forward(&belief, w, &mut self.scratchpad);
            for i in 0..sueca_solver::constants::OUTPUT_COUNT {
                sum_outputs[i] += self.scratchpad[sueca_solver::constants::OUTPUT_START + i];
            }
        }

        let mut avg_outputs = [0.0f64; sueca_solver::constants::OUTPUT_COUNT];
        for i in 0..sueca_solver::constants::OUTPUT_COUNT {
            avg_outputs[i] = sum_outputs[i] / (self.sweep_weights.len() as f64);
        }

        network.forward(&belief, 1.0, &mut self.scratchpad);
        let activations: Vec<f64> = self.scratchpad[0..network.num_nodes].to_vec();

        #[derive(Serialize)]
        struct RealtimeEval {
            beliefs: Vec<f64>,
            outputs: Vec<f64>,
            activations: Vec<f64>,
            brain_type: String,
        }

        let result = RealtimeEval {
            beliefs: belief.to_vec(),
            outputs: avg_outputs.to_vec(),
            activations,
            brain_type: brain_type.to_string(),
        };

        serde_json::to_string(&result).map_err(|e| format!("Serialization error: {}", e))
    }

    pub fn is_game_over(&self) -> bool {
        self.game.state.is_terminal()
    }

    pub fn current_player(&self) -> u8 {
        self.game.state.current_player
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_genome_json() -> String {
        let path = "../../frontend/src/best_genome_final.json";
        fs::read_to_string(path).expect("Failed to read committed WANN genome JSON")
    }

    fn test_v3_weights() -> Vec<u8> {
        let path = "../../checkpoints/neural/neural_teacher_v3_s2.bin";
        fs::read(path).expect("Failed to read neural_teacher_v3_s2.bin")
    }

    #[test]
    fn test_all_bot_types_legal_120_points_and_weight_reuse() {
        let genome_json = test_genome_json();
        let weights = test_v3_weights();
        let mut session = SuecaLabSession::new(&genome_json, 42).unwrap();
        assert!(!session.is_neural_loaded());
        session.load_neural_weights(&weights).unwrap();
        assert!(session.is_neural_loaded());

        for bot_type in [
            BOT_NEURAL_V3,
            BOT_HANDBOOK,
            BOT_HARD_HEURISTIC,
            BOT_WANN_LEGACY,
            BOT_INITIAL_HEURISTIC,
        ] {
            session.set_bot_types(bot_type, bot_type, bot_type);
            for seed in 100..108u64 {
                session.reset_deal(seed);
                assert!(session.is_neural_loaded());
                let mut player_rng = seed;
                let mut moves = 0usize;

                while !session.is_game_over() {
                    if session.current_player() == 0 {
                        let state: serde_json::Value =
                            serde_json::from_str(&session.get_state_json()).unwrap();
                        let legal = state["legal_moves"].as_array().unwrap();
                        assert!(!legal.is_empty());
                        assert!(state["other_hands"][1].as_array().unwrap().is_empty());
                        let coach: serde_json::Value =
                            serde_json::from_str(&session.get_human_coach_snapshot().unwrap())
                                .unwrap();
                        assert!(coach["neural_loaded"].as_bool().unwrap());

                        player_rng = player_rng
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1);
                        let chosen = legal[(player_rng as usize) % legal.len()].as_u64().unwrap() as u8;
                        session.play_player_card(chosen).unwrap();
                    } else {
                        assert!(session.get_human_coach_snapshot().is_err());
                        session.play_bot_turn().unwrap();
                    }
                    moves += 1;
                }

                assert_eq!(moves, 40);
                let final_state: serde_json::Value =
                    serde_json::from_str(&session.get_state_json()).unwrap();
                let s02 = final_state["team_02_score"].as_u64().unwrap();
                let s13 = final_state["team_13_score"].as_u64().unwrap();
                assert_eq!(s02 + s13, 120);
                assert!(session.get_human_coach_snapshot().is_err());
            }
        }
    }

    #[test]
    fn test_coach_matches_native_neural_and_maps_seat_voids_accurately() {
        let genome_json = test_genome_json();
        let weights = test_v3_weights();
        let native = NeuralNet::from_bytes(&weights).unwrap();

        let mut session = SuecaLabSession::new(&genome_json, 777).unwrap();
        session.load_neural_weights(&weights).unwrap();
        session.set_bot_types(BOT_NEURAL_V3, BOT_NEURAL_V3, BOT_NEURAL_V3);

        let mut checked_human_turns = 0usize;
        while !session.is_game_over() {
            if session.current_player() == 0 {
                let coach: serde_json::Value =
                    serde_json::from_str(&session.get_human_coach_snapshot().unwrap()).unwrap();
                let expected_card = native.select_card_neural(
                    &session.game,
                    &session.history,
                    NeuralSelectMode::QHybrid,
                );
                assert_eq!(
                    coach["neural_card"].as_u64().unwrap() as u8,
                    expected_card,
                    "WASM coach recommendation must match native QHybrid exactly"
                );

                let native_out = native.forward(&session.game, &session.history);
                let win_p = coach["state_win_prob"].as_f64().unwrap() as f32;
                assert!((win_p - native_out.state_win_prob).abs() < 1e-5);

                // Verify void seat mapping: any seat known void in a suit must have ~0 belief prob.
                for entry in coach["hidden_beliefs"].as_array().unwrap() {
                    let suit = entry["suit"].as_u64().unwrap() as u8;
                    let s1 = entry["seat1_prob"].as_f64().unwrap();
                    let s2 = entry["seat2_prob"].as_f64().unwrap();
                    let s3 = entry["seat3_prob"].as_f64().unwrap();
                    assert!((s1 + s2 + s3 - 1.0).abs() < 1e-4);
                    let v1 = session.game.voids[1] & (1 << suit) != 0;
                    let v2 = session.game.voids[2] & (1 << suit) != 0;
                    let v3 = session.game.voids[3] & (1 << suit) != 0;
                    if !(v1 && v2 && v3) {
                        if v1 {
                            assert!(s1 < 1e-4, "seat 1 void should zero seat1_prob");
                        }
                        if v2 {
                            assert!(s2 < 1e-4, "seat 2 void should zero seat2_prob");
                        }
                        if v3 {
                            assert!(s3 < 1e-4, "seat 3 void should zero seat3_prob");
                        }
                    }
                }

                checked_human_turns += 1;
                session.play_player_card(expected_card).unwrap();
            } else {
                session.play_bot_turn().unwrap();
            }
        }
        assert_eq!(checked_human_turns, 10);
    }

    #[test]
    fn test_opponent_brain_inspection_blocked_during_live_play() {
        let genome_json = test_genome_json();
        let mut session = SuecaLabSession::new(&genome_json, 19).unwrap();
        assert!(session.get_realtime_bot_eval(1, false).is_err());
        assert!(session.get_realtime_bot_eval(2, false).is_err());
        assert!(session.get_realtime_bot_eval(3, false).is_err());
        assert!(session.get_realtime_bot_eval(0, false).is_ok());
        assert!(session.get_realtime_bot_eval(1, true).is_ok());
    }
}
