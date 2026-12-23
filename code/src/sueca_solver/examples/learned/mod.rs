use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, next_player_after};
use sueca_solver::simulator::SuecaSimulatorGame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Position,
    TrickPoints,
    OwnTrumps,
    TrumpRank,
    DiscardPoints,
    LaterLedSuitVoids,
    TricksLeft,
    WinnerTrump,
    TeamPoints,
    OutstandingTrumps,
}

impl Feature {
    pub const ALL: [Self; 10] = [
        Self::Position,
        Self::TrickPoints,
        Self::OwnTrumps,
        Self::TrumpRank,
        Self::DiscardPoints,
        Self::LaterLedSuitVoids,
        Self::TricksLeft,
        Self::WinnerTrump,
        Self::TeamPoints,
        Self::OutstandingTrumps,
    ];
}

pub struct Features([u8; Feature::ALL.len()]);

impl Features {
    pub fn from_game(game: &SuecaSimulatorGame, trump: u8, discard: u8) -> Self {
        let state = &game.state;
        let seat = state.current_player;
        let own_hand = state.hands[seat as usize];
        let trump_mask = 0x3ff << (10 * state.trump);
        let mut later_seat = seat;
        let mut later_voids = 0;
        for _ in state.cards_played_in_trick + 1..4 {
            later_seat = next_player_after(later_seat);
            later_voids += u8::from(game.voids[later_seat as usize] & (1 << state.led_suit) != 0);
        }
        let team_points = if seat % 2 == 0 {
            state.team_02_score
        } else {
            state.team_13_score
        };
        // The hidden allocation is irrelevant: the union is the full deck
        // minus public played cards. Subtract the acting player’s own hand.
        let unplayed = state.hands.iter().fold(0, |union, hand| union | hand);
        let outstanding_trumps = ((unplayed & !own_hand) & trump_mask).count_ones();
        Self([
            state.cards_played_in_trick + 1,
            game.trick_points,
            (own_hand & trump_mask).count_ones() as u8,
            CARD_RANK[trump as usize],
            CARD_POINTS[discard as usize],
            later_voids,
            10 - state.trick_number,
            u8::from(CARD_SUIT[state.current_trick_best_card as usize] == state.trump),
            team_points,
            outstanding_trumps as u8,
        ])
    }

    pub fn get(&self, feature: Feature) -> u8 {
        self.0[feature as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Node {
    Leaf(bool),
    Split {
        feature: Feature,
        threshold: u8,
        above: usize,
    },
}

// Fitted on 300,000 mixed-policy deals with seed 48,721.
pub const FROZEN_RULE: &[Node] = &[
    Node::Split {
        feature: Feature::TrickPoints,
        threshold: 0,
        above: 6,
    },
    Node::Split {
        feature: Feature::TeamPoints,
        threshold: 54,
        above: 3,
    },
    Node::Leaf(false),
    Node::Split {
        feature: Feature::TrumpRank,
        threshold: 1,
        above: 5,
    },
    Node::Leaf(false),
    Node::Leaf(true),
    Node::Split {
        feature: Feature::LaterLedSuitVoids,
        threshold: 1,
        above: 10,
    },
    Node::Split {
        feature: Feature::OutstandingTrumps,
        threshold: 6,
        above: 9,
    },
    Node::Leaf(true),
    Node::Leaf(false),
    Node::Split {
        feature: Feature::OwnTrumps,
        threshold: 1,
        above: 12,
    },
    Node::Leaf(true),
    Node::Leaf(false),
];

pub fn leaf(nodes: &[Node], features: &Features) -> usize {
    let mut index = 0;
    loop {
        match nodes[index] {
            Node::Leaf(_) => return index,
            Node::Split {
                feature,
                threshold,
                above,
            } => {
                if features.get(feature) <= threshold {
                    index += 1;
                } else {
                    index = above;
                }
            }
        }
    }
}

pub fn plays_trump(nodes: &[Node], features: &Features) -> bool {
    nodes[leaf(nodes, features)] == Node::Leaf(true)
}

pub fn choose(game: &SuecaSimulatorGame, trump: u8, discard: u8) -> u8 {
    if plays_trump(FROZEN_RULE, &Features::from_game(game, trump, discard)) {
        trump
    } else {
        discard
    }
}
