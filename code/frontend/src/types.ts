export interface WasmLastTrick {
  cards: number[];
  seats: number[];
  winner: number;
  points: number;
}

export interface WasmGameState {
  trump: number;
  player_hand: number[];
  legal_moves: number[];
  other_hands_sizes: number[];
  other_hands: number[][];
  current_trick: number[];
  current_trick_seats: number[];
  current_trick_winner: number | null;
  trick_points: number;
  led_suit: number;
  current_player: number;
  team_02_score: number;
  team_13_score: number;
  trick_number: number;
  voids: number[];
  is_over: boolean;
  winner_team: number | null;
  game_points_02: number;
  game_points_13: number;
  last_trick: WasmLastTrick | null;
  neural_loaded: boolean;
  bot_types: number[];
  played_cards_count: number;
}

export interface LegalCardEval {
  card: number;
  q_pts: number;
  q_win_prob: number;
  regret_pts: number;
  regret_win_pp: number;
}

export interface HiddenCardBelief {
  card: number;
  suit: number;
  rank: number;
  is_trump: boolean;
  seat1_prob: number;
  seat2_prob: number;
  seat3_prob: number;
}

export interface HumanCoachSnapshot {
  trick_number: number;
  seat_in_trick: number;
  forced: boolean;
  phase: 'lead' | 'follow' | 'void_partner_winning' | 'void_opponent_winning';
  handbook_card: number;
  base_card: number;
  primary_rule: string;
  dilemmas: string[];
  own_trumps: number;
  out_trumps: number;
  trick_points: number;
  partner_winning: boolean;
  partner_secure: boolean;
  neural_loaded: boolean;
  neural_objective: 'points' | 'win_prob';
  neural_card: number | null;
  coach_disagrees: boolean;
  state_win_prob: number | null;
  state_tie_prob: number | null;
  state_loss_prob: number | null;
  state_pts_ev: number | null;
  legal_evals: LegalCardEval[];
  hidden_beliefs: HiddenCardBelief[];
}

export interface MoveReviewEntry {
  trickNumber: number;
  seatInTrick: number;
  playedCard: number;
  snapshot: HumanCoachSnapshot;
  playedEval: LegalCardEval | null;
  bestNeuralEval: LegalCardEval | null;
  handbookEval: LegalCardEval | null;
  matchedNeural: boolean;
  matchedHandbook: boolean;
}

export type BotTypeId = 0 | 1 | 2 | 3 | 4;

export interface BotOption {
  id: BotTypeId;
  name: string;
  shortName: string;
  tagline: string;
  badge: string;
  requiresNeural?: boolean;
}

export type SideTab = 'coach' | 'handbook' | 'research';
export type MobileTab = 'play' | 'coach' | 'handbook' | 'research';
export type NeuralLoadStatus = 'loading' | 'ready' | 'fallback';

export const BOT_OPTIONS: BotOption[] = [
  {
    id: 0,
    name: 'Neural v3 (v3_s2)',
    shortName: 'Neural v3',
    tagline: 'Zero-search GRU + belief network trained from 128-world critic search.',
    badge: 'Strongest',
    requiresNeural: true,
  },
  {
    id: 1,
    name: 'Handbook (F+Clean2)',
    shortName: 'Handbook',
    tagline: 'Empirically validated five-rule human strategy (FeedAndLead + SingletonVoid + Trump4Plus).',
    badge: 'Validated',
  },
  {
    id: 2,
    name: 'Hard Bot (Heuristic)',
    shortName: 'Hard Bot',
    tagline: 'Handcrafted deterministic Sueca heuristic baseline.',
    badge: 'Baseline',
  },
  {
    id: 3,
    name: 'WANN (Legacy)',
    shortName: 'WANN',
    tagline: 'Archived weight-agnostic neuroevolution champion from phase 1.',
    badge: 'Legacy',
  },
  {
    id: 4,
    name: 'Initial Bot (Legacy)',
    shortName: 'Initial',
    tagline: 'Simple early heuristic benchmark.',
    badge: 'Legacy',
  },
];

export interface SuitMeta {
  index: number;
  name: string;
  symbol: string;
  isRed: boolean;
  color: string;
  bgTint: string;
}

export const SUITS: SuitMeta[] = [
  { index: 0, name: 'Hearts', symbol: '♥', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
  { index: 1, name: 'Diamonds', symbol: '♦', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
  { index: 2, name: 'Clubs', symbol: '♣', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
  { index: 3, name: 'Spades', symbol: '♠', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
];

export const RANKS = [
  { label: '2', name: 'Two', points: 0 },
  { label: '3', name: 'Three', points: 0 },
  { label: '4', name: 'Four', points: 0 },
  { label: '5', name: 'Five', points: 0 },
  { label: '6', name: 'Six', points: 0 },
  { label: 'Q', name: 'Queen', points: 2 },
  { label: 'J', name: 'Jack', points: 3 },
  { label: 'K', name: 'King', points: 4 },
  { label: '7', name: 'Seven', points: 10 },
  { label: 'A', name: 'Ace', points: 11 },
];

export function cardSuit(card: number): SuitMeta {
  return SUITS[Math.floor(card / 10)] ?? SUITS[0];
}

export function cardRank(card: number) {
  return RANKS[card % 10] ?? RANKS[0];
}

export function formatCard(card: number): string {
  const rank = cardRank(card);
  const suit = cardSuit(card);
  return `${rank.label}${suit.symbol}`;
}

export function seatLabel(seat: number): string {
  switch (seat) {
    case 0:
      return 'You';
    case 1:
      return 'Opponent L';
    case 2:
      return 'Partner';
    case 3:
      return 'Opponent R';
    default:
      return `Seat ${seat}`;
  }
}

export function botShortName(botType: number, neuralLoaded: boolean): string {
  if (botType === 0 && !neuralLoaded) {
    return 'Handbook (fallback)';
  }
  const found = BOT_OPTIONS.find((opt) => opt.id === botType);
  return found ? found.shortName : 'Bot';
}
