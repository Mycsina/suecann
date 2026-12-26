import { COPY, type Locale } from './i18n';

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

const BOT_OPTIONS_BY_LOCALE: Record<Locale, BotOption[]> = {
  en: [
    {
      id: 0,
      name: 'Neural AI',
      shortName: 'Neural AI',
      tagline: 'Strongest player. Counts played cards, tracks trumps, and reads partner play.',
      badge: 'Strongest',
      requiresNeural: true,
    },
    {
      id: 1,
      name: 'Handbook bot',
      shortName: 'Handbook bot',
      tagline: 'Follows the seven written rules in the strategy handbook.',
      badge: '7 rules',
    },
    {
      id: 2,
      name: 'Classic bot',
      shortName: 'Classic bot',
      tagline: 'Standard hand-coded Sueca bot without the handbook upgrades.',
      badge: 'Standard',
    },
    {
      id: 3,
      name: 'Early AI',
      shortName: 'Early AI',
      tagline: 'Archived first-generation evolved AI.',
      badge: 'Archived',
    },
    {
      id: 4,
      name: 'Basic bot',
      shortName: 'Basic bot',
      tagline: 'Simple beginner-level Sueca bot.',
      badge: 'Easy',
    },
  ],
  pt: [
    {
      id: 0,
      name: 'IA Neural',
      shortName: 'IA Neural',
      tagline: 'Jogador mais forte. Conta cartas jogadas, controla trunfos e lê o parceiro.',
      badge: 'Mais forte',
      requiresNeural: true,
    },
    {
      id: 1,
      name: 'Bot do manual',
      shortName: 'Bot manual',
      tagline: 'Segue as sete regras escritas no manual de estratégia.',
      badge: '7 regras',
    },
    {
      id: 2,
      name: 'Bot clássico',
      shortName: 'Clássico',
      tagline: 'Bot tradicional de Sueca sem as melhorias do manual.',
      badge: 'Base',
    },
    {
      id: 3,
      name: 'IA inicial',
      shortName: 'IA inicial',
      tagline: 'Primeira experiência arquivada de inteligência artificial.',
      badge: 'Arquivo',
    },
    {
      id: 4,
      name: 'Bot simples',
      shortName: 'Simples',
      tagline: 'Bot básico de nível iniciante.',
      badge: 'Fácil',
    },
  ],
};

export function getBotOptions(locale: Locale): BotOption[] {
  return BOT_OPTIONS_BY_LOCALE[locale];
}

export interface SuitMeta {
  index: number;
  name: string;
  symbol: string;
  isRed: boolean;
  color: string;
  bgTint: string;
}

const SUITS_BY_LOCALE: Record<Locale, SuitMeta[]> = {
  en: [
    { index: 0, name: 'Hearts', symbol: '♥', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
    { index: 1, name: 'Diamonds', symbol: '♦', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
    { index: 2, name: 'Clubs', symbol: '♣', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
    { index: 3, name: 'Spades', symbol: '♠', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
  ],
  pt: [
    { index: 0, name: 'Copas', symbol: '♥', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
    { index: 1, name: 'Ouros', symbol: '♦', isRed: true, color: '#b42318', bgTint: '#fef2f2' },
    { index: 2, name: 'Paus', symbol: '♣', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
    { index: 3, name: 'Espadas', symbol: '♠', isRed: false, color: '#18181b', bgTint: '#f4f4f5' },
  ],
};

export const SUITS = SUITS_BY_LOCALE.en;

export function getSuits(locale: Locale): SuitMeta[] {
  return SUITS_BY_LOCALE[locale];
}

const RANKS_BY_LOCALE: Record<Locale, Array<{ label: string; name: string; points: number }>> = {
  en: [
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
  ],
  pt: [
    { label: '2', name: 'Dois', points: 0 },
    { label: '3', name: 'Três', points: 0 },
    { label: '4', name: 'Quatro', points: 0 },
    { label: '5', name: 'Cinco', points: 0 },
    { label: '6', name: 'Seis', points: 0 },
    { label: 'Q', name: 'Dama', points: 2 },
    { label: 'J', name: 'Valete', points: 3 },
    { label: 'K', name: 'Rei', points: 4 },
    { label: '7', name: 'Sete', points: 10 },
    { label: 'A', name: 'Ás', points: 11 },
  ],
};

export function cardSuit(card: number, locale: Locale = 'en'): SuitMeta {
  const list = SUITS_BY_LOCALE[locale];
  return list[Math.floor(card / 10)] ?? list[0];
}

export function cardRank(card: number, locale: Locale = 'en') {
  const list = RANKS_BY_LOCALE[locale];
  return list[card % 10] ?? list[0];
}

export function formatCard(card: number): string {
  const rank = cardRank(card, 'en');
  const suit = cardSuit(card, 'en');
  return `${rank.label}${suit.symbol}`;
}

export function seatLabel(seat: number, locale: Locale = 'en'): string {
  const s = COPY[locale].seats;
  switch (seat) {
    case 0:
      return s.you;
    case 1:
      return s.leftOpp;
    case 2:
      return s.partner;
    case 3:
      return s.rightOpp;
    default:
      return `${seat}`;
  }
}

export function botShortName(botType: number, neuralLoaded: boolean, locale: Locale = 'en'): string {
  if (botType === 0 && !neuralLoaded) {
    return locale === 'pt' ? 'Bot manual' : 'Handbook bot';
  }
  const found = BOT_OPTIONS_BY_LOCALE[locale].find((opt) => opt.id === botType);
  return found ? found.shortName : 'Bot';
}

export function isExplicitHandbookRule(primaryRule: string): boolean {
  return primaryRule !== 'baseline' && primaryRule !== 'forced';
}
