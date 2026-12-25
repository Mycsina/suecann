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
      name: 'Neural v3 (v3_s2)',
      shortName: 'Neural v3',
      tagline: 'Zero-search recurrent belief network trained from 128-world critic search.',
      badge: 'Strongest',
      requiresNeural: true,
    },
    {
      id: 1,
      name: 'Handbook (F+Clean2)',
      shortName: 'Handbook',
      tagline: 'Validated five-rule human strategy (FeedAndLead, SingletonVoid, and Trump4Plus).',
      badge: 'Validated',
    },
    {
      id: 2,
      name: 'Hard bot (heuristic)',
      shortName: 'Hard bot',
      tagline: 'Handcrafted deterministic Sueca heuristic baseline.',
      badge: 'Baseline',
    },
    {
      id: 3,
      name: 'WANN (legacy)',
      shortName: 'WANN',
      tagline: 'Archived weight-agnostic neuroevolution champion from phase 1.',
      badge: 'Legacy',
    },
    {
      id: 4,
      name: 'Initial bot (legacy)',
      shortName: 'Initial',
      tagline: 'Simple early heuristic benchmark.',
      badge: 'Legacy',
    },
  ],
  pt: [
    {
      id: 0,
      name: 'Neural v3 (v3_s2)',
      shortName: 'Neural v3',
      tagline: 'Rede recorrente de crenças sem pesquisa, treinada com crítica em 128 mundos.',
      badge: 'Mais forte',
      requiresNeural: true,
    },
    {
      id: 1,
      name: 'Manual (F+Clean2)',
      shortName: 'Manual',
      tagline: 'Estratégia humana validada (FeedAndLead, SingletonVoid e Trump4Plus).',
      badge: 'Validado',
    },
    {
      id: 2,
      name: 'Bot difícil (heurística)',
      shortName: 'Difícil',
      tagline: 'Heurística determinística manual de Sueca.',
      badge: 'Referência',
    },
    {
      id: 3,
      name: 'WANN (legado)',
      shortName: 'WANN',
      tagline: 'Campeão arquivado de neuroevolução sem pesos da fase 1.',
      badge: 'Legado',
    },
    {
      id: 4,
      name: 'Bot inicial (legado)',
      shortName: 'Inicial',
      tagline: 'Heurística simples inicial de referência.',
      badge: 'Legado',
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
    return locale === 'pt' ? 'Manual (reserva)' : 'Handbook (fallback)';
  }
  const found = BOT_OPTIONS_BY_LOCALE[locale].find((opt) => opt.id === botType);
  return found ? found.shortName : 'Bot';
}
