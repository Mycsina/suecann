import type { Locale } from '../i18n';

export type VerdictKey = 'confirmed' | 'refined' | 'conditional' | 'refuted' | 'mixed' | 'diverges';

export interface HandbookRuleCard {
  id: string;
  number: number;
  code: string;
  title: string;
  shortLabel: string;
  condition: string;
  recommendation: string;
  counterfactualEvidence: string;
  fullGameEvidence: string;
  exception: string;
  relatedWisdomIds: string[];
}

export interface WisdomEntry {
  id: string;
  question: string;
  comparison: string;
  states: string;
  ptsDelta: string;
  winDelta: string;
  mpDelta: string;
  verdictKey: VerdictKey;
  verdictLabel: string;
  summary: string;
  ruleId?: string;
}

export interface ParetoPoint {
  budget: number;
  leavesUsed: number;
  objectiveRegret: number;
  ptsRegret: number;
  winRegretPp: number;
  sharePct: number;
  allocation: string;
}

export interface ConfirmatoryRow {
  label: string;
  pts: string;
  strictWin: string;
  winMargin: string;
  netMp: string;
  tone: 'positive' | 'neutral' | 'negative';
}

export interface DilemmaMeta {
  id: string;
  badge: string;
  cue: string;
  ruleId: string;
  wisdomId: string;
}

export interface HandbookContent {
  rules: HandbookRuleCard[];
  wisdom: WisdomEntry[];
  paretoPhase: ParetoPoint[];
  paretoWin: ParetoPoint[];
  confirmatory: ConfirmatoryRow[];
  dilemmas: Record<string, DilemmaMeta>;
  verdictFilterLabels: Record<VerdictKey, string>;
}

const EN_CONTENT: HandbookContent = {
  verdictFilterLabels: {
    confirmed: 'Confirmed',
    refined: 'Refined',
    conditional: 'Conditional',
    refuted: 'Refuted',
    mixed: 'Mixed',
    diverges: 'Diverges',
  },
  rules: [
    {
      id: 'rule_feed',
      number: 1,
      code: 'Depth2 and FeedAndLead',
      title: 'Feed partner when secure and protect points in third seat',
      shortLabel: 'Partner feeding',
      condition:
        'Partner is winning the trick in third or fourth seat and you hold at least two legal non-trumps with different point values.',
      recommendation:
        'Feed your highest non-trump when following suit. Off-suit, feed high when partner is secure (fourth seat, or third seat when fourth seat cannot beat partner given known voids) and play low when vulnerable. FeedAndLead also holds back off-suit Aces in third seat, feeding a scoring non-master or playing low.',
      counterfactualEvidence:
        'Fourth-seat feeding averages +1.561 points (+2.148 percentage points strict win and +0.074 net match points) across 1,157 held-out test states.',
      fullGameEvidence:
        'Frozen Depth2 gained +3.833, +1.250, +4.050, and +2.083 percentage points across four neural-v1 and corrected-PIMC environments. Adding H2 on top of H1 added +3.683 percentage points against v3_s2 Direct.',
      exception:
        'In third seat, feeding an Ace (-0.649 points) or feeding when partner won with a trump (-1.260 points) shows negative marginal averages. Adding SmartFeed3rd on top of FeedAndLead still lost -0.500 percentage points against v3_s2 Direct and reduced F+All5 below F+Clean2.',
      relatedWisdomIds: ['W6'],
    },
    {
      id: 'rule_trump4',
      number: 2,
      code: 'L1 and Trump4Plus',
      title: 'Hold trumps on lead unless you hold four or more',
      shortLabel: 'Four or more trumps on lead',
      condition:
        'You are leading to a trick with four or more trumps in hand and at least one trump still unseen (or under L1, no deterministic non-trump master to cash).',
      recommendation:
        'Avoid leading from 1, 2, or 3 trumps outside Rule 3. With four or more trumps and unseen trumps remaining, lead the Trump Ace if you hold it and otherwise lead your lowest trump.',
      counterfactualEvidence:
        'Leading from 1 or 2 trumps loses -1.760 and -1.199 points, while 3 trumps sit near zero (-0.070 points). With four or more trumps, trump leads average +0.937 points (+1.104 percentage points and +0.057 net match points).',
      fullGameEvidence:
        'F+Trump4Plus alone gained +0.136 points (+0.550 percentage points margin and +0.009 net match points) against FeedAndLead and +0.109 points against v3_s2 Direct. It fires on 1.1% to 1.2% of non-forced moves.',
      exception:
        'Leading a trump with fewer than four trumps appears in an exploratory tree branch when trailing by 17 or more points with opponents at 38 to 59 points. F+Clean2 omits that branch.',
      relatedWisdomIds: ['W2'],
    },
    {
      id: 'rule_l2_escape',
      number: 3,
      code: 'L2',
      title: 'Escape honor-only non-trump leads with a master trump',
      shortLabel: 'Honor-only lead escape',
      condition:
        'You are leading, you hold at least one non-trump master, every non-trump suit you hold has a lowest card worth more than 2 points, and your highest trump is a master trump.',
      recommendation:
        'Lead that master trump instead of breaking an expensive non-trump honor suit.',
      counterfactualEvidence:
        'This rule avoids leading out of unsupported King, Jack, or Seven holdings when you have no zero-point or Queen exit card.',
      fullGameEvidence:
        'Added on top of Depth2 and L1, L2 cleared zero in all four tested environments in the human-rules retest (+0.350 to +1.083 percentage points win margin).',
      exception:
        'Both a non-trump master and a master trump are required. Holding trumps alongside expensive non-trumps alone does not trigger L2.',
      relatedWisdomIds: ['W2', 'W3'],
    },
    {
      id: 'rule_singleton_void',
      number: 4,
      code: 'SingletonVoid',
      title: 'Lead an early zero-point singleton to create a ruffing void',
      shortLabel: 'Early singleton void',
      condition:
        'You are leading on tricks 1 to 5, you hold at least one trump, and baseline play already picks a zero-point non-trump lead. Trump4Plus takes priority when both apply.',
      recommendation:
        'Lead your lowest-ranked zero-point non-trump singleton from a suit where neither opponent is known void.',
      counterfactualEvidence:
        'This choice gains +0.840 points (+1.292 percentage points) overall across 2,127 test states. On trick 1, it raises predicted win probability in 85.4% of applicable opening states, averaging +2.402 percentage points (+1.582 points).',
      fullGameEvidence:
        'SingletonVoid is the strongest individual surgical upgrade (+0.967 percentage points margin, +0.359 points, and +0.019 net match points against FeedAndLead). Combined with Trump4Plus in F+Clean2, it clears zero on all four metrics against both FeedAndLead (+1.633 percentage points) and v3_s2 Direct (+1.383 percentage points).',
      exception:
        'With zero trumps in hand, the strict-win interval crosses zero (+0.349 percentage points). Avoid leading a singleton into a suit where an opponent is already known void.',
      relatedWisdomIds: ['W4'],
    },
    {
      id: 'rule_anti_naked_seven',
      number: 5,
      code: 'AntiNakedSeven',
      title: 'Never lead a naked unguarded Seven',
      shortLabel: 'Avoid naked Seven',
      condition:
        'You are leading a non-trump suit and hold a Seven that is neither the suit boss nor guarded by that suit Ace, while another safer non-trump exists.',
      recommendation:
        'Lead a safer non-trump card (lowest points, then lowest rank) instead of exposing 10 points to an unseen Ace.',
      counterfactualEvidence:
        'Leading an unguarded non-trump Seven loses -3.920 card points (-6.926 percentage points strict win and -0.206 net match points) across 2,006 test states. It helps in only 3.6% of states.',
      fullGameEvidence:
        'FeedAndLead already prefers low leads and L2 escapes honor-only suits, so AntiNakedSeven fires on only 0.006% to 0.016% of non-forced moves on top of F+Clean2. For human players, avoiding naked Sevens remains a high-value habit.',
      exception:
        'A boss Seven (Ace already played) or an Ace-guarded Seven is less risky, though boss Sevens still average -0.642 points against the teacher best alternative.',
      relatedWisdomIds: ['W3'],
    },
  ],
  wisdom: [
    {
      id: 'W1',
      question: 'Cash an Ace on lead',
      comparison: 'Best non-trump Ace vs best other legal lead (overall and trick 1)',
      states: '3,422 / 693',
      ptsDelta: '-0.324 / -0.772',
      winDelta: '-0.915 / -1.433 percentage points',
      mpDelta: '-0.025 / -0.031',
      verdictKey: 'refuted',
      verdictLabel: 'Refuted',
      summary:
        'Unconditional Ace leading loses to the best alternative on average. Losses grow into a known opponent void (-4.447 points) or with 7 or more unseen cards in the suit (-0.713 points).',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W2',
      question: 'Lead trumps with a trump majority',
      comparison: 'Best trump vs best non-trump (majority and 4 or more trumps)',
      states: '808 / 635',
      ptsDelta: '-0.409 / +0.937',
      winDelta: '-0.520 / +1.104 percentage points',
      mpDelta: '-0.015 / +0.057',
      verdictKey: 'refined',
      verdictLabel: 'Refined',
      summary:
        'A bare majority loses on average and 3 trumps sit near zero (-0.070 points). Four or more trumps is the positive subgroup and helps in 57.6% of applicable states.',
      ruleId: 'rule_trump4',
    },
    {
      id: 'W3',
      question: 'Avoid leading a Seven (bisca)',
      comparison: 'Best non-trump Seven vs best other lead (naked and boss)',
      states: '2,006 / 2,346',
      ptsDelta: '-3.920 / -0.642',
      winDelta: '-6.926 / -1.416 percentage points',
      mpDelta: '-0.206 / -0.045',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmed',
      summary:
        'Leading an unguarded Seven produces a positive win delta in only 3.6% of applicable states. It is one of the costliest opening errors in Sueca.',
      ruleId: 'rule_anti_naked_seven',
    },
    {
      id: 'W4',
      question: 'Lead a low singleton to create a void',
      comparison: 'Best zero-point singleton vs best zero-point non-singleton (all, trick 1, 3 or more trumps)',
      states: '2,127 / 295 / 526',
      ptsDelta: '+0.840 / +1.582 / +1.307',
      winDelta: '+1.292 / +2.402 / +2.034 percentage points',
      mpDelta: '+0.039 / +0.072 / +0.063',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmed',
      summary:
        'Strong evidence favors singletons when choosing between low leads. On trick 1, singletons give higher predicted win probability in 85.4% of applicable states (+2.402 percentage points average).',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W5',
      question: 'Lead into partner known void',
      comparison: 'Best lead into partner void vs best other legal lead',
      states: '1,491',
      ptsDelta: '+0.319 [+0.162, +0.477]',
      winDelta: '-0.030 [-0.478, +0.418] percentage points',
      mpDelta: '+0.004 [-0.007, +0.015]',
      verdictKey: 'mixed',
      verdictLabel: 'Mixed',
      summary:
        'Card points improve (+0.426 points on tricks 6 to 9). Strict-win and net match-point intervals cross zero and remain uncertain.',
    },
    {
      id: 'W6',
      question: 'Feed partner your highest card',
      comparison: 'Highest scoring non-trump vs lowest zero-point card (4th, 3rd, 3rd Ace, 3rd partner trump)',
      states: '1,157 / 2,705 / 566 / 476',
      ptsDelta: '+1.561 / +0.245 / -0.649 / -1.260',
      winDelta: '+2.148 / +0.519 / -1.493 / -2.309 percentage points',
      mpDelta: '+0.074 / +0.010 / -0.043 / -0.076',
      verdictKey: 'conditional',
      verdictLabel: 'Conditional',
      summary:
        'Fourth-seat feeding gains strongly. In third seat, separate marginal subgroups favor feeding a Seven (+0.741 points) or King, Jack, or Queen (+0.365 points), while Aces and partner-trump tricks lose on average.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W7',
      question: 'Trump or discard and Rule 17',
      comparison: 'Lowest winning trump vs lowest non-trump discard (0 points, 2 to 4, 10 or more, Rule 17)',
      states: '790 / 928 / 1,055 / 187',
      ptsDelta: '-0.755 / +1.559 / +10.035 / +0.743',
      winDelta: '-1.784 / +2.248 / +16.525 / +0.492 percentage points',
      mpDelta: '-0.058 / +0.076 / +0.481 / +0.019',
      verdictKey: 'refined',
      verdictLabel: 'Refined',
      summary:
        'Zero trick points is the best compact observed split, capturing 97.04% of the fitted gradient-boosting phase-aligned gain. Rule 17 single-trump win confidence interval crosses zero ([-0.721, +1.706] percentage points).',
    },
    {
      id: 'W8',
      question: 'Overtake partner when following suit',
      comparison: 'Highest winning follow vs lowest duck (3rd seat and 4th seat)',
      states: '650 / 389',
      ptsDelta: '+1.461 / +0.187',
      winDelta: '+1.685 / -0.178 [-0.935, +0.578] percentage points',
      mpDelta: '+0.067 / +0.013',
      verdictKey: 'conditional',
      verdictLabel: 'Conditional',
      summary:
        'Third-seat overtaking improves the mean by protecting the trick from fourth seat. Fourth-seat overtaking is inconclusive.',
    },
    {
      id: 'W9',
      question: 'Beat a winning opponent when following suit',
      comparison: 'Cheapest winning follow vs lowest duck (overall and later opponent void)',
      states: '3,009 / 91',
      ptsDelta: '+2.395 / +0.182',
      winDelta: '+3.579 / +0.675 [-1.260, +2.610] percentage points',
      mpDelta: '+0.119 / +0.017',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmed',
      summary:
        'Beating an opponent gains strongly overall (+12.303 points on tricks with 10 or more points). The gain weakens in the 91-state known-void subgroup.',
    },
    {
      id: 'W10',
      question: 'Card points vs strict win vs match points',
      comparison: 'Selected-card disagreement across legal cards (overall and trick 7)',
      states: '36,000 / 3,873',
      ptsDelta: '0.177 / 0.401 points regret',
      winDelta: '22.7% / 33.4% disagree',
      mpDelta: '18.8% / 30.8% disagree',
      verdictKey: 'diverges',
      verdictLabel: 'Diverges',
      summary:
        'Optimizing card points instead of win probability costs 0.506 percentage points per decision on trick 7. Win probability and match points diverge most when the score difference exceeds 25 points (24.3% disagreement).',
    },
  ],
  paretoPhase: [
    {
      budget: 0,
      leavesUsed: 0,
      objectiveRegret: 0.008609,
      ptsRegret: 0.6283,
      winRegretPp: 1.1914,
      sharePct: 0.0,
      allocation: 'best constant per dilemma',
    },
    {
      budget: 2,
      leavesUsed: 2,
      objectiveRegret: 0.008088,
      ptsRegret: 0.6322,
      winRegretPp: 1.1353,
      sharePct: 23.6,
      allocation: 'leading trump depth 1',
    },
    {
      budget: 4,
      leavesUsed: 4,
      objectiveRegret: 0.007665,
      ptsRegret: 0.5995,
      winRegretPp: 1.101,
      sharePct: 42.7,
      allocation: 'leading Ace depth 1 and leading trump depth 1',
    },
    {
      budget: 8,
      leavesUsed: 8,
      objectiveRegret: 0.007027,
      ptsRegret: 0.5432,
      winRegretPp: 1.014,
      sharePct: 71.6,
      allocation: 'leading Ace depth 1, leading trump depth 2, and trump vs discard depth 1',
    },
    {
      budget: 16,
      leavesUsed: 16,
      objectiveRegret: 0.006558,
      ptsRegret: 0.5007,
      winRegretPp: 0.9383,
      sharePct: 92.8,
      allocation: 'depth 2 on leading Ace, leading trump, feeding, and trump vs discard',
    },
    {
      budget: 32,
      leavesUsed: 31,
      objectiveRegret: 0.006399,
      ptsRegret: 0.5099,
      winRegretPp: 0.9024,
      sharePct: 100.0,
      allocation: 'depth 3 on leading trump, feeding, and overtaking, plus depth 2 on leading Ace and trump vs discard',
    },
  ],
  paretoWin: [
    {
      budget: 0,
      leavesUsed: 0,
      objectiveRegret: 0.011914,
      ptsRegret: 0.6283,
      winRegretPp: 1.1914,
      sharePct: 0.0,
      allocation: 'best constant per dilemma',
    },
    {
      budget: 2,
      leavesUsed: 2,
      objectiveRegret: 0.011353,
      ptsRegret: 0.6322,
      winRegretPp: 1.1353,
      sharePct: 19.2,
      allocation: 'leading trump depth 1',
    },
    {
      budget: 4,
      leavesUsed: 4,
      objectiveRegret: 0.010724,
      ptsRegret: 0.6056,
      winRegretPp: 1.0724,
      sharePct: 40.7,
      allocation: 'leading trump depth 1 and trump vs discard depth 1',
    },
    {
      budget: 8,
      leavesUsed: 8,
      objectiveRegret: 0.010087,
      ptsRegret: 0.5757,
      winRegretPp: 1.0087,
      sharePct: 62.5,
      allocation: 'leading trump depth 1, feeding depth 2, and trump vs discard depth 1',
    },
    {
      budget: 16,
      leavesUsed: 16,
      objectiveRegret: 0.009341,
      ptsRegret: 0.5447,
      winRegretPp: 0.9341,
      sharePct: 88.0,
      allocation: 'depth 2 on leading Ace, feeding, and overtaking, plus depth 1 on leading trump and trump vs discard',
    },
    {
      budget: 32,
      leavesUsed: 31,
      objectiveRegret: 0.008989,
      ptsRegret: 0.5327,
      winRegretPp: 0.8989,
      sharePct: 100.0,
      allocation: 'feeding depth 4, trump vs discard depth 3, and depth 2 on leading Ace, leading trump, and overtaking',
    },
  ],
  confirmatory: [
    {
      label: 'F+Clean2 vs FeedAndLead (two seats)',
      pts: '+0.571 [+0.415, +0.727]',
      strictWin: '+0.950 percentage points',
      winMargin: '+1.633 percentage points [+0.654, +2.613]',
      netMp: '+0.028',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 vs v3_s2 Direct (two seats)',
      pts: '+0.267 [+0.083, +0.451]',
      strictWin: '+0.667 percentage points',
      winMargin: '+1.383 percentage points [+0.215, +2.552]',
      netMp: '+0.016',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 minus F+All5 (against FeedAndLead)',
      pts: '+0.118 [+0.062, +0.174]',
      strictWin: '+0.250 percentage points',
      winMargin: '+0.533 percentage points [+0.131, +0.936]',
      netMp: '+0.007',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 minus F+All5 (one seat with v3_s2)',
      pts: '+0.099 [+0.057, +0.140]',
      strictWin: '+0.233 percentage points',
      winMargin: '+0.442 percentage points [+0.160, +0.724]',
      netMp: '+0.006',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 minus F+All5 (against PIMC-32)',
      pts: '+0.148 [+0.077, +0.220]',
      strictWin: '+0.383 percentage points',
      winMargin: '+0.733 percentage points [+0.291, +1.176]',
      netMp: '+0.010',
      tone: 'positive',
    },
    {
      label: 'Negative control HB_All vs FeedAndLead',
      pts: '-1.522',
      strictWin: '-2.700 percentage points',
      winMargin: '-5.400 percentage points [-7.041, -3.759]',
      netMp: '-0.080',
      tone: 'negative',
    },
  ],
  dilemmas: {
    lead_four_trumps: {
      id: 'lead_four_trumps',
      badge: 'Lead with 4 or more trumps',
      cue: 'You hold four or more trumps and unseen trumps remain.',
      ruleId: 'rule_trump4',
      wisdomId: 'W2',
    },
    lead_singleton_void: {
      id: 'lead_singleton_void',
      badge: 'Chance to create a void',
      cue: 'Early trick with trumps in hand and a zero-point singleton available.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W4',
    },
    lead_naked_seven: {
      id: 'lead_naked_seven',
      badge: 'Naked Seven warning',
      cue: 'You hold an unguarded non-trump Seven while its Ace is unseen.',
      ruleId: 'rule_anti_naked_seven',
      wisdomId: 'W3',
    },
    lead_honor_escape: {
      id: 'lead_honor_escape',
      badge: 'Honor-only lead escape',
      cue: 'Every non-trump suit starts above 2 points and you hold a master trump.',
      ruleId: 'rule_l2_escape',
      wisdomId: 'W2',
    },
    lead_ace_choice: {
      id: 'lead_ace_choice',
      badge: 'Lead Ace or hold',
      cue: 'You can cash a non-trump Ace or lead another suit.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W1',
    },
    feed_partner_4th: {
      id: 'feed_partner_4th',
      badge: 'Partner winning in 4th seat',
      cue: 'Partner already controls the trick and nobody plays after you.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    feed_partner_3rd: {
      id: 'feed_partner_3rd',
      badge: 'Partner winning in 3rd seat',
      cue: 'Partner leads the trick, and fourth seat still plays behind you.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    trump_vs_discard_zero: {
      id: 'trump_vs_discard_zero',
      badge: 'Zero-point ruff choice',
      cue: 'You are void in the led suit against an opponent on a zero-point trick.',
      ruleId: 'rule_feed',
      wisdomId: 'W7',
    },
    trump_vs_discard_points: {
      id: 'trump_vs_discard_points',
      badge: 'Ruff choice with points on table',
      cue: 'You are void in the led suit while an opponent is taking points.',
      ruleId: 'rule_feed',
      wisdomId: 'W7',
    },
    overtake_partner_3rd: {
      id: 'overtake_partner_3rd',
      badge: 'Overtake partner in 3rd seat',
      cue: 'You are following suit while partner is winning, with fourth seat behind.',
      ruleId: 'rule_feed',
      wisdomId: 'W8',
    },
    beat_opponent_void_risk: {
      id: 'beat_opponent_void_risk',
      badge: 'Opponent void behind',
      cue: 'A later opponent is already known void in the led suit.',
      ruleId: 'rule_feed',
      wisdomId: 'W9',
    },
  },
};

const PT_CONTENT: HandbookContent = {
  verdictFilterLabels: {
    confirmed: 'Confirmado',
    refined: 'Refinado',
    conditional: 'Condicional',
    refuted: 'Refutado',
    mixed: 'Misto',
    diverges: 'Diverge',
  },
  rules: [
    {
      id: 'rule_feed',
      number: 1,
      code: 'Depth2 e FeedAndLead',
      title: 'Carregar o parceiro quando está seguro e proteger pontos em terceiro',
      shortLabel: 'Dar pontos ao parceiro',
      condition:
        'O parceiro está a ganhar a vaza em terceiro ou quarto lugar e tens pelo menos duas cartas legais fora de trunfo com pontuações diferentes.',
      recommendation:
        'Ao assistir ao naipe, dá a tua carta mais pontuada fora de trunfo. Ao baldar, carrega quando o parceiro está seguro (em quarto lugar, ou em terceiro quando o quarto jogador não pode ganhar segundo as falhas conhecidas) e joga baixo se estiver vulnerável. O FeedAndLead também guarda Ases fora de trunfo em terceiro lugar, dando outra carta pontuada ou jogando baixo.',
      counterfactualEvidence:
        'Carregar em quarto lugar ganha em média +1,561 pontos (+2,148 pontos percentuais em vitória estrita e +0,074 pontos de partida líquidos) em 1.157 estados de teste.',
      fullGameEvidence:
        'O Depth2 congelado ganhou +3,833, +1,250, +4,050 e +2,083 pontos percentuais em quatro ambientes com neural v1 e PIMC corrigido. Adicionar H2 sobre H1 somou +3,683 pontos percentuais contra o v3_s2 Direct.',
      exception:
        'Em terceiro lugar, dar um Ás (-0,649 pontos) ou carregar quando o parceiro cortou com trunfo (-1,260 pontos) tem média marginal negativa. Ainda assim, adicionar SmartFeed3rd ao FeedAndLead perdeu -0,500 pontos percentuais contra o v3_s2 Direct e reduziu o F+All5 face ao F+Clean2.',
      relatedWisdomIds: ['W6'],
    },
    {
      id: 'rule_trump4',
      number: 2,
      code: 'L1 e Trump4Plus',
      title: 'Guardar trunfos na saída exceto com quatro ou mais trunfos',
      shortLabel: 'Sair a trunfo com 4 ou mais',
      condition:
        'Vais sair para a vaza com quatro ou mais trunfos na mão e ainda há pelo menos um trunfo por sair (ou no L1, não tens nenhuma carta dominante fora de trunfo para cobrar).',
      recommendation:
        'Evita sair a trunfo com 1, 2 ou 3 trunfos fora da Regra 3. Com quatro ou mais trunfos e trunfos ainda em jogo, puxa pelo Ás de trunfo se o tiveres ou pelo teu trunfo mais baixo.',
      counterfactualEvidence:
        'Sair com 1 ou 2 trunfos perde -1,760 e -1,199 pontos, e 3 trunfos ficam perto de zero (-0,070 pontos). Com quatro ou mais trunfos, sair a trunfo ganha em média +0,937 pontos (+1,104 pontos percentuais e +0,057 pontos de partida líquidos).',
      fullGameEvidence:
        'O F+Trump4Plus isolado ganhou +0,136 pontos (+0,550 pontos percentuais de margem e +0,009 pontos de partida líquidos) contra o FeedAndLead e +0,109 pontos contra o v3_s2 Direct, disparando em 1,1% a 1,2% das jogadas não forçadas.',
      exception:
        'Sair a trunfo com menos de quatro trunfos surge num ramo exploratório quando perdes por 17 ou mais pontos e os adversários têm entre 38 e 59 pontos. O F+Clean2 não inclui esse ramo.',
      relatedWisdomIds: ['W2'],
    },
    {
      id: 'rule_l2_escape',
      number: 3,
      code: 'L2',
      title: 'Evitar saídas em naipes só de honras usando um trunfo dominante',
      shortLabel: 'Fugir de saídas de honras',
      condition:
        'Vais sair, tens pelo menos uma carta dominante fora de trunfo, todos os teus naipes fora de trunfo têm a carta mais baixa acima de 2 pontos e o teu trunfo mais alto domina o naipe.',
      recommendation:
        'Sai com esse trunfo dominante em vez de abrir um naipe caro fora de trunfo.',
      counterfactualEvidence:
        'Esta regra evita abrir naipes de Rei, Valete ou Sete quando não tens cartas de zero pontos nem Damas para escapar.',
      fullGameEvidence:
        'Adicionada sobre Depth2 e L1, a regra L2 superou zero nos quatro ambientes testados na revalidação de regras humanas (+0,350 a +1,083 pontos percentuais de margem).',
      exception:
        'São necessários tanto uma carta dominante fora de trunfo como um trunfo dominante. Ter apenas trunfos e cartas caras não basta para ativar L2.',
      relatedWisdomIds: ['W2', 'W3'],
    },
    {
      id: 'rule_singleton_void',
      number: 4,
      code: 'SingletonVoid',
      title: 'Sair cedo com carta seca de zero pontos para criar falha',
      shortLabel: 'Carta seca para falha',
      condition:
        'Vais sair nas vazas 1 a 5, tens pelo menos um trunfo na mão e a heurística base já escolheu uma carta de zero pontos fora de trunfo. O Trump4Plus tem prioridade quando ambos se aplicam.',
      recommendation:
        'Sai com a carta seca de zero pontos mais baixa de um naipe onde nenhum adversário tenha falha conhecida.',
      counterfactualEvidence:
        'Ganha +0,840 pontos (+1,292 pontos percentuais) no total de 2.127 estados de teste. Na vaza 1, melhora a probabilidade de vitória prevista em 85,4% dos estados aplicáveis (+2,402 pontos percentuais e +1,582 pontos em média).',
      fullGameEvidence:
        'O SingletonVoid é a melhoria individual mais forte (+0,967 pontos percentuais de margem, +0,359 pontos e +0,019 pontos de partida líquidos contra o FeedAndLead). Junto com o Trump4Plus no F+Clean2, supera zero nas quatro métricas contra o FeedAndLead (+1,633 pontos percentuais) e o v3_s2 Direct (+1,383 pontos percentuais).',
      exception:
        'Sem trunfos na mão, o intervalo de vitória estrita cruza zero (+0,349 pontos percentuais). Evita sair em carta seca num naipe onde um adversário já mostrou falha.',
      relatedWisdomIds: ['W4'],
    },
    {
      id: 'rule_anti_naked_seven',
      number: 5,
      code: 'AntiNakedSeven',
      title: 'Nunca sair com um Sete desprotegido (bisca seca)',
      shortLabel: 'Evitar Sete desprotegido',
      condition:
        'Vais sair num naipe fora de trunfo e tens um Sete que não domina o naipe nem está acompanhado pelo Ás desse naipe, havendo outra carta segura fora de trunfo.',
      recommendation:
        'Escolhe outra carta fora de trunfo mais segura (menos pontos e depois valor mais baixo) em vez de expor 10 pontos a um Ás por sair.',
      counterfactualEvidence:
        'Sair com um Sete desprotegido perde -3,920 pontos (-6,926 pontos percentuais de vitória estrita e -0,206 pontos de partida líquidos) em 2.006 estados de teste. Só ajuda em 3,6% dos casos.',
      fullGameEvidence:
        'Como o FeedAndLead já prefere cartas baixas e o L2 foge de mãos só de honras, o AntiNakedSeven dispara em apenas 0,006% a 0,016% das jogadas não forçadas sobre o F+Clean2. Para jogadores humanos, continua a ser um hábito essencial.',
      exception:
        'Um Sete dominante (Ás já jogado) ou protegido pelo Ás é menos perigoso, embora um Sete dominante ainda perca -0,642 pontos em média contra a melhor saída alternativa do professor.',
      relatedWisdomIds: ['W3'],
    },
  ],
  wisdom: [
    {
      id: 'W1',
      question: 'Sair logo com um Ás',
      comparison: 'Melhor Ás fora de trunfo vs melhor outra saída legal (global e vaza 1)',
      states: '3.422 / 693',
      ptsDelta: '-0,324 / -0,772',
      winDelta: '-0,915 / -1,433 pontos percentuais',
      mpDelta: '-0,025 / -0,031',
      verdictKey: 'refuted',
      verdictLabel: 'Refutado',
      summary:
        'Sair sempre de Ás perde em média para a melhor alternativa. A perda agrava-se contra uma falha adversária conhecida (-4,447 pontos) ou com 7 ou mais cartas por sair no naipe (-0,713 pontos).',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W2',
      question: 'Puxar trunfo com maioria de trunfos',
      comparison: 'Melhor trunfo vs melhor carta fora de trunfo (maioria e 4 ou mais trunfos)',
      states: '808 / 635',
      ptsDelta: '-0,409 / +0,937',
      winDelta: '-0,520 / +1,104 pontos percentuais',
      mpDelta: '-0,015 / +0,057',
      verdictKey: 'refined',
      verdictLabel: 'Refinado',
      summary:
        'Uma maioria curta perde em média e 3 trunfos ficam perto de zero (-0,070 pontos). Quatro ou mais trunfos é o subgrupo positivo, ajudando em 57,6% dos estados.',
      ruleId: 'rule_trump4',
    },
    {
      id: 'W3',
      question: 'Evitar sair com um Sete (bisca)',
      comparison: 'Melhor Sete fora de trunfo vs melhor outra saída (desprotegido e dominante)',
      states: '2.006 / 2.346',
      ptsDelta: '-3,920 / -0,642',
      winDelta: '-6,926 / -1,416 pontos percentuais',
      mpDelta: '-0,206 / -0,045',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmado',
      summary:
        'Sair com um Sete desprotegido só dá ganho positivo de vitória em 3,6% dos estados aplicáveis. É um dos erros mais caros da Sueca.',
      ruleId: 'rule_anti_naked_seven',
    },
    {
      id: 'W4',
      question: 'Sair em carta seca baixa para criar falha',
      comparison: 'Melhor carta seca de zero pontos vs melhor não seca de zero pontos (total, vaza 1, 3 ou mais trunfos)',
      states: '2.127 / 295 / 526',
      ptsDelta: '+0,840 / +1,582 / +1,307',
      winDelta: '+1,292 / +2,402 / +2,034 pontos percentuais',
      mpDelta: '+0,039 / +0,072 / +0,063',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmado',
      summary:
        'Forte evidência a favor da carta seca ao escolher entre saídas baixas. Na vaza 1, melhora a probabilidade de vitória prevista em 85,4% dos estados (+2,402 pontos percentuais em média).',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W5',
      question: 'Sair para a falha conhecida do parceiro',
      comparison: 'Melhor saída para falha do parceiro vs melhor outra saída legal',
      states: '1.491',
      ptsDelta: '+0,319 [+0,162, +0,477]',
      winDelta: '-0,030 [-0,478, +0,418] pontos percentuais',
      mpDelta: '+0,004 [-0,007, +0,015]',
      verdictKey: 'mixed',
      verdictLabel: 'Misto',
      summary:
        'Os pontos de cartas sobem (+0,426 pontos nas vazas 6 a 9), mas os intervalos de vitória estrita e pontos de partida cruzam zero.',
    },
    {
      id: 'W6',
      question: 'Carregar o parceiro com a carta mais alta',
      comparison: 'Maior carta pontuada vs menor carta de zero pontos (4.º, 3.º, Ás em 3.º, trunfo do parceiro)',
      states: '1.157 / 2.705 / 566 / 476',
      ptsDelta: '+1,561 / +0,245 / -0,649 / -1,260',
      winDelta: '+2,148 / +0,519 / -1,493 / -2,309 pontos percentuais',
      mpDelta: '+0,074 / +0,010 / -0,043 / -0,076',
      verdictKey: 'conditional',
      verdictLabel: 'Condicional',
      summary:
        'Confirmado em quarto lugar. Em terceiro lugar, subgrupos marginais favorecem carregar Sete (+0,741 pontos) ou Rei, Valete ou Dama (+0,365 pontos), enquanto dar Ás ou carregar sobre trunfo do parceiro perde em média.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W7',
      question: 'Cortar ou baldar e Regra 17',
      comparison: 'Menor trunfo vencedor vs menor balda fora de trunfo (0 pontos, 2 a 4, 10 ou mais, Regra 17)',
      states: '790 / 928 / 1.055 / 187',
      ptsDelta: '-0,755 / +1,559 / +10,035 / +0,743',
      winDelta: '-1,784 / +2,248 / +16,525 / +0,492 pontos percentuais',
      mpDelta: '-0,058 / +0,076 / +0,481 / +0,019',
      verdictKey: 'refined',
      verdictLabel: 'Refinado',
      summary:
        'Zero pontos na vaza é a melhor divisão compacta observada, capturando 97,04% do ganho por fase do modelo de referência. O intervalo da Regra 17 com um só trunfo cruza zero ([-0,721, +1,706] pontos percentuais).',
    },
    {
      id: 'W8',
      question: 'Ultrapassar o parceiro ao assistir',
      comparison: 'Carta vencedora mais alta vs carta baixa (3.º lugar e 4.º lugar)',
      states: '650 / 389',
      ptsDelta: '+1,461 / +0,187',
      winDelta: '+1,685 / -0,178 [-0,935, +0,578] pontos percentuais',
      mpDelta: '+0,067 / +0,013',
      verdictKey: 'conditional',
      verdictLabel: 'Condicional',
      summary:
        'Ultrapassar em terceiro lugar melhora a média ao proteger a vaza do quarto jogador. Em quarto lugar o efeito é inconclusivo.',
    },
    {
      id: 'W9',
      question: 'Bater adversário vencedor ao assistir',
      comparison: 'Carta vencedora mais barata vs carta mais baixa (global e adversário posterior com falha)',
      states: '3.009 / 91',
      ptsDelta: '+2,395 / +0,182',
      winDelta: '+3,579 / +0,675 [-1,260, +2,610] pontos percentuais',
      mpDelta: '+0,119 / +0,017',
      verdictKey: 'confirmed',
      verdictLabel: 'Confirmado',
      summary:
        'Ganho forte no geral (+12,303 pontos em vazas com 10 ou mais pontos). O ganho enfraquece no pequeno subgrupo de 91 estados com adversário seguinte em falha.',
    },
    {
      id: 'W10',
      question: 'Pontos vs vitória estrita vs pontos de partida',
      comparison: 'Discordância na carta escolhida entre cartas legais (global e vaza 7)',
      states: '36.000 / 3.873',
      ptsDelta: '0,177 / 0,401 pontos de perda',
      winDelta: '22,7% / 33,4% divergem',
      mpDelta: '18,8% / 30,8% divergem',
      verdictKey: 'diverges',
      verdictLabel: 'Diverge',
      summary:
        'Maximizar pontos em vez de probabilidade de vitória custa 0,506 pontos percentuais por jogada na vaza 7. Vitória e pontos de partida divergem mais quando a diferença de pontuação passa 25 pontos (24,3%).',
    },
  ],
  paretoPhase: [
    {
      budget: 0,
      leavesUsed: 0,
      objectiveRegret: 0.008609,
      ptsRegret: 0.6283,
      winRegretPp: 1.1914,
      sharePct: 0.0,
      allocation: 'melhor constante em cada dilema',
    },
    {
      budget: 2,
      leavesUsed: 2,
      objectiveRegret: 0.008088,
      ptsRegret: 0.6322,
      winRegretPp: 1.1353,
      sharePct: 23.6,
      allocation: 'saída a trunfo profundidade 1',
    },
    {
      budget: 4,
      leavesUsed: 4,
      objectiveRegret: 0.007665,
      ptsRegret: 0.5995,
      winRegretPp: 1.101,
      sharePct: 42.7,
      allocation: 'saída de Ás profundidade 1 e saída a trunfo profundidade 1',
    },
    {
      budget: 8,
      leavesUsed: 8,
      objectiveRegret: 0.007027,
      ptsRegret: 0.5432,
      winRegretPp: 1.014,
      sharePct: 71.6,
      allocation: 'saída de Ás profundidade 1, saída a trunfo profundidade 2 e cortar ou baldar profundidade 1',
    },
    {
      budget: 16,
      leavesUsed: 16,
      objectiveRegret: 0.006558,
      ptsRegret: 0.5007,
      winRegretPp: 0.9383,
      sharePct: 92.8,
      allocation: 'profundidade 2 em saída de Ás, saída a trunfo, carregar parceiro e cortar ou baldar',
    },
    {
      budget: 32,
      leavesUsed: 31,
      objectiveRegret: 0.006399,
      ptsRegret: 0.5099,
      winRegretPp: 0.9024,
      sharePct: 100.0,
      allocation: 'profundidade 3 em saída a trunfo, carregar e ultrapassar, mais profundidade 2 em Ás e cortar ou baldar',
    },
  ],
  paretoWin: [
    {
      budget: 0,
      leavesUsed: 0,
      objectiveRegret: 0.011914,
      ptsRegret: 0.6283,
      winRegretPp: 1.1914,
      sharePct: 0.0,
      allocation: 'melhor constante em cada dilema',
    },
    {
      budget: 2,
      leavesUsed: 2,
      objectiveRegret: 0.011353,
      ptsRegret: 0.6322,
      winRegretPp: 1.1353,
      sharePct: 19.2,
      allocation: 'saída a trunfo profundidade 1',
    },
    {
      budget: 4,
      leavesUsed: 4,
      objectiveRegret: 0.010724,
      ptsRegret: 0.6056,
      winRegretPp: 1.0724,
      sharePct: 40.7,
      allocation: 'saída a trunfo profundidade 1 e cortar ou baldar profundidade 1',
    },
    {
      budget: 8,
      leavesUsed: 8,
      objectiveRegret: 0.010087,
      ptsRegret: 0.5757,
      winRegretPp: 1.0087,
      sharePct: 62.5,
      allocation: 'saída a trunfo profundidade 1, carregar parceiro profundidade 2 e cortar ou baldar profundidade 1',
    },
    {
      budget: 16,
      leavesUsed: 16,
      objectiveRegret: 0.009341,
      ptsRegret: 0.5447,
      winRegretPp: 0.9341,
      sharePct: 88.0,
      allocation: 'profundidade 2 em saída de Ás, carregar e ultrapassar, mais profundidade 1 em trunfo e cortar ou baldar',
    },
    {
      budget: 32,
      leavesUsed: 31,
      objectiveRegret: 0.008989,
      ptsRegret: 0.5327,
      winRegretPp: 0.8989,
      sharePct: 100.0,
      allocation: 'carregar profundidade 4, cortar ou baldar profundidade 3 e profundidade 2 em Ás, trunfo e ultrapassar',
    },
  ],
  confirmatory: [
    {
      label: 'F+Clean2 vs FeedAndLead (dois lugares)',
      pts: '+0,571 [+0,415, +0,727]',
      strictWin: '+0,950 pontos percentuais',
      winMargin: '+1,633 pontos percentuais [+0,654, +2,613]',
      netMp: '+0,028',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 vs v3_s2 Direct (dois lugares)',
      pts: '+0,267 [+0,083, +0,451]',
      strictWin: '+0,667 pontos percentuais',
      winMargin: '+1,383 pontos percentuais [+0,215, +2,552]',
      netMp: '+0,016',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 menos F+All5 (contra FeedAndLead)',
      pts: '+0,118 [+0,062, +0,174]',
      strictWin: '+0,250 pontos percentuais',
      winMargin: '+0,533 pontos percentuais [+0,131, +0,936]',
      netMp: '+0,007',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 menos F+All5 (um lugar com v3_s2)',
      pts: '+0,099 [+0,057, +0,140]',
      strictWin: '+0,233 pontos percentuais',
      winMargin: '+0,442 pontos percentuais [+0,160, +0,724]',
      netMp: '+0,006',
      tone: 'positive',
    },
    {
      label: 'F+Clean2 menos F+All5 (contra PIMC-32)',
      pts: '+0,148 [+0,077, +0,220]',
      strictWin: '+0,383 pontos percentuais',
      winMargin: '+0,733 pontos percentuais [+0,291, +1,176]',
      netMp: '+0,010',
      tone: 'positive',
    },
    {
      label: 'Controlo negativo HB_All vs FeedAndLead',
      pts: '-1,522',
      strictWin: '-2,700 pontos percentuais',
      winMargin: '-5,400 pontos percentuais [-7,041, -3,759]',
      netMp: '-0,080',
      tone: 'negative',
    },
  ],
  dilemmas: {
    lead_four_trumps: {
      id: 'lead_four_trumps',
      badge: 'Saída com 4 ou mais trunfos',
      cue: 'Tens quatro ou mais trunfos e ainda há trunfos por sair.',
      ruleId: 'rule_trump4',
      wisdomId: 'W2',
    },
    lead_singleton_void: {
      id: 'lead_singleton_void',
      badge: 'Oportunidade de criar falha',
      cue: 'Vaza inicial com trunfos na mão e uma carta seca de zero pontos disponível.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W4',
    },
    lead_naked_seven: {
      id: 'lead_naked_seven',
      badge: 'Aviso de Sete desprotegido',
      cue: 'Tens um Sete fora de trunfo sem Ás enquanto o Ás ainda está em jogo.',
      ruleId: 'rule_anti_naked_seven',
      wisdomId: 'W3',
    },
    lead_honor_escape: {
      id: 'lead_honor_escape',
      badge: 'Fuga de saída em honras',
      cue: 'Todos os teus naipes fora de trunfo começam acima de 2 pontos e tens um trunfo dominante.',
      ruleId: 'rule_l2_escape',
      wisdomId: 'W2',
    },
    lead_ace_choice: {
      id: 'lead_ace_choice',
      badge: 'Sair de Ás ou guardar',
      cue: 'Podes cobrar um Ás fora de trunfo ou abrir outro naipe.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W1',
    },
    feed_partner_4th: {
      id: 'feed_partner_4th',
      badge: 'Parceiro a ganhar em 4.º',
      cue: 'O parceiro já controla a vaza e ninguém joga depois de ti.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    feed_partner_3rd: {
      id: 'feed_partner_3rd',
      badge: 'Parceiro a ganhar em 3.º',
      cue: 'O parceiro está a ganhar, mas o quarto jogador ainda vai jogar.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    trump_vs_discard_zero: {
      id: 'trump_vs_discard_zero',
      badge: 'Cortar ou baldar sem pontos',
      cue: 'Tens falha no naipe puxado contra um adversário numa vaza de zero pontos.',
      ruleId: 'rule_feed',
      wisdomId: 'W7',
    },
    trump_vs_discard_points: {
      id: 'trump_vs_discard_points',
      badge: 'Cortar vaza com pontos',
      cue: 'Tens falha no naipe puxado enquanto um adversário leva pontos.',
      ruleId: 'rule_feed',
      wisdomId: 'W7',
    },
    overtake_partner_3rd: {
      id: 'overtake_partner_3rd',
      badge: 'Ultrapassar o parceiro em 3.º',
      cue: 'Estás a assistir enquanto o parceiro ganha, com o quarto jogador atrás.',
      ruleId: 'rule_feed',
      wisdomId: 'W8',
    },
    beat_opponent_void_risk: {
      id: 'beat_opponent_void_risk',
      badge: 'Adversário seguinte em falha',
      cue: 'Um adversário que ainda vai jogar já mostrou falha no naipe puxado.',
      ruleId: 'rule_feed',
      wisdomId: 'W9',
    },
  },
};

export function getHandbookContent(locale: Locale): HandbookContent {
  return locale === 'pt' ? PT_CONTENT : EN_CONTENT;
}

export function ruleIdFromPrimaryRule(primaryRule: string): string {
  switch (primaryRule) {
    case 'trump_4_plus':
    case 'l1_trumps':
      return 'rule_trump4';
    case 'singleton_void':
      return 'rule_singleton_void';
    case 'anti_naked_seven':
      return 'rule_anti_naked_seven';
    case 'l2_escape':
      return 'rule_l2_escape';
    case 'feed_partner':
    case 'smart_feed_3rd':
    case 'h4_follow':
      return 'rule_feed';
    default:
      return 'rule_feed';
  }
}

export function primaryRuleLabel(primaryRule: string, locale: Locale = 'en'): string {
  if (locale === 'pt') {
    switch (primaryRule) {
      case 'forced':
        return 'Jogada forçada';
      case 'trump_4_plus':
        return 'Regra 2 (Trump4Plus)';
      case 'l1_trumps':
        return 'Regra 2 (L1)';
      case 'singleton_void':
        return 'Regra 4 (SingletonVoid)';
      case 'anti_naked_seven':
        return 'Regra 5 (AntiNakedSeven)';
      case 'l2_escape':
        return 'Regra 3 (L2)';
      case 'feed_partner':
        return 'Regra 1 (Dar pontos ao parceiro)';
      default:
        return 'Heurística base';
    }
  }
  switch (primaryRule) {
    case 'forced':
      return 'Forced move';
    case 'trump_4_plus':
      return 'Rule 2 (Trump4Plus)';
    case 'l1_trumps':
      return 'Rule 2 (L1)';
    case 'singleton_void':
      return 'Rule 4 (SingletonVoid)';
    case 'anti_naked_seven':
      return 'Rule 5 (AntiNakedSeven)';
    case 'l2_escape':
      return 'Rule 3 (L2 escape)';
    case 'feed_partner':
      return 'Rule 1 (Partner feeding)';
    default:
      return 'Baseline heuristic';
  }
}
