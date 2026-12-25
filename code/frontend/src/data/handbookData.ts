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
  verdictTag: 'Confirmed' | 'Refined' | 'Conditional' | 'Refuted' | 'Mixed' | 'Diverges';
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

export const HANDBOOK_RULES: HandbookRuleCard[] = [
  {
    id: 'rule_feed',
    number: 1,
    code: 'Depth2 / FeedAndLead',
    title: 'Feed partner when secure; protect points in third seat',
    shortLabel: 'Partner feeding',
    condition:
      'Partner is winning the trick in 3rd or 4th seat and you hold at least two legal non-trumps with different point values.',
    recommendation:
      'When following suit, feed your highest non-trump. Off-suit, feed high when partner is secure (always in 4th seat; in 3rd seat only when 4th seat cannot beat partner given known voids) and play low when vulnerable. Production FeedAndLead also saves off-suit Aces in 3rd seat, feeding a scoring non-master or playing low.',
    counterfactualEvidence:
      '4th-seat feeding averages +1.561 points (+2.148 pp strict win, +0.074 net match points) across 1,157 held-out test states.',
    fullGameEvidence:
      'Frozen Depth2 gained +3.833, +1.250, +4.050, and +2.083 pp across four strong neural-v1 and corrected-PIMC environments. Adding H2 on top of H1 added +3.683 pp against v3_s2 Direct.',
    exception:
      'In 3rd seat, feeding an Ace (-0.649 pts) or feeding when partner won with a trump (-1.260 pts) has negative marginal averages. Yet adding SmartFeed3rd on top of FeedAndLead lost -0.500 pp against v3_s2 Direct and hurt F+All5 versus F+Clean2.',
    relatedWisdomIds: ['W6'],
  },
  {
    id: 'rule_trump4',
    number: 2,
    code: 'L1 + Trump4Plus',
    title: 'Hold trumps on lead unless holding four or more',
    shortLabel: '4+ trump lead',
    condition:
      'You are leading to a trick with four or more trumps in hand and at least one trump still unseen (or with L1, no deterministic non-trump master to cash).',
    recommendation:
      'Avoid leading from 1, 2, or 3 trumps (except Rule 3). With 4+ trumps and unseen trumps remaining, draw trumps: lead the Trump Ace if you hold it, otherwise your lowest trump.',
    counterfactualEvidence:
      'Leading from 1 or 2 trumps loses -1.760 and -1.199 points; 3 trumps sits near zero (-0.070 pts). With 4+ trumps, trump leads average +0.937 points (+1.104 pp, +0.057 net match points).',
    fullGameEvidence:
      'F+Trump4Plus alone gained +0.136 points (+0.550 pp margin, +0.009 net match points) versus FeedAndLead and +0.109 points versus v3_s2 Direct, firing on 1.1% to 1.2% of non-forced decisions.',
    exception:
      'Leading a trump with fewer than four trumps can occasionally work in deep score deficits (trailing by 17+ points while opponents sit at 38 to 59), an exploratory tree branch not needed in F+Clean2.',
    relatedWisdomIds: ['W2'],
  },
  {
    id: 'rule_l2_escape',
    number: 3,
    code: 'L2',
    title: 'Escape honor-only non-trump leads with a master trump',
    shortLabel: 'Honor-only escape',
    condition:
      'You are leading, hold at least one non-trump master, every non-trump suit you hold has a lowest card worth more than 2 points, and your highest trump is itself a master trump.',
    recommendation:
      'Lead that master trump instead of breaking an expensive non-trump honor suit.',
    counterfactualEvidence:
      'Prevents forced leads from unsupported K/J/7 holdings when you have no 0-point or Queen exit card.',
    fullGameEvidence:
      'Added incrementally on top of Depth2 + L1, L2 cleared zero in all four tested environments in the human-rules retest (+0.350 to +1.083 pp win margin).',
    exception:
      'Requires both a non-trump master and a master trump; holding trumps alongside expensive non-trumps alone is not enough.',
    relatedWisdomIds: ['W2', 'W3'],
  },
  {
    id: 'rule_singleton_void',
    number: 4,
    code: 'SingletonVoid',
    title: 'Lead an early low singleton to create a ruffing void',
    shortLabel: 'Singleton void',
    condition:
      'You are leading on tricks 0 to 4, hold at least one trump, and baseline play already picks a 0-point non-trump lead (Trump4Plus takes priority when both apply).',
    recommendation:
      'Choose your lowest-ranked 0-point non-trump singleton from a suit where neither opponent is known void.',
    counterfactualEvidence:
      'Gains +0.840 points (+1.292 pp) overall across 2,127 test states, jumping to +1.582 points (+2.402 pp, higher predicted win probability in 85.4% of opening states) on trick 0.',
    fullGameEvidence:
      'Strongest individual surgical upgrade: +0.967 pp margin (+0.359 pts, +0.019 net MP) versus FeedAndLead. Paired with Trump4Plus in F+Clean2, clears zero on all four metrics against both FeedAndLead (+1.633 pp) and v3_s2 Direct (+1.383 pp).',
    exception:
      'Do not expect the same value with zero trumps in hand (strict-win interval crosses zero at +0.349 pp) or into a suit where an opponent is already known void.',
    relatedWisdomIds: ['W4'],
  },
  {
    id: 'rule_anti_naked_seven',
    number: 5,
    code: 'AntiNakedSeven',
    title: 'Never lead a naked unguarded Seven (bisca)',
    shortLabel: 'Avoid naked 7',
    condition:
      'You are leading a non-trump suit and hold a Seven that is neither the suit boss nor guarded by that suit’s Ace, while another safer non-trump exists.',
    recommendation:
      'Play a safer non-trump card (lowest points, then lowest rank) instead of exposing 10 points into an unseen Ace.',
    counterfactualEvidence:
      'Leading an unguarded non-trump Seven loses -3.920 card points (-6.926 pp strict win, -0.206 net match points) across 2,006 test states, helping in only 3.6% of states.',
    fullGameEvidence:
      'Because FeedAndLead already prefers low leads and L2 escapes honor-only hands, AntiNakedSeven fires on only 0.006% to 0.016% of non-forced decisions on top of F+Clean2 (incremental delta indistinguishable from zero). For human players, it remains an essential habit.',
    exception:
      'A boss Seven (Ace already played) or an Ace-guarded Seven is far less dangerous, though still negative on average (-0.642 pts for boss Seven) compared to the teacher’s best alternative lead.',
    relatedWisdomIds: ['W3'],
  },
];

export const WISDOM_VERDICTS: WisdomEntry[] = [
  {
    id: 'W1',
    question: 'Cash an Ace on lead',
    comparison: 'Best non-trump Ace vs best other legal lead (overall / trick 0)',
    states: '3,422 / 693',
    ptsDelta: '-0.324 / -0.772',
    winDelta: '-0.915 / -1.433 pp',
    mpDelta: '-0.025 / -0.031',
    verdictTag: 'Refuted',
    summary:
      'Unconditional Ace leading loses to the best alternative on average, especially into a known opponent void (-4.447 pts) or with 7+ unseen cards in the suit (-0.713 pts).',
    ruleId: 'rule_singleton_void',
  },
  {
    id: 'W2',
    question: 'Lead trumps with trump majority',
    comparison: 'Best trump vs best non-trump (own > out / own >= 4)',
    states: '808 / 635',
    ptsDelta: '-0.409 / +0.937',
    winDelta: '-0.520 / +1.104 pp',
    mpDelta: '-0.015 / +0.057',
    verdictTag: 'Refined',
    summary:
      'Bare majority still loses; 3 trumps sit near zero (-0.070 pts). Four or more trumps is the favorable observed subgroup (helps in 57.6% of states).',
    ruleId: 'rule_trump4',
  },
  {
    id: 'W3',
    question: 'Avoid leading a Seven (bisca)',
    comparison: 'Best non-trump Seven vs best other lead (naked / boss)',
    states: '2,006 / 2,346',
    ptsDelta: '-3.920 / -0.642',
    winDelta: '-6.926 / -1.416 pp',
    mpDelta: '-0.206 / -0.045',
    verdictTag: 'Confirmed',
    summary:
      'Leading a naked unguarded Seven gives a strict positive win delta in only 3.6% of applicable states. One of the costliest errors in Sueca.',
    ruleId: 'rule_anti_naked_seven',
  },
  {
    id: 'W4',
    question: 'Lead a low singleton to create a void',
    comparison: 'Best 0-pt singleton vs best 0-pt non-singleton (all / trick 0 / 3+ trumps)',
    states: '2,127 / 295 / 526',
    ptsDelta: '+0.840 / +1.582 / +1.307',
    winDelta: '+1.292 / +2.402 / +2.034 pp',
    mpDelta: '+0.039 / +0.072 / +0.063',
    verdictTag: 'Confirmed',
    summary:
      'Strong evidence when choosing between low leads. On trick 0, higher predicted win probability in 85.4% of opening states (+2.402 pp average).',
    ruleId: 'rule_singleton_void',
  },
  {
    id: 'W5',
    question: 'Lead into partner’s known void',
    comparison: 'Best lead into partner void vs best other legal lead',
    states: '1,491',
    ptsDelta: '+0.319 [+0.162, +0.477]',
    winDelta: '-0.030 [-0.478, +0.418] pp',
    mpDelta: '+0.004 [-0.007, +0.015]',
    verdictTag: 'Mixed',
    summary:
      'Card points rise (+0.426 pts on tricks 5 to 8), while strict-win and net match-point intervals remain uncertain around zero.',
  },
  {
    id: 'W6',
    question: 'Feed partner your highest card',
    comparison: 'Highest scoring non-trump vs lowest 0-pt (4th / 3rd / 3rd Ace / 3rd trump)',
    states: '1,157 / 2,705 / 566 / 476',
    ptsDelta: '+1.561 / +0.245 / -0.649 / -1.260',
    winDelta: '+2.148 / +0.519 / -1.493 / -2.309 pp',
    mpDelta: '+0.074 / +0.010 / -0.043 / -0.076',
    verdictTag: 'Conditional',
    summary:
      'Strongly confirmed in 4th seat. In 3rd seat, marginal subgroups favor feeding a Seven (+0.741 pts) or K/J/Q (+0.365 pts) but penalize Aces and partner-trump tricks.',
    ruleId: 'rule_feed',
  },
  {
    id: 'W7',
    question: 'Trump vs discard & Rule 17',
    comparison: 'Lowest winning trump vs lowest non-trump discard (0 pts / 2-4 / 10+ / Rule 17)',
    states: '790 / 928 / 1,055 / 187',
    ptsDelta: '-0.755 / +1.559 / +10.035 / +0.743',
    winDelta: '-1.784 / +2.248 / +16.525 / +0.492 pp',
    mpDelta: '-0.058 / +0.076 / +0.481 / +0.019',
    verdictTag: 'Refined',
    summary:
      'Zero trick points is the best compact split, capturing 97.04% of GBDT phase-aligned gain. Rule 17’s single-trump win CI crosses zero ([-0.721, +1.706] pp).',
  },
  {
    id: 'W8',
    question: 'Overtake partner when following suit',
    comparison: 'Highest winning follow vs lowest duck (3rd seat / 4th seat)',
    states: '650 / 389',
    ptsDelta: '+1.461 / +0.187',
    winDelta: '+1.685 / -0.178 [-0.935, +0.578] pp',
    mpDelta: '+0.067 / +0.013',
    verdictTag: 'Conditional',
    summary:
      'Third-seat overtaking improves the mean by protecting the trick from fourth seat. Fourth-seat overtaking is inconclusive.',
  },
  {
    id: 'W9',
    question: 'Beat winning opponent when following suit',
    comparison: 'Cheapest winning follow vs lowest duck (overall / later opp void)',
    states: '3,009 / 91',
    ptsDelta: '+2.395 / +0.182',
    winDelta: '+3.579 / +0.675 [-1.260, +2.610] pp',
    mpDelta: '+0.119 / +0.017',
    verdictTag: 'Confirmed',
    summary:
      'Strongly positive overall (+12.303 pts on 10+ point tricks); the benefit attenuates in the small known-void subgroup.',
  },
  {
    id: 'W10',
    question: 'Points vs strict win vs match points',
    comparison: 'Selected-card disagreement across legal cards (overall / trick 6)',
    states: '36,000 / 3,873',
    ptsDelta: '0.177 / 0.401 pts regret',
    winDelta: '22.7% / 33.4% disagree',
    mpDelta: '18.8% / 30.8% disagree',
    verdictTag: 'Diverges',
    summary:
      'Optimizing points instead of win probability costs 0.506 pp per move on trick 6. Win vs match points diverge most when abs(score_diff) > 25 (24.3% disagreement).',
  },
];

export const PARETO_PHASE_ALIGNED: ParetoPoint[] = [
  {
    budget: 0,
    leavesUsed: 0,
    objectiveRegret: 0.008609,
    ptsRegret: 0.6283,
    winRegretPp: 1.1914,
    sharePct: 0.0,
    allocation: 'Best constant per dilemma',
  },
  {
    budget: 2,
    leavesUsed: 2,
    objectiveRegret: 0.008088,
    ptsRegret: 0.6322,
    winRegretPp: 1.1353,
    sharePct: 23.6,
    allocation: 'leading_trump d1',
  },
  {
    budget: 4,
    leavesUsed: 4,
    objectiveRegret: 0.007665,
    ptsRegret: 0.5995,
    winRegretPp: 1.101,
    sharePct: 42.7,
    allocation: 'leading_ace d1, leading_trump d1',
  },
  {
    budget: 8,
    leavesUsed: 8,
    objectiveRegret: 0.007027,
    ptsRegret: 0.5432,
    winRegretPp: 1.014,
    sharePct: 71.6,
    allocation: 'leading_ace d1, leading_trump d2, trump_vs_discard d1',
  },
  {
    budget: 16,
    leavesUsed: 16,
    objectiveRegret: 0.006558,
    ptsRegret: 0.5007,
    winRegretPp: 0.9383,
    sharePct: 92.8,
    allocation: 'd2 on leading_ace, leading_trump, feeding_high, trump_vs_discard',
  },
  {
    budget: 32,
    leavesUsed: 31,
    objectiveRegret: 0.006399,
    ptsRegret: 0.5099,
    winRegretPp: 0.9024,
    sharePct: 100.0,
    allocation: 'd3 on leading_trump, feeding_high, overtake; d2 on leading_ace, ruff',
  },
];

export const PARETO_PURE_WIN: ParetoPoint[] = [
  {
    budget: 0,
    leavesUsed: 0,
    objectiveRegret: 0.011914,
    ptsRegret: 0.6283,
    winRegretPp: 1.1914,
    sharePct: 0.0,
    allocation: 'Best constant per dilemma',
  },
  {
    budget: 2,
    leavesUsed: 2,
    objectiveRegret: 0.011353,
    ptsRegret: 0.6322,
    winRegretPp: 1.1353,
    sharePct: 19.2,
    allocation: 'leading_trump d1',
  },
  {
    budget: 4,
    leavesUsed: 4,
    objectiveRegret: 0.010724,
    ptsRegret: 0.6056,
    winRegretPp: 1.0724,
    sharePct: 40.7,
    allocation: 'leading_trump d1, trump_vs_discard d1',
  },
  {
    budget: 8,
    leavesUsed: 8,
    objectiveRegret: 0.010087,
    ptsRegret: 0.5757,
    winRegretPp: 1.0087,
    sharePct: 62.5,
    allocation: 'leading_trump d1, feeding_high d2, trump_vs_discard d1',
  },
  {
    budget: 16,
    leavesUsed: 16,
    objectiveRegret: 0.009341,
    ptsRegret: 0.5447,
    winRegretPp: 0.9341,
    sharePct: 88.0,
    allocation: 'd2 on leading_ace, feeding_high, overtake; d1 on leading_trump, ruff',
  },
  {
    budget: 32,
    leavesUsed: 31,
    objectiveRegret: 0.008989,
    ptsRegret: 0.5327,
    winRegretPp: 0.8989,
    sharePct: 100.0,
    allocation: 'feeding_high d4, trump_vs_discard d3, d2 on leading_ace, leading_trump, overtake',
  },
];

export const CONFIRMATORY_RESULTS: ConfirmatoryRow[] = [
  {
    label: 'F+Clean2 vs FeedAndLead (2-seat)',
    pts: '+0.571 [+0.415, +0.727]',
    strictWin: '+0.950 pp',
    winMargin: '+1.633 pp [+0.654, +2.613]',
    netMp: '+0.028',
    tone: 'positive',
  },
  {
    label: 'F+Clean2 vs v3_s2 Direct (2-seat)',
    pts: '+0.267 [+0.083, +0.451]',
    strictWin: '+0.667 pp',
    winMargin: '+1.383 pp [+0.215, +2.552]',
    netMp: '+0.016',
    tone: 'positive',
  },
  {
    label: 'F+Clean2 minus F+All5 (vs FeedAndLead)',
    pts: '+0.118 [+0.062, +0.174]',
    strictWin: '+0.250 pp',
    winMargin: '+0.533 pp [+0.131, +0.936]',
    netMp: '+0.007',
    tone: 'positive',
  },
  {
    label: 'F+Clean2 minus F+All5 (1-seat w/ v3_s2)',
    pts: '+0.099 [+0.057, +0.140]',
    strictWin: '+0.233 pp',
    winMargin: '+0.442 pp [+0.160, +0.724]',
    netMp: '+0.006',
    tone: 'positive',
  },
  {
    label: 'F+Clean2 minus F+All5 (vs PIMC-32)',
    pts: '+0.148 [+0.077, +0.220]',
    strictWin: '+0.383 pp',
    winMargin: '+0.733 pp [+0.291, +1.176]',
    netMp: '+0.010',
    tone: 'positive',
  },
  {
    label: 'Negative control: HB_All vs FeedAndLead',
    pts: '-1.522',
    strictWin: '-2.700 pp',
    winMargin: '-5.400 pp [-7.041, -3.759]',
    netMp: '-0.080',
    tone: 'negative',
  },
];

export const DILEMMA_META: Record<string, DilemmaMeta> = {
  lead_four_trumps: {
    id: 'lead_four_trumps',
    badge: 'Lead · 4+ trumps',
    cue: 'You hold four or more trumps with unseen trumps still out.',
    ruleId: 'rule_trump4',
    wisdomId: 'W2',
  },
  lead_singleton_void: {
    id: 'lead_singleton_void',
    badge: 'Chance to create a void',
    cue: 'Early trick with trumps in hand and a 0-point singleton available.',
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
    badge: 'Lead · Cash Ace or hold?',
    cue: 'Choosing between leading a non-trump Ace or developing another suit.',
    ruleId: 'rule_singleton_void',
    wisdomId: 'W1',
  },
  feed_partner_4th: {
    id: 'feed_partner_4th',
    badge: 'Partner is winning · 4th seat',
    cue: 'Partner already controls the trick and nobody plays after you.',
    ruleId: 'rule_feed',
    wisdomId: 'W6',
  },
  feed_partner_3rd: {
    id: 'feed_partner_3rd',
    badge: 'Partner is winning · 3rd seat',
    cue: 'Partner leads the trick, but fourth seat still acts behind you.',
    ruleId: 'rule_feed',
    wisdomId: 'W6',
  },
  trump_vs_discard_zero: {
    id: 'trump_vs_discard_zero',
    badge: 'Zero-point ruff decision',
    cue: 'Void in the led suit against an opponent on a 0-point trick.',
    ruleId: 'rule_feed',
    wisdomId: 'W7',
  },
  trump_vs_discard_points: {
    id: 'trump_vs_discard_points',
    badge: 'Points on table · Ruff decision',
    cue: 'Void in the led suit while an opponent is taking points.',
    ruleId: 'rule_feed',
    wisdomId: 'W7',
  },
  overtake_partner_3rd: {
    id: 'overtake_partner_3rd',
    badge: '3rd seat · Overtake partner?',
    cue: 'Following suit while partner is winning, with fourth seat behind.',
    ruleId: 'rule_feed',
    wisdomId: 'W8',
  },
  beat_opponent_void_risk: {
    id: 'beat_opponent_void_risk',
    badge: 'Follow · Opponent void behind',
    cue: 'A later opponent is known void in the led suit.',
    ruleId: 'rule_feed',
    wisdomId: 'W9',
  },
};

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

export function primaryRuleLabel(primaryRule: string): string {
  switch (primaryRule) {
    case 'forced':
      return 'Forced move';
    case 'trump_4_plus':
      return 'Rule 2 · Trump4Plus';
    case 'l1_trumps':
      return 'Rule 2 · L1';
    case 'singleton_void':
      return 'Rule 4 · SingletonVoid';
    case 'anti_naked_seven':
      return 'Rule 5 · AntiNakedSeven';
    case 'l2_escape':
      return 'Rule 3 · L2 escape';
    case 'feed_partner':
      return 'Rule 1 · Partner feeding';
    default:
      return 'Baseline heuristic';
  }
}
