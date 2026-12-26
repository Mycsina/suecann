import type { Locale } from '../i18n';

export type VerdictKey = 'confirmed' | 'refined' | 'conditional' | 'refuted' | 'mixed' | 'diverges';

export interface HandbookRuleCard {
  id: string;
  number: number;
  title: string;
  shortLabel: string;
  condition: string;
  recommendation: string;
  whyItWorks: string;
  watchOut: string;
}

export interface WisdomEntry {
  id: string;
  number: number;
  question: string;
  ptsDelta: string;
  winDelta: string;
  verdictKey: VerdictKey;
  verdictLabel: string;
  summary: string;
  ruleId?: string;
}

export interface ParetoPoint {
  rules: number;
  ptsRegret: number;
  winRegretPp: number;
  sharePct: number;
  focus: string;
}

export interface BotMatchupRow {
  label: string;
  pts: string;
  winMargin: string;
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
  pareto: ParetoPoint[];
  matchups: BotMatchupRow[];
  dilemmas: Record<string, DilemmaMeta>;
  verdictFilterLabels: Record<VerdictKey, string>;
}

const EN_CONTENT: HandbookContent = {
  verdictFilterLabels: {
    confirmed: 'True',
    refined: 'Partly true',
    conditional: 'Depends',
    refuted: 'Myth',
    mixed: 'Mixed',
    diverges: 'Tradeoff',
  },
  rules: [
    {
      id: 'rule_feed',
      number: 1,
      title: 'Give points to your partner only when they are safe',
      shortLabel: 'Feed partner safely',
      condition:
        'Your partner is winning the trick in third or fourth seat and you have both point cards and low cards to choose from.',
      recommendation:
        'In fourth seat, throw your highest non-trump point card. In third seat, feed points only when the fourth player cannot beat or cut your partner. If fourth seat might still win, play a low card or overtake with the top remaining card.',
      whyItWorks:
        'Safe partner feeding is the single largest gain in Sueca (+1.6 points and +2.1 percentage points win chance in fourth seat, and +2 to +4 percentage points across full games).',
      watchOut:
        'Do not throw a Seven or an Ace onto your partner in third seat if the fourth player still holds higher cards or is out of the led suit with trumps left.',
    },
    {
      id: 'rule_trump4',
      number: 2,
      title: 'Lead trumps only when you hold four or more',
      shortLabel: 'Lead trumps with 4 or more',
      condition: 'You are leading to a trick and still have opponents with trumps left.',
      recommendation:
        'Hold your trumps when you have 1, 2, or 3 of them. Once you hold 4 or more trumps and trumps remain out, lead a trump (the Trump Ace if you hold it, otherwise your lowest trump) to pull opponents out of trumps.',
      whyItWorks:
        'Leading from 1 or 2 trumps loses 1.2 to 1.8 points on average. Leading with 4 or more trumps gains +0.9 points and +1.1 percentage points win chance.',
      watchOut:
        'Once you know no opponents have trumps left, stop drawing trumps and cash your side winners.',
    },
    {
      id: 'rule_l2_escape',
      number: 3,
      title: 'Lead a top trump to avoid breaking expensive side suits',
      shortLabel: 'Escape honor-only suits',
      condition:
        'You are leading, you hold a top side-suit winner, your highest trump is the best trump left, and every side suit you hold has only point cards above a Queen.',
      recommendation:
        'Lead that top trump instead of opening a fragile King, Jack, or Seven suit.',
      whyItWorks:
        'Avoids handing away points when you have no safe zero-point or Queen exit card. Added +0.4 to +1.1 percentage points across full games.',
      watchOut:
        'Only use this escape when your highest trump is guaranteed to win the trick.',
    },
    {
      id: 'rule_singleton_void',
      number: 4,
      title: 'Lead a low singleton early to build a ruffing void',
      shortLabel: 'Lead an early low singleton',
      condition:
        'You are leading in the first five tricks, you hold at least one trump, and you have a single zero-point card in a side suit.',
      recommendation:
        'Lead that zero-point singleton (as long as neither opponent is already out of that suit) so you can cut that suit with trumps later.',
      whyItWorks:
        'On trick 1, a low singleton improves win chance in 85% of opening hands (+1.6 points and +2.4 percentage points). It was the strongest single rule upgrade in full-game testing.',
      watchOut:
        'Building a void is much less useful when you hold zero trumps. If you have 4 or more trumps, drawing trumps comes first.',
    },
    {
      id: 'rule_anti_naked_seven',
      number: 5,
      title: 'Never lead an unguarded Seven',
      shortLabel: 'Do not lead a naked Seven',
      condition:
        'You are leading a side suit and hold a Seven without its Ace while the Ace has not been played yet.',
      recommendation:
        'Lead almost any safer non-trump card instead of putting 10 points straight into an unseen Ace.',
      whyItWorks:
        'Leading a naked Seven is one of the costliest mistakes in Sueca (-3.9 points and -6.9 percentage points win chance). It pays off in under 4% of hands.',
      watchOut:
        'Once the Ace of that suit has already been played, your Seven becomes the boss card and is safe to play.',
    },
    {
      id: 'rule_smart_discard',
      number: 6,
      title: 'Protect your Seven guard and clear singletons when discarding',
      shortLabel: 'Smart zero-point discards',
      condition:
        'You cannot follow suit, you are not cutting with a trump, and you have two or more zero-point cards to discard.',
      recommendation:
        'Never discard the only low card protecting an unguarded Seven. Among safe zero-point cards, discard a singleton if you hold trumps so you create a fresh void.',
      whyItWorks:
        'Confirmed across 6,000 test deals against the Neural AI (+0.14 points and +0.35 percentage points win chance) without adding complex counting.',
      watchOut:
        'If your partner is safely winning the trick, feed points under Rule 1 instead of discarding a zero-point card.',
    },
    {
      id: 'rule_endgame_lock',
      number: 7,
      title: 'Pull the last trumps for side winners and cut high to lock 61',
      shortLabel: 'Endgame trump control and 61 lock',
      condition:
        'Either 1 or 2 trumps remain out while you hold the top trump and a winning Ace or Seven, or cutting with an unbeatable high trump immediately reaches 61 points.',
      recommendation:
        'On lead, pull the last 1 or 2 opposing trumps with your top trump before cashing side winners. When cutting an opponent trick, use an unbeatable high trump if it guarantees 61 points right now.',
      whyItWorks:
        'Confirmed on two independent 3,000-deal tests. Pulling the last trumps adds +0.06 to +0.08 points against the Neural AI, and cutting high to lock 61 adds +0.35 to +0.45 percentage points win margin.',
      watchOut:
        'Using a high trump to guarantee 61 can give up a few extra points toward a Capote, which is a good trade when securing the deal win.',
    },
  ],
  wisdom: [
    {
      id: 'W1',
      number: 1,
      question: 'Always lead an Ace right away',
      ptsDelta: '-0.3 points (-0.8 on trick 1)',
      winDelta: '-0.9 percentage points',
      verdictKey: 'refuted',
      verdictLabel: 'Myth',
      summary:
        'Slamming an Ace immediately loses on average, especially if an opponent is already out of that suit (-4.4 points). Holding an Ace often catches an opponent Seven later.',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W2',
      number: 2,
      question: 'Lead trumps whenever you hold more trumps than average',
      ptsDelta: '+0.9 points with 4 or more',
      winDelta: '+1.1 percentage points',
      verdictKey: 'refined',
      verdictLabel: 'Partly true',
      summary:
        'Leading from 1 or 2 trumps is costly and 3 trumps break even. Wait until you hold 4 or more trumps to pull opponents out of trumps.',
      ruleId: 'rule_trump4',
    },
    {
      id: 'W3',
      number: 3,
      question: 'Never lead a Seven when the Ace is still out',
      ptsDelta: '-3.9 points',
      winDelta: '-6.9 percentage points',
      verdictKey: 'confirmed',
      verdictLabel: 'True',
      summary:
        'Strongly confirmed. Exposing an unguarded Seven loses nearly 4 points on average and helps in fewer than 4% of hands.',
      ruleId: 'rule_anti_naked_seven',
    },
    {
      id: 'W4',
      number: 4,
      question: 'Lead a low singleton early to make a void',
      ptsDelta: '+0.8 points (+1.6 on trick 1)',
      winDelta: '+1.3 percentage points (+2.4 on trick 1)',
      verdictKey: 'confirmed',
      verdictLabel: 'True',
      summary:
        'Strongly confirmed whenever you hold trumps. Opening with a zero-point singleton beats other low leads in 85% of trick-1 hands.',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W5',
      number: 5,
      question: 'Lead into your partner known void',
      ptsDelta: '+0.3 points',
      winDelta: '0.0 percentage points',
      verdictKey: 'mixed',
      verdictLabel: 'Mixed',
      summary:
        'Picks up a small number of extra points late in the hand, while overall deal win rate stays about even.',
    },
    {
      id: 'W6',
      number: 6,
      question: 'Always give your partner your highest point card',
      ptsDelta: '+1.6 points (4th) / -0.6 (3rd Ace)',
      winDelta: '+2.1 percentage points (4th)',
      verdictKey: 'conditional',
      verdictLabel: 'Depends',
      summary:
        'True in fourth seat. In third seat, check whether fourth seat can beat or trump your partner, and avoid dumping Aces blindly.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W7',
      number: 7,
      question: 'Save your trump when the trick has few points',
      ptsDelta: '-0.8 points (zero-point trick) / +1.6 (2 to 4 points)',
      winDelta: '-1.8 percentage points (zero-point) / +2.2 (2 to 4 points)',
      verdictKey: 'refined',
      verdictLabel: 'Partly true',
      summary:
        'The real cutoff is zero points, not under 5 points. Cutting a trick with even 2 to 4 points already pays off on average, while cutting a zero-point trick loses.',
    },
    {
      id: 'W8',
      number: 8,
      question: 'Overtake your partner to secure the trick',
      ptsDelta: '+1.5 points (3rd seat)',
      winDelta: '+1.7 percentage points (3rd seat)',
      verdictKey: 'conditional',
      verdictLabel: 'Depends',
      summary:
        'Helpful in third seat to stop fourth seat from stealing the trick. Unnecessary in fourth seat where nobody plays after you.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W9',
      number: 9,
      question: 'Beat the opponent winning card when following suit',
      ptsDelta: '+2.4 points (+12.3 on 10+ tricks)',
      winDelta: '+3.6 percentage points',
      verdictKey: 'confirmed',
      verdictLabel: 'True',
      summary:
        'Winning the trick cheaply is strongly positive overall, though the advantage shrinks when an opponent behind you is known to be out of the suit.',
    },
    {
      id: 'W10',
      number: 10,
      question: 'Playing for points is the same as playing to win',
      ptsDelta: 'Disagrees on 33% of trick-7 moves',
      winDelta: 'Costs 0.5 percentage points per late move',
      verdictKey: 'diverges',
      verdictLabel: 'Tradeoff',
      summary:
        'Early on, chasing points works well. After trick 5, securing 61 points safely often calls for a different card than chasing maximum points.',
    },
  ],
  pareto: [
    {
      rules: 0,
      ptsRegret: 0.63,
      winRegretPp: 1.19,
      sharePct: 0,
      focus: 'always playing the same default move',
    },
    {
      rules: 2,
      ptsRegret: 0.63,
      winRegretPp: 1.14,
      sharePct: 19,
      focus: 'when to lead trumps',
    },
    {
      rules: 4,
      ptsRegret: 0.61,
      winRegretPp: 1.07,
      sharePct: 41,
      focus: 'leading trumps and cutting zero-point tricks',
    },
    {
      rules: 8,
      ptsRegret: 0.58,
      winRegretPp: 1.01,
      sharePct: 63,
      focus: 'partner feeding, trump leads, and zero-point cuts',
    },
    {
      rules: 16,
      ptsRegret: 0.54,
      winRegretPp: 0.93,
      sharePct: 88,
      focus: 'feeding, Ace leads, trump leads, cuts, and third-seat overtakes',
    },
    {
      rules: 31,
      ptsRegret: 0.53,
      winRegretPp: 0.9,
      sharePct: 100,
      focus: 'fine-grained score and trump-count exceptions',
    },
  ],
  matchups: [
    {
      label: 'Handbook bot vs Classic bot',
      pts: '+2.6 points per deal',
      winMargin: '+8.2 percentage points',
      tone: 'positive',
    },
    {
      label: 'Adding Rules 2, 4, and 6 over feeding alone',
      pts: '+0.7 points per deal',
      winMargin: '+2.0 percentage points',
      tone: 'positive',
    },
    {
      label: 'Neural AI vs Handbook bot',
      pts: '+3.2 points per deal',
      winMargin: '+14.5 percentage points',
      tone: 'positive',
    },
    {
      label: 'Replacing all leads with raw AI rules (failed test)',
      pts: '-1.5 points per deal',
      winMargin: '-5.4 percentage points',
      tone: 'negative',
    },
  ],
  dilemmas: {
    lead_four_trumps: {
      id: 'lead_four_trumps',
      badge: '4 or more trumps on lead',
      cue: 'You hold four or more trumps and opponents may still have trumps.',
      ruleId: 'rule_trump4',
      wisdomId: 'W2',
    },
    lead_singleton_void: {
      id: 'lead_singleton_void',
      badge: 'Chance to build a void',
      cue: 'Early trick with trumps in hand and a low singleton available.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W4',
    },
    lead_naked_seven: {
      id: 'lead_naked_seven',
      badge: 'Unguarded Seven warning',
      cue: 'You hold a Seven in a side suit while its Ace is still out.',
      ruleId: 'rule_anti_naked_seven',
      wisdomId: 'W3',
    },
    lead_honor_escape: {
      id: 'lead_honor_escape',
      badge: 'Honor-only hand escape',
      cue: 'Every side suit holds only expensive honors and you have the top trump.',
      ruleId: 'rule_l2_escape',
      wisdomId: 'W2',
    },
    lead_ace_choice: {
      id: 'lead_ace_choice',
      badge: 'Cash an Ace or wait',
      cue: 'You can lead an Ace now or develop another suit first.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W1',
    },
    feed_partner_4th: {
      id: 'feed_partner_4th',
      badge: 'Partner winning in 4th seat',
      cue: 'Your partner already wins the trick and nobody plays after you.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    feed_partner_3rd: {
      id: 'feed_partner_3rd',
      badge: 'Partner winning in 3rd seat',
      cue: 'Your partner leads the trick, and the fourth player still acts behind you.',
      ruleId: 'rule_feed',
      wisdomId: 'W6',
    },
    trump_vs_discard_zero: {
      id: 'trump_vs_discard_zero',
      badge: 'Zero-point cut choice',
      cue: 'You are out of the led suit against an opponent on a zero-point trick.',
      ruleId: 'rule_smart_discard',
      wisdomId: 'W7',
    },
    trump_vs_discard_points: {
      id: 'trump_vs_discard_points',
      badge: 'Cut for points',
      cue: 'You are out of the led suit while an opponent is taking points.',
      ruleId: 'rule_smart_discard',
      wisdomId: 'W7',
    },
    overtake_partner_3rd: {
      id: 'overtake_partner_3rd',
      badge: 'Overtake partner in 3rd seat',
      cue: 'You are following suit while your partner wins, with fourth seat behind.',
      ruleId: 'rule_feed',
      wisdomId: 'W8',
    },
    beat_opponent_void_risk: {
      id: 'beat_opponent_void_risk',
      badge: 'Opponent out of suit behind',
      cue: 'An opponent behind you has already shown they are out of this suit.',
      ruleId: 'rule_feed',
      wisdomId: 'W9',
    },
  },
};

const PT_CONTENT: HandbookContent = {
  verdictFilterLabels: {
    confirmed: 'Verdade',
    refined: 'Em parte',
    conditional: 'Depende',
    refuted: 'Mito',
    mixed: 'Misto',
    diverges: 'Compromisso',
  },
  rules: [
    {
      id: 'rule_feed',
      number: 1,
      title: 'Carregar o parceiro apenas quando a vaza está segura',
      shortLabel: 'Carregar o parceiro com segurança',
      condition:
        'O parceiro está a ganhar a vaza em terceiro ou quarto lugar e tens tanto cartas com pontos como cartas baixas.',
      recommendation:
        'Em quarto lugar, dá a tua carta mais pontuada fora de trunfo. Em terceiro lugar, só carregues se o quarto jogador não puder bater nem cortar o parceiro. Se houver risco, joga baixo ou segura a vaza com a carta mais alta que falta.',
      whyItWorks:
        'Carregar bem o parceiro é o maior ganho individual na Sueca (+1,6 pontos e +2,1 pontos percentuais em quarto lugar, e +2 a +4 pontos percentuais em jogos completos).',
      watchOut:
        'Não dês um Sete nem um Ás em terceiro lugar se o quarto jogador ainda puder ter cartas mais altas ou já tiver falha no naipe com trunfos em jogo.',
    },
    {
      id: 'rule_trump4',
      number: 2,
      title: 'Puxar trunfo apenas com quatro ou mais trunfos',
      shortLabel: 'Puxar trunfo com 4 ou mais',
      condition: 'Vais sair para a vaza e os adversários ainda podem ter trunfos.',
      recommendation:
        'Guarda os trunfos quando tens 1, 2 ou 3. Com 4 ou mais trunfos e trunfos ainda por sair, puxa trunfo (pelo Ás de trunfo se o tiveres, ou pelo trunfo mais baixo) para secar os adversários.',
      whyItWorks:
        'Sair de 1 ou 2 trunfos perde 1,2 a 1,8 pontos em média. Sair com 4 ou mais trunfos ganha +0,9 pontos e +1,1 pontos percentuais de vitória.',
      watchOut:
        'Assim que souberes que já não há trunfos nos adversários, para de gastar trunfos e cobra as tuas cartas vencedoras.',
    },
    {
      id: 'rule_l2_escape',
      number: 3,
      title: 'Sair com trunfo dominante para não abrir naipes caros',
      shortLabel: 'Fugir de naipes só de honras',
      condition:
        'Vais sair, tens uma carta dominante fora de trunfo, o teu trunfo mais alto é o maior que falta e todos os teus naipes laterais só têm cartas acima da Dama.',
      recommendation:
        'Sai com esse trunfo dominante em vez de abrir um naipe perigoso de Rei, Valete ou Sete.',
      whyItWorks:
        'Evita entregar pontos quando não tens cartas de zero pontos nem Damas para sair em segurança. Ganhou +0,4 a +1,1 pontos percentuais em jogos completos.',
      watchOut:
        'Usa esta saída apenas quando o teu trunfo mais alto ganha garantidamente a vaza.',
    },
    {
      id: 'rule_singleton_void',
      number: 4,
      title: 'Sair cedo com carta seca baixa para criar uma falha',
      shortLabel: 'Sair cedo em carta seca baixa',
      condition:
        'Vais sair nas primeiras cinco vazas, tens pelo menos um trunfo e tens uma única carta de zero pontos num naipe lateral.',
      recommendation:
        'Sai com essa carta seca de zero pontos (desde que nenhum adversário tenha já falha nesse naipe) para poderes cortar esse naipe mais tarde.',
      whyItWorks:
        'Na vaza 1, uma carta seca baixa melhora a hipótese de vitória em 85% das mãos (+1,6 pontos e +2,4 pontos percentuais). Foi a melhoria isolada mais forte nos testes.',
      watchOut:
        'Criar uma falha vale muito menos se não tiveres trunfos. Se tiveres 4 ou mais trunfos, puxar trunfo tem prioridade.',
    },
    {
      id: 'rule_anti_naked_seven',
      number: 5,
      title: 'Nunca sair com um Sete desprotegido',
      shortLabel: 'Não sair de Sete desprotegido',
      condition:
        'Vais sair num naipe lateral e tens um Sete sem o Ás, enquanto o Ás desse naipe ainda não saiu.',
      recommendation:
        'Joga praticamente qualquer outra carta mais segura fora de trunfo em vez de arriscar 10 pontos contra um Ás em jogo.',
      whyItWorks:
        'Sair de Sete desprotegido é um dos erros mais caros da Sueca (-3,9 pontos e -6,9 pontos percentuais). Só compensa em menos de 4% das mãos.',
      watchOut:
        'Quando o Ás desse naipe já tiver saído, o teu Sete passa a mandar no naipe e já é seguro.',
    },
    {
      id: 'rule_smart_discard',
      number: 6,
      title: 'Proteger a guarda do Sete e limpar cartas secas ao baldar',
      shortLabel: 'Baldas inteligentes de zero pontos',
      condition:
        'Não podes assistir, não vais cortar com trunfo e tens duas ou mais cartas de zero pontos para baldar.',
      recommendation:
        'Nunca baldes a única carta baixa que protege um Sete sem Ás. Entre cartas seguras de zero pontos, balda uma carta seca se tiveres trunfos para abrir uma falha nova.',
      whyItWorks:
        'Confirmado em 6.000 mãos de teste contra a IA Neural (+0,14 pontos e +0,35 pontos percentuais) sem exigir contas difíceis.',
      watchOut:
        'Se o parceiro estiver a ganhar em segurança, dá pontos pela Regra 1 em vez de baldar uma carta de zero pontos.',
    },
    {
      id: 'rule_endgame_lock',
      number: 7,
      title: 'Limpar os últimos trunfos e cortar alto para fechar os 61',
      shortLabel: 'Controlo final de trunfos e fecho aos 61',
      condition:
        'Ou faltam apenas 1 ou 2 trunfos e tens o trunfo dominante mais um Ás ou Sete vencedor, ou cortar com um trunfo alto imbatível fecha logo os 61 pontos.',
      recommendation:
        'Na saída, tira os últimos 1 ou 2 trunfos com o teu trunfo dominante antes de cobrar os naipes laterais. Ao cortar, usa um trunfo alto imbatível se isso garantir os 61 pontos de imediato.',
      whyItWorks:
        'Confirmado em dois testes independentes de 3.000 mãos. Tirar os últimos trunfos soma +0,06 a +0,08 pontos contra a IA Neural e cortar alto para fechar 61 ganha +0,35 a +0,45 pontos percentuais.',
      watchOut:
        'Gastar um trunfo alto para fechar os 61 pode abdicar de alguns pontos extra de Capote, o que compensa para garantir a vitória na mão.',
    },
  ],
  wisdom: [
    {
      id: 'W1',
      number: 1,
      question: 'Sair logo com um Ás na primeira oportunidade',
      ptsDelta: '-0,3 pontos (-0,8 na vaza 1)',
      winDelta: '-0,9 pontos percentuais',
      verdictKey: 'refuted',
      verdictLabel: 'Mito',
      summary:
        'Jogar logo o Ás perde em média, sobretudo se um adversário já tiver falha nesse naipe (-4,4 pontos). Guardar o Ás apanha muitas vezes um Sete adversário.',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W2',
      number: 2,
      question: 'Puxar trunfo sempre que tens maioria de trunfos',
      ptsDelta: '+0,9 pontos com 4 ou mais',
      winDelta: '+1,1 pontos percentuais',
      verdictKey: 'refined',
      verdictLabel: 'Em parte',
      summary:
        'Sair de 1 ou 2 trunfos custa caro e 3 trunfos ficam a zero. Espera por ter 4 ou mais trunfos para puxar trunfo.',
      ruleId: 'rule_trump4',
    },
    {
      id: 'W3',
      number: 3,
      question: 'Nunca sair com um Sete quando o Ás ainda está em jogo',
      ptsDelta: '-3,9 pontos',
      winDelta: '-6,9 pontos percentuais',
      verdictKey: 'confirmed',
      verdictLabel: 'Verdade',
      summary:
        'Forte confirmação. Expor um Sete sem proteção perde quase 4 pontos em média e só ajuda em menos de 4% das mãos.',
      ruleId: 'rule_anti_naked_seven',
    },
    {
      id: 'W4',
      number: 4,
      question: 'Sair cedo em carta seca baixa para abrir falha',
      ptsDelta: '+0,8 pontos (+1,6 na vaza 1)',
      winDelta: '+1,3 pontos percentuais (+2,4 na vaza 1)',
      verdictKey: 'confirmed',
      verdictLabel: 'Verdade',
      summary:
        'Confirmado sempre que tens trunfos. Abrir com uma carta seca de zero pontos vence outras saídas baixas em 85% das primeiras vazas.',
      ruleId: 'rule_singleton_void',
    },
    {
      id: 'W5',
      number: 5,
      question: 'Sair para a falha conhecida do parceiro',
      ptsDelta: '+0,3 pontos',
      winDelta: '0,0 pontos percentuais',
      verdictKey: 'mixed',
      verdictLabel: 'Misto',
      summary:
        'Rende alguns décimos de ponto na fase final da mão, mas a taxa de vitória global mantém-se equilibrada.',
    },
    {
      id: 'W6',
      number: 6,
      question: 'Dar sempre a carta mais alta ao parceiro',
      ptsDelta: '+1,6 pontos (4.º) / -0,6 (Ás em 3.º)',
      winDelta: '+2,1 pontos percentuais (4.º)',
      verdictKey: 'conditional',
      verdictLabel: 'Depende',
      summary:
        'Verdade em quarto lugar. Em terceiro lugar, verifica se o quarto jogador pode bater ou cortar e evita dar Ases às cegas.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W7',
      number: 7,
      question: 'Guardar o trunfo quando há poucos pontos na mesa',
      ptsDelta: '-0,8 pontos (vaza sem pontos) / +1,6 (2 a 4 pontos)',
      winDelta: '-1,8 pontos percentuais (sem pontos) / +2,2 (2 a 4 pontos)',
      verdictKey: 'refined',
      verdictLabel: 'Em parte',
      summary:
        'A fronteira real é zero pontos, não abaixo de 5 pontos. Cortar mesmo 2 a 4 pontos já compensa em média, enquanto cortar vazas de zero pontos perde.',
    },
    {
      id: 'W8',
      number: 8,
      question: 'Ultrapassar o parceiro para segurar a vaza',
      ptsDelta: '+1,5 pontos (3.º lugar)',
      winDelta: '+1,7 pontos percentuais (3.º lugar)',
      verdictKey: 'conditional',
      verdictLabel: 'Depende',
      summary:
        'Útil em terceiro lugar para impedir que o quarto jogador roube a vaza. Desnecessário em quarto lugar quando já ninguém joga a seguir.',
      ruleId: 'rule_feed',
    },
    {
      id: 'W9',
      number: 9,
      question: 'Ganhar ao adversário ao assistir ao naipe',
      ptsDelta: '+2,4 pontos (+12,3 em vazas de 10+)',
      winDelta: '+3,6 pontos percentuais',
      verdictKey: 'confirmed',
      verdictLabel: 'Verdade',
      summary:
        'Ganhar a vaza pela carta mais barata compensa claramente no geral, embora o ganho diminua se um adversário atrás já tiver falha no naipe.',
    },
    {
      id: 'W10',
      number: 10,
      question: 'Jogar para pontos é igual a jogar para ganhar',
      ptsDelta: 'Diverge em 33% das jogadas da vaza 7',
      winDelta: 'Custa 0,5 pontos percentuais por jogada tardia',
      verdictKey: 'diverges',
      verdictLabel: 'Compromisso',
      summary:
        'No início, procurar pontos funciona bem. Depois da vaza 5, garantir os 61 pontos em segurança pede muitas vezes uma carta diferente.',
    },
  ],
  pareto: [
    {
      rules: 0,
      ptsRegret: 0.63,
      winRegretPp: 1.19,
      sharePct: 0,
      focus: 'jogar sempre a mesma escolha fixa',
    },
    {
      rules: 2,
      ptsRegret: 0.63,
      winRegretPp: 1.14,
      sharePct: 19,
      focus: 'quando puxar trunfo',
    },
    {
      rules: 4,
      ptsRegret: 0.61,
      winRegretPp: 1.07,
      sharePct: 41,
      focus: 'puxar trunfo e cortar vazas de zero pontos',
    },
    {
      rules: 8,
      ptsRegret: 0.58,
      winRegretPp: 1.01,
      sharePct: 63,
      focus: 'carregar o parceiro, puxar trunfo e cortar sem pontos',
    },
    {
      rules: 16,
      ptsRegret: 0.54,
      winRegretPp: 0.93,
      sharePct: 88,
      focus: 'carregar, saídas de Ás e trunfo, cortes e ultrapassar em 3.º',
    },
    {
      rules: 31,
      ptsRegret: 0.53,
      winRegretPp: 0.9,
      sharePct: 100,
      focus: 'exceções finas de pontuação e contagem de trunfos',
    },
  ],
  matchups: [
    {
      label: 'Bot do manual vs Bot clássico',
      pts: '+2,6 pontos por mão',
      winMargin: '+8,2 pontos percentuais',
      tone: 'positive',
    },
    {
      label: 'Juntar Regras 2, 4 e 6 além de carregar o parceiro',
      pts: '+0,7 pontos por mão',
      winMargin: '+2,0 pontos percentuais',
      tone: 'positive',
    },
    {
      label: 'IA Neural vs Bot do manual',
      pts: '+3,2 pontos por mão',
      winMargin: '+14,5 pontos percentuais',
      tone: 'positive',
    },
    {
      label: 'Substituir todas as saídas por regras cruas da IA (teste falhado)',
      pts: '-1,5 pontos por mão',
      winMargin: '-5,4 pontos percentuais',
      tone: 'negative',
    },
  ],
  dilemmas: {
    lead_four_trumps: {
      id: 'lead_four_trumps',
      badge: '4 ou mais trunfos na saída',
      cue: 'Tens quatro ou mais trunfos e os adversários ainda podem ter trunfos.',
      ruleId: 'rule_trump4',
      wisdomId: 'W2',
    },
    lead_singleton_void: {
      id: 'lead_singleton_void',
      badge: 'Oportunidade de abrir falha',
      cue: 'Vaza inicial com trunfos na mão e uma carta seca baixa disponível.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W4',
    },
    lead_naked_seven: {
      id: 'lead_naked_seven',
      badge: 'Aviso de Sete desprotegido',
      cue: 'Tens um Sete num naipe lateral enquanto o Ás ainda está em jogo.',
      ruleId: 'rule_anti_naked_seven',
      wisdomId: 'W3',
    },
    lead_honor_escape: {
      id: 'lead_honor_escape',
      badge: 'Fuga de naipes caros',
      cue: 'Todos os teus naipes laterais só têm cartas caras e tens o trunfo dominante.',
      ruleId: 'rule_l2_escape',
      wisdomId: 'W2',
    },
    lead_ace_choice: {
      id: 'lead_ace_choice',
      badge: 'Sair de Ás ou guardar',
      cue: 'Podes cobrar um Ás agora ou abrir outro naipe primeiro.',
      ruleId: 'rule_singleton_void',
      wisdomId: 'W1',
    },
    feed_partner_4th: {
      id: 'feed_partner_4th',
      badge: 'Parceiro a ganhar em 4.º',
      cue: 'O parceiro já ganhou a vaza e ninguém joga depois de ti.',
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
      cue: 'Não tens o naipe puxado contra um adversário numa vaza de zero pontos.',
      ruleId: 'rule_smart_discard',
      wisdomId: 'W7',
    },
    trump_vs_discard_points: {
      id: 'trump_vs_discard_points',
      badge: 'Cortar para ganhar pontos',
      cue: 'Não tens o naipe puxado enquanto um adversário leva pontos.',
      ruleId: 'rule_smart_discard',
      wisdomId: 'W7',
    },
    overtake_partner_3rd: {
      id: 'overtake_partner_3rd',
      badge: 'Ultrapassar parceiro em 3.º',
      cue: 'Estás a assistir enquanto o parceiro ganha, com o quarto jogador atrás.',
      ruleId: 'rule_feed',
      wisdomId: 'W8',
    },
    beat_opponent_void_risk: {
      id: 'beat_opponent_void_risk',
      badge: 'Adversário atrás sem naipe',
      cue: 'Um adversário que ainda vai jogar já mostrou não ter este naipe.',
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
    case 'smart_discard':
      return 'rule_smart_discard';
    case 'pull_last_trumps':
    case 'clinch_61_ruff':
      return 'rule_endgame_lock';
    case 'feed_partner':
    case 'safe_3rd_follow_feed':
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
        return 'Única carta legal';
      case 'trump_4_plus':
      case 'l1_trumps':
        return 'Regra 2 (Puxar trunfo)';
      case 'singleton_void':
        return 'Regra 4 (Carta seca baixa)';
      case 'anti_naked_seven':
        return 'Regra 5 (Evitar Sete desprotegido)';
      case 'l2_escape':
        return 'Regra 3 (Fugir de naipes caros)';
      case 'smart_discard':
        return 'Regra 6 (Balda inteligente)';
      case 'pull_last_trumps':
        return 'Regra 7 (Limpar últimos trunfos)';
      case 'clinch_61_ruff':
        return 'Regra 7 (Cortar alto para fechar 61)';
      case 'feed_partner':
      case 'safe_3rd_follow_feed':
        return 'Regra 1 (Carregar o parceiro)';
      default:
        return 'Sem regra específica';
    }
  }
  switch (primaryRule) {
    case 'forced':
      return 'Only legal card';
    case 'trump_4_plus':
    case 'l1_trumps':
      return 'Rule 2 (Lead trumps)';
    case 'singleton_void':
      return 'Rule 4 (Early low singleton)';
    case 'anti_naked_seven':
      return 'Rule 5 (Avoid naked Seven)';
    case 'l2_escape':
      return 'Rule 3 (Escape honor suits)';
    case 'smart_discard':
      return 'Rule 6 (Smart discard)';
    case 'pull_last_trumps':
      return 'Rule 7 (Pull last trumps)';
    case 'clinch_61_ruff':
      return 'Rule 7 (Cut high to lock 61)';
    case 'feed_partner':
    case 'safe_3rd_follow_feed':
      return 'Rule 1 (Feed partner safely)';
    default:
      return 'No specific rule';
  }
}
