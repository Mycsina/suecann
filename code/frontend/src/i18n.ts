export type Locale = 'en' | 'pt';

const STORAGE_KEY = 'sueca-lab-locale';

export function getInitialLocale(): Locale {
  if (typeof window === 'undefined') return 'en';
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'pt') return saved;
  } catch {
    // Ignore storage access errors.
  }
  const browserLang = (navigator.language || 'en').toLowerCase();
  return browserLang.startsWith('pt') ? 'pt' : 'en';
}

export function saveLocale(locale: Locale): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, locale);
  } catch {
    // Ignore storage access errors.
  }
}

export interface UiCopy {
  brandTitle: string;
  brandSubtitle: string;
  bootFailed: string;
  bootLoading: string;
  us: string;
  them: string;
  pointsLeft: (n: number) => string;
  pointsToWinTitle: string;
  trump: string;
  trumpTitle: (suitName: string) => string;
  trick: string;
  trickTitle: string;
  match: string;
  matchTitle: string;
  tableButton: string;
  newMatchButton: string;
  tabs: {
    play: string;
    coach: string;
    handbook: string;
    research: string;
  };
  seats: {
    you: string;
    leftOpp: string;
    partner: string;
    rightOpp: string;
    leftOppShort: string;
    rightOppShort: string;
  };
  cardAria: (rankName: string, suitName: string, isTrump: boolean, points: number, playable: boolean) => string;
  cardsRemaining: (n: number) => string;
  zeroCards: string;
  hintTags: {
    both: string;
    neural: string;
    handbook: string;
  };
  table: {
    ariaLabel: string;
    yourHandAria: string;
    voidTitle: string;
    trickLabel: (n: number) => string;
    pointsOnTable: (n: number) => string;
    seatWonPoints: (seat: string, pts: number) => string;
    dealComplete: string;
    followSuitTurn: (symbol: string, suitName: string) => string;
    leadTurn: string;
    seatThinking: (seat: string) => string;
    hideLastTrick: string;
    lastTrick: string;
    lastTrickAria: string;
    wonBy: (seat: string, pts: number) => string;
    closeLastTrick: string;
    hintsOn: string;
    hintsOff: string;
    reviewMove: string;
    forcedHint: (card: string) => string;
    bothHint: (card: string) => string;
    splitHint: (neuralCard: string, handbookCard: string) => string;
    aiOnlyHint: (neuralCard: string) => string;
    handbookHint: (card: string) => string;
    inspectEarlyAiTitle: string;
    openEvidenceHint: (cue: string) => string;
  };
  coach: {
    winProbabilityHeading: string;
    statusReady: string;
    statusLoading: string;
    statusFallback: string;
    winLabel: string;
    tieLabel: string;
    lossLabel: string;
    estimatedPoints: string;
    pulseAria: string;
    pulseFootnote: (trickNumber: number) => string;
    pulseFallbackEmpty: string;
    pulseWaitingEmpty: string;
    moveReviewHeading: string;
    prevMoveAria: string;
    nextMoveAria: string;
    trickCounter: (trick: number, idx: number, total: number) => string;
    forcedMove: string;
    ruleOnlyMode: string;
    bestMovePoints: string;
    bestMoveWin: string;
    pointsGap: (pts: string) => string;
    winGap: (pp: string) => string;
    youPlayed: string;
    handbookChoice: string;
    neuralChoice: string;
    earlyGameDetail: (playedPts: string, bestPts: string) => string;
    lateGameDetail: (playedPct: string, bestPct: string) => string;
    noRuleAppliesNote: string;
    disagreeHeading: string;
    disagreeBody: (ruleLabel: string, hbCard: string, nnCard: string) => string;
    seeEvidence: string;
    reviewEmpty: string;
    radarHeading: string;
    radarCardsCount: (n: number) => string;
    radarPublicLabel: string;
    show: string;
    hide: string;
    radarFootnote: string;
    radarCardCol: string;
    radarEmpty: string;
  };
  playLog: {
    title: string;
    saveDeals: string;
    shareDeals: string;
    privacy: string;
    sharingStatus: { shared: string; failed: string; rejected: string };
    storageNotice: { saveFailed: string; clearFailed: string };
    dealsLogged: string;
    neuralPartner: string;
    neuralPartnerWinRate: string;
    averagePoints: string;
    matchedNeural: string;
    mostSkippedRule: string;
    unavailable: string;
    empty: string;
    exportLog: string;
    clearLog: string;
    exported: string;
  };
  handbook: {
    rulesHeading: string;
    rulesChip: string;
    rulesSubtitle: string;
    whenApplies: string;
    action: string;
    whyItWorks: string;
    watchOut: string;
    wisdomHeading: string;
    wisdomSubtitle: string;
    filterAll: string;
    pointsLabel: string;
    winLabel: string;
    paretoHeading: string;
    paretoSubtitle: string;
    paretoObjectiveAria: string;
    paretoSvgAria: string;
    earlyAndLate: string;
    winOnly: string;
    rulesAxis: string;
    costAxisWin: string;
    costAxisPoints: string;
    paretoPointSummary: (rules: number, sharePct: string) => string;
    paretoMetricWin: (winPp: string) => string;
    paretoMetricPoints: (pts: string) => string;
    paretoFocus: (focus: string) => string;
    resultsHeading: string;
    resultsChip: string;
    resultsSubtitle: string;
    winMarginLabel: string;
    pointsPerDealLabel: string;
    policyGapFootnote: string;
    extraToolsHeading: string;
    extraToolsSubtitle: string;
    inspectorOn: string;
    inspectorOff: string;
  };
  debrief: {
    ariaLabel: string;
    matchVictory: string;
    matchComplete: string;
    dealDebrief: string;
    bandeiraUs: string;
    capoteUs: string;
    dealWon: string;
    bandeiraThem: string;
    capoteThem: string;
    dealLost: string;
    draw: string;
    youAndPartner: string;
    opponents: string;
    cardPoints: string;
    totalDeckPoints: string;
    neuralAgreement: string;
    rulesSeenStat: string;
    freeChoices: string;
    triggeredThisHand: string;
    notAvailable: string;
    biggestGapsHeading: string;
    trickMoveLine: (trick: number, seat: string, card: string) => string;
    aiPreferredLine: (nnCard: string) => string;
    aiAndRuleLine: (nnCard: string, hbCard: string) => string;
    cleanHandBanner: string;
    rulesSeenHeading: string;
    dealNumberLabel: string;
    copyNumber: string;
    copied: string;
    replayDeal: string;
    nextDeal: string;
    newMatch: string;
  };
  settings: {
    ariaLabel: string;
    heading: string;
    subtitle: string;
    closeAria: string;
    presets: {
      allNeural: string;
      allHandbook: string;
      handbookPartner: string;
      earlyAi: string;
    };
    seatRoles: {
      partner: string;
      leftOpp: string;
      rightOpp: string;
    };
    neuralLoadingNotice: string;
    neuralFallbackNotice: string;
    botSpeed: string;
    speedFast: string;
    speedNormal: string;
    speedRelaxed: string;
    dealNumberOptional: string;
    randomDealPlaceholder: string;
    cancel: string;
    apply: string;
  };
  inspector: {
    title: (playerName: string) => string;
    closeAria: string;
    leadBrain: string;
    followBrain: string;
    positiveSign: string;
    negativeSign: string;
    disabledConn: string;
    activeNode: string;
    idleNode: string;
    outputDescriptions: string[];
  };
}

export const COPY: Record<Locale, UiCopy> = {
  en: {
    brandTitle: 'Sueca Lab',
    brandSubtitle: 'Play and strategy guide',
    bootFailed: 'Sueca Lab failed to start',
    bootLoading: 'Shuffling the deck and loading the AI player...',
    us: 'Us',
    them: 'Them',
    pointsLeft: (n) => `${n} points left`,
    pointsToWinTitle: '61 points win the deal',
    trump: 'Trump',
    trumpTitle: (suitName) => `Trump suit is ${suitName}`,
    trick: 'Trick',
    trickTitle: 'Current trick out of 10',
    match: 'Match',
    matchTitle: 'Game points in this match, first to 4 wins',
    tableButton: 'Table',
    newMatchButton: 'New match',
    tabs: {
      play: 'Play',
      coach: 'Coach',
      handbook: 'Handbook',
      research: 'Data',
    },
    seats: {
      you: 'You',
      leftOpp: 'Left opponent',
      partner: 'Partner',
      rightOpp: 'Right opponent',
      leftOppShort: 'Left',
      rightOppShort: 'Right',
    },
    cardAria: (rankName, suitName, isTrump, points, playable) =>
      `${rankName} of ${suitName}${isTrump ? ', trump' : ''}${
        points > 0 ? `, ${points} points` : ''
      }${!playable ? ', not legal to play' : ''}`,
    cardsRemaining: (n) => `${n} cards remaining`,
    zeroCards: '0 cards',
    hintTags: {
      both: 'AI + Rule',
      neural: 'AI',
      handbook: 'Rule',
    },
    table: {
      ariaLabel: 'Sueca card table',
      yourHandAria: 'Your hand',
      voidTitle: 'Suits this player has run out of',
      trickLabel: (n) => `Trick ${n}`,
      pointsOnTable: (n) => `${n} points on the table`,
      seatWonPoints: (seat, pts) => `${seat} won ${pts} points`,
      dealComplete: 'Deal complete',
      followSuitTurn: (symbol, suitName) => `Your turn. Follow ${symbol} ${suitName}.`,
      leadTurn: 'Your turn. Lead any card.',
      seatThinking: (seat) => `${seat} is thinking...`,
      hideLastTrick: 'Hide last trick',
      lastTrick: 'Last trick',
      lastTrickAria: 'Previous trick',
      wonBy: (seat, pts) => `${seat} won ${pts} points`,
      closeLastTrick: 'Close previous trick',
      hintsOn: 'Hints on',
      hintsOff: 'Hints off',
      reviewMove: 'Review move',
      forcedHint: (card) => `Only one legal card (${card}).`,
      bothHint: (card) => `Both the AI and the handbook rule pick ${card}.`,
      splitHint: (neuralCard, handbookCard) =>
        `The AI prefers ${neuralCard}. The handbook rule suggests ${handbookCard}.`,
      aiOnlyHint: (neuralCard) => `The AI recommends ${neuralCard}.`,
      handbookHint: (card) => `The handbook rule suggests ${card}.`,
      inspectEarlyAiTitle: 'Inspect the archived early AI network',
      openEvidenceHint: (cue) => `${cue} Click to read the rule.`,
    },
    coach: {
      winProbabilityHeading: 'Win chance',
      statusReady: 'AI active',
      statusLoading: 'Loading AI',
      statusFallback: 'Rules only',
      winLabel: 'Win',
      tieLabel: 'Tie',
      lossLabel: 'Loss',
      estimatedPoints: 'Expected points',
      pulseAria: 'Estimated win, tie, and loss chances',
      pulseFootnote: (trickNumber) =>
        `Updated on your turn in trick ${trickNumber}. Uses only your cards and played tricks.`,
      pulseFallbackEmpty:
        'The neural AI could not load, so the table is using the rule-based bot.',
      pulseWaitingEmpty: 'Play your first card to see your win chance and expected points.',
      moveReviewHeading: 'Move review',
      prevMoveAria: 'Previous move',
      nextMoveAria: 'Next move',
      trickCounter: (trick, idx, total) => `Trick ${trick} (${idx}/${total})`,
      forcedMove: 'Only legal card',
      ruleOnlyMode: 'Rules only',
      bestMovePoints: 'Best move',
      bestMoveWin: 'Best move',
      pointsGap: (pts) => `-${pts} expected points`,
      winGap: (pp) => `-${pp} percentage points`,
      youPlayed: 'You played',
      handbookChoice: 'Handbook rule',
      neuralChoice: 'Neural AI',
      earlyGameDetail: (playedPts, bestPts) =>
        `In tricks 1 to 5, the AI aims for points (${playedPts} against ${bestPts} expected points).`,
      lateGameDetail: (playedPct, bestPct) =>
        `From trick 6 onward, the AI aims to win the deal (${playedPct}% against ${bestPct}%).`,
      noRuleAppliesNote:
        'No simple handbook rule covers this spot. The AI decides by counting played cards and trumps.',
      disagreeHeading: 'Why the AI and the rule disagree',
      disagreeBody: (ruleLabel, hbCard, nnCard) =>
        `${ruleLabel} suggests ${hbCard}. The Neural AI picks ${nnCard} because it tracks every played card and estimates where the missing honors sit.`,
      seeEvidence: 'Read this rule in the handbook',
      reviewEmpty:
        'After you play a card, the coach compares your choice with the Neural AI and any matching handbook rule.',
      radarHeading: 'Where are the missing high cards',
      radarCardsCount: (n) => `${n} cards left`,
      radarPublicLabel: 'Estimates',
      show: 'Show',
      hide: 'Hide',
      radarFootnote:
        'AI estimates for unseen trumps, Aces, and Sevens based only on what has been played.',
      radarCardCol: 'Card',
      radarEmpty: 'Wait for your turn with the Neural AI active to view card estimates.',
    },
    playLog: {
      title: 'Your play log',
      saveDeals: 'Save deals in this browser',
      shareDeals: 'Share completed deals anonymously with Sueca Lab',
      privacy: 'Your play log keeps up to 2,000 deals in this browser. If you turn on sharing, Sueca Lab receives the deal number, moves and scores for completed deals, with no personal data. Clearing your play log does not delete deals you already shared.',
      sharingStatus: {
        shared: 'Latest deal shared.',
        failed: 'The latest deal could not be shared.',
        rejected: 'Sueca Lab did not accept the latest deal.',
      },
      storageNotice: {
        saveFailed: 'Recent deals could not be saved in this browser.',
        clearFailed: 'Your play log could not be cleared from this browser.',
      },
      dealsLogged: 'Deals logged',
      neuralPartner: 'With Neural AI partner',
      neuralPartnerWinRate: 'Win rate with Neural AI partner',
      averagePoints: 'Average points for your team',
      matchedNeural: 'Matched Neural AI',
      mostSkippedRule: 'Rule you skipped most often',
      unavailable: 'No data',
      empty: 'No completed deals saved yet.',
      exportLog: 'Download play log',
      clearLog: 'Clear log',
      exported: 'Exported',
    },
    handbook: {
      rulesHeading: 'Seven rules worth remembering',
      rulesChip: 'Tested',
      rulesSubtitle:
        'Seven simple rules that improved win rate in thousands of test deals. They help humans play much cleaner Sueca, though full card counting still beats static rules.',
      whenApplies: 'When it applies',
      action: 'What to play',
      whyItWorks: 'What testing showed',
      watchOut: 'Watch out',
      wisdomHeading: 'Ten common Sueca habits tested',
      wisdomSubtitle:
        'We tested ten classic Sueca sayings across 6,000 deals with strong players to see which ones hold up.',
      filterAll: 'All 10',
      pointsLabel: 'Points',
      winLabel: 'Win chance',
      paretoHeading: 'How many rules do you need',
      paretoSubtitle:
        'Average mistake cost per decision as you add more rules. Most of the value comes from the first 8 to 16 simple checks.',
      paretoObjectiveAria: 'Chart metric',
      paretoSvgAria: 'Chart showing average mistake cost versus number of rules',
      earlyAndLate: 'Points lost',
      winOnly: 'Win chance lost',
      rulesAxis: 'Rules',
      costAxisWin: 'Win chance lost (percentage points)',
      costAxisPoints: 'Points lost per decision',
      paretoPointSummary: (rules, sharePct) => `${rules} rules (${sharePct}% of full rule gain)`,
      paretoMetricWin: (winPp) => `${winPp} percentage points lost per move`,
      paretoMetricPoints: (pts) => `${pts} points lost per move`,
      paretoFocus: (focus) => `Main focus covers ${focus}.`,
      resultsHeading: 'How strong are the bots',
      resultsChip: '3,000 deals',
      resultsSubtitle:
        'Each result below comes from 3,000 paired test deals. Every hand was played twice with swapped seats to cancel deal luck.',
      winMarginLabel: 'Win advantage',
      pointsPerDealLabel: 'Points per deal',
      policyGapFootnote:
        'Even with all seven rules, a rule-based player still trails the Neural AI by about 14 percentage points. Tracking played cards, trumps, and partner clues across all ten tricks makes a large difference.',
      extraToolsHeading: 'Archived early AI inspector',
      extraToolsSubtitle:
        'Optionally view the older neuroevolution network when Early AI bots are seated. Kept off by default so live hands never leak hidden cards.',
      inspectorOn: 'Hide early AI inspector',
      inspectorOff: 'Allow early AI inspector',
    },
    debrief: {
      ariaLabel: 'Deal summary',
      matchVictory: 'Match won',
      matchComplete: 'Match over',
      dealDebrief: 'Deal summary',
      bandeiraUs: 'Bandeira (+4 game points)',
      capoteUs: 'Capote (+2 game points)',
      dealWon: 'Deal won (+1 game point)',
      bandeiraThem: 'Opponents Bandeira (+4 game points)',
      capoteThem: 'Opponents Capote (+2 game points)',
      dealLost: 'Deal lost (+1 game point for opponents)',
      draw: 'Draw (60 points each)',
      youAndPartner: 'You and partner',
      opponents: 'Opponents',
      cardPoints: 'card points',
      totalDeckPoints: '120 total',
      neuralAgreement: 'Matched Neural AI',
      rulesSeenStat: 'Handbook rules triggered',
      freeChoices: 'choices with 2 or more cards',
      triggeredThisHand: 'in this deal',
      notAvailable: 'Not available',
      biggestGapsHeading: 'Two biggest mistakes',
      trickMoveLine: (trick, seat, card) => `Trick ${trick}. ${seat} played ${card}.`,
      aiPreferredLine: (nnCard) => `Neural AI preferred ${nnCard}.`,
      aiAndRuleLine: (nnCard, hbCard) => `Neural AI preferred ${nnCard}. Handbook rule suggested ${hbCard}.`,
      cleanHandBanner: 'Clean deal. Every move matched the Neural AI closely.',
      rulesSeenHeading: 'Handbook rules in this deal',
      dealNumberLabel: 'Deal number',
      copyNumber: 'Copy number',
      copied: 'Copied',
      replayDeal: 'Replay deal',
      nextDeal: 'Next deal',
      newMatch: 'New match',
    },
    settings: {
      ariaLabel: 'Table setup',
      heading: 'Table setup',
      subtitle: 'Selected bots stay fixed for the full deal.',
      closeAria: 'Close table setup',
      presets: {
        allNeural: 'All Neural AI',
        allHandbook: 'All Handbook bots',
        handbookPartner: 'Handbook partner vs AI',
        earlyAi: 'Archived early AI',
      },
      seatRoles: {
        partner: 'Top seat (your partner)',
        leftOpp: 'Left seat (opponent)',
        rightOpp: 'Right seat (opponent)',
      },
      neuralLoadingNotice:
        'The Neural AI is still loading. Until it finishes, seats use the Handbook bot.',
      neuralFallbackNotice:
        'The Neural AI could not load. Those seats will play using the Handbook bot.',
      botSpeed: 'Play speed',
      speedFast: 'Fast (0.3 seconds)',
      speedNormal: 'Normal (0.6 seconds)',
      speedRelaxed: 'Slow (1.0 second)',
      dealNumberOptional: 'Deal number (optional)',
      randomDealPlaceholder: 'Random deal',
      cancel: 'Cancel',
      apply: 'Apply and deal',
    },
    inspector: {
      title: (playerName) => `Early AI network (${playerName})`,
      closeAria: 'Close network inspector',
      leadBrain: 'Lead',
      followBrain: 'Follow',
      positiveSign: '+1 weight (solid)',
      negativeSign: '-1 weight (dashed)',
      disabledConn: 'off',
      activeNode: 'active',
      idleNode: 'idle',
      outputDescriptions: [
        'RANK prefers higher cards when positive.',
        'POINTS prefers point cards when positive.',
        'TRUMP prefers playing a trump over saving it.',
        'WINS prefers winning the trick over ducking.',
        'CAPTURES values taking points in the current trick.',
        'VOID prefers clearing the last card of a suit.',
      ],
    },
  },
  pt: {
    brandTitle: 'Sueca Lab',
    brandSubtitle: 'Jogo e guia de estratégia',
    bootFailed: 'O Sueca Lab não conseguiu iniciar',
    bootLoading: 'A baralhar as cartas e a carregar a IA...',
    us: 'Nós',
    them: 'Eles',
    pointsLeft: (n) => `${n} pontos por jogar`,
    pointsToWinTitle: '61 pontos ganham a mão',
    trump: 'Trunfo',
    trumpTitle: (suitName) => `O trunfo é ${suitName}`,
    trick: 'Vaza',
    trickTitle: 'Vaza atual em 10',
    match: 'Partida',
    matchTitle: 'Pontos de jogo na partida, ganha quem chegar a 4',
    tableButton: 'Mesa',
    newMatchButton: 'Nova partida',
    tabs: {
      play: 'Jogar',
      coach: 'Treinador',
      handbook: 'Manual',
      research: 'Dados',
    },
    seats: {
      you: 'Eu',
      leftOpp: 'Adversário esquerdo',
      partner: 'Parceiro',
      rightOpp: 'Adversário direito',
      leftOppShort: 'Esq.',
      rightOppShort: 'Dir.',
    },
    cardAria: (rankName, suitName, isTrump, points, playable) =>
      `${rankName} de ${suitName}${isTrump ? ', trunfo' : ''}${
        points > 0 ? `, ${points} pontos` : ''
      }${!playable ? ', não podes jogar esta carta' : ''}`,
    cardsRemaining: (n) => `${n} cartas na mão`,
    zeroCards: '0 cartas',
    hintTags: {
      both: 'IA + Regra',
      neural: 'IA',
      handbook: 'Regra',
    },
    table: {
      ariaLabel: 'Mesa de Sueca',
      yourHandAria: 'A tua mão',
      voidTitle: 'Naipes que este jogador já não tem',
      trickLabel: (n) => `Vaza ${n}`,
      pointsOnTable: (n) => `${n} pontos na mesa`,
      seatWonPoints: (seat, pts) => `${seat} ganhou ${pts} pontos`,
      dealComplete: 'Mão terminada',
      followSuitTurn: (symbol, suitName) => `A tua vez. Assiste a ${symbol} ${suitName}.`,
      leadTurn: 'A tua vez. Sai com qualquer carta.',
      seatThinking: (seat) => `${seat} está a jogar...`,
      hideLastTrick: 'Ocultar vaza anterior',
      lastTrick: 'Vaza anterior',
      lastTrickAria: 'Vaza anterior',
      wonBy: (seat, pts) => `${seat} ganhou ${pts} pontos`,
      closeLastTrick: 'Fechar vaza anterior',
      hintsOn: 'Dicas ligadas',
      hintsOff: 'Dicas desligadas',
      reviewMove: 'Rever jogada',
      forcedHint: (card) => `Só tens uma carta legal (${card}).`,
      bothHint: (card) => `Tanto a IA como a regra do manual escolhem ${card}.`,
      splitHint: (neuralCard, handbookCard) =>
        `A IA prefere ${neuralCard}. A regra do manual sugere ${handbookCard}.`,
      aiOnlyHint: (neuralCard) => `A IA recomenda ${neuralCard}.`,
      handbookHint: (card) => `A regra do manual sugere ${card}.`,
      inspectEarlyAiTitle: 'Ver a rede da IA inicial arquivada',
      openEvidenceHint: (cue) => `${cue} Clica para ler a regra.`,
    },
    coach: {
      winProbabilityHeading: 'Hipótese de vitória',
      statusReady: 'IA ativa',
      statusLoading: 'A carregar IA',
      statusFallback: 'Só regras',
      winLabel: 'Vitória',
      tieLabel: 'Empate',
      lossLabel: 'Derrota',
      estimatedPoints: 'Pontos esperados',
      pulseAria: 'Hipóteses estimadas de vitória, empate e derrota',
      pulseFootnote: (trickNumber) =>
        `Atualizado na tua vez na vaza ${trickNumber}. Usa apenas a tua mão e as vazas já jogadas.`,
      pulseFallbackEmpty:
        'A IA neural não carregou. A mesa está a jogar com o bot de regras.',
      pulseWaitingEmpty: 'Joga a tua primeira carta para ver a hipótese de vitória e os pontos esperados.',
      moveReviewHeading: 'Análise da jogada',
      prevMoveAria: 'Jogada anterior',
      nextMoveAria: 'Jogada seguinte',
      trickCounter: (trick, idx, total) => `Vaza ${trick} (${idx}/${total})`,
      forcedMove: 'Única carta legal',
      ruleOnlyMode: 'Só regras',
      bestMovePoints: 'Melhor jogada',
      bestMoveWin: 'Melhor jogada',
      pointsGap: (pts) => `-${pts} pontos esperados`,
      winGap: (pp) => `-${pp} pontos percentuais`,
      youPlayed: 'Jogaste',
      handbookChoice: 'Regra do manual',
      neuralChoice: 'IA Neural',
      earlyGameDetail: (playedPts, bestPts) =>
        `Nas vazas 1 a 5, a IA tenta maximizar pontos (${playedPts} contra ${bestPts} pontos esperados).`,
      lateGameDetail: (playedPct, bestPct) =>
        `A partir da vaza 6, a IA foca-se em ganhar a mão (${playedPct}% contra ${bestPct}%).`,
      noRuleAppliesNote:
        'Nenhuma regra simples do manual cobre esta jogada. A IA decide contando as cartas e os trunfos que já saíram.',
      disagreeHeading: 'Porque a IA e a regra discordam',
      disagreeBody: (ruleLabel, hbCard, nnCard) =>
        `${ruleLabel} sugere ${hbCard}. A IA Neural prefere ${nnCard} porque acompanha todas as cartas jogadas e estima onde estão as cartas altas que faltam.`,
      seeEvidence: 'Ler esta regra no manual',
      reviewEmpty:
        'Depois de cada carta que jogares, o treinador compara a tua escolha com a IA Neural e com as regras do manual.',
      radarHeading: 'Onde estão as cartas altas que faltam',
      radarCardsCount: (n) => `Faltam ${n} cartas`,
      radarPublicLabel: 'Estimativas',
      show: 'Mostrar',
      hide: 'Ocultar',
      radarFootnote:
        'Estimativa da IA sobre quem tem os trunfos, Ases e Setes ainda por sair, apenas com o que já foi jogado.',
      radarCardCol: 'Carta',
      radarEmpty: 'Espera pela tua vez com a IA Neural ativa para ver as estimativas.',
    },
    playLog: {
      title: 'O teu registo de jogo',
      saveDeals: 'Guardar mãos neste navegador',
      shareDeals: 'Partilhar mãos concluídas de forma anónima com o Sueca Lab',
      privacy: 'O teu registo guarda até 2000 mãos neste navegador. Se ativares a partilha, o Sueca Lab recebe o número de cada mão concluída, as jogadas e as pontuações, sem dados pessoais. Limpar o teu registo não apaga as mãos que já partilhaste.',
      sharingStatus: {
        shared: 'Última mão partilhada.',
        failed: 'Não foi possível partilhar a última mão.',
        rejected: 'O Sueca Lab não aceitou a última mão.',
      },
      storageNotice: {
        saveFailed: 'Não foi possível guardar as mãos recentes neste navegador.',
        clearFailed: 'Não foi possível limpar o teu registo neste navegador.',
      },
      dealsLogged: 'Mãos registadas',
      neuralPartner: 'Mãos com a IA Neural como parceira',
      neuralPartnerWinRate: 'Taxa de vitórias com a IA Neural como parceira',
      averagePoints: 'Média de pontos da tua equipa',
      matchedNeural: 'Jogadas iguais às da IA Neural',
      mostSkippedRule: 'Regra que menos seguiste',
      unavailable: 'Sem dados',
      empty: 'Ainda não há mãos concluídas no registo.',
      exportLog: 'Descarregar registo',
      clearLog: 'Limpar registo',
      exported: 'Exportado',
    },
    handbook: {
      rulesHeading: 'Sete regras que vale a pena lembrar',
      rulesChip: 'Testado',
      rulesSubtitle:
        'Sete regras simples que melhoram os resultados em milhares de mãos testadas. Ajudam a jogar Sueca de forma muito mais limpa, mas contar cartas continua a bater regras fixas.',
      whenApplies: 'Quando se aplica',
      action: 'O que jogar',
      whyItWorks: 'O que os testes mostraram',
      watchOut: 'Atenção',
      wisdomHeading: 'Dez conselhos comuns de Sueca postos à prova',
      wisdomSubtitle:
        'Testámos dez ideias clássicas da Sueca em 6.000 mãos contra jogadores fortes para ver quais funcionam mesmo.',
      filterAll: 'Todos os 10',
      pointsLabel: 'Pontos',
      winLabel: 'Vitória',
      paretoHeading: 'De quantas regras precisas',
      paretoSubtitle:
        'Custo médio de erro por jogada à medida que adicionas regras. Quase todo o ganho vem das primeiras 8 a 16 decisões simples.',
      paretoObjectiveAria: 'Métrica do gráfico',
      paretoSvgAria: 'Gráfico do custo médio de erro por número de regras',
      earlyAndLate: 'Pontos perdidos',
      winOnly: 'Vitória perdida',
      rulesAxis: 'Regras',
      costAxisWin: 'Vitória perdida (pontos percentuais)',
      costAxisPoints: 'Pontos perdidos por jogada',
      paretoPointSummary: (rules, sharePct) => `${rules} regras (${sharePct}% do ganho total)`,
      paretoMetricWin: (winPp) => `${winPp} pontos percentuais perdidos por jogada`,
      paretoMetricPoints: (pts) => `${pts} pontos perdidos por jogada`,
      paretoFocus: (focus) => `Foco principal em ${focus}.`,
      resultsHeading: 'Força real de cada jogador',
      resultsChip: '3.000 mãos',
      resultsSubtitle:
        'Cada resultado vem de 3.000 mãos emparelhadas. Cada distribuição foi jogada duas vezes com lugares trocados para anular a sorte do baralho.',
      winMarginLabel: 'Vantagem de vitória',
      pointsPerDealLabel: 'Pontos por mão',
      policyGapFootnote:
        'Mesmo com as sete regras, um jogador de regras fixas ainda perde cerca de 14 pontos percentuais para a IA Neural. Contar cartas, trunfos e sinais do parceiro ao longo das dez vazas faz uma grande diferença.',
      extraToolsHeading: 'Inspetor da IA inicial arquivada',
      extraToolsSubtitle:
        'Permite ver a rede da experiência anterior quando houver bots da IA inicial na mesa. Fica desligado por defeito para não mostrar cartas escondidas.',
      inspectorOn: 'Ocultar inspetor da IA inicial',
      inspectorOff: 'Ativar inspetor da IA inicial',
    },
    debrief: {
      ariaLabel: 'Resumo da mão',
      matchVictory: 'Partida ganha',
      matchComplete: 'Partida terminada',
      dealDebrief: 'Resumo da mão',
      bandeiraUs: 'Bandeira (+4 pontos de jogo)',
      capoteUs: 'Capote (+2 pontos de jogo)',
      dealWon: 'Mão ganha (+1 ponto de jogo)',
      bandeiraThem: 'Bandeira adversária (+4 pontos de jogo)',
      capoteThem: 'Capote adversário (+2 pontos de jogo)',
      dealLost: 'Mão perdida (+1 ponto de jogo para eles)',
      draw: 'Empate (60 pontos cada)',
      youAndPartner: 'Tu e parceiro',
      opponents: 'Adversários',
      cardPoints: 'pontos de cartas',
      totalDeckPoints: '120 no total',
      neuralAgreement: 'Igual à IA Neural',
      rulesSeenStat: 'Regras do manual usadas',
      freeChoices: 'jogadas com 2 ou mais cartas',
      triggeredThisHand: 'nesta mão',
      notAvailable: 'Indisponível',
      biggestGapsHeading: 'Dois maiores erros',
      trickMoveLine: (trick, seat, card) => `Vaza ${trick}. ${seat} jogou ${card}.`,
      aiPreferredLine: (nnCard) => `A IA Neural preferiu ${nnCard}.`,
      aiAndRuleLine: (nnCard, hbCard) => `A IA Neural preferiu ${nnCard}. O manual sugeriu ${hbCard}.`,
      cleanHandBanner: 'Mão limpa. Todas as jogadas acompanharam de perto a IA Neural.',
      rulesSeenHeading: 'Regras do manual nesta mão',
      dealNumberLabel: 'Número da mão',
      copyNumber: 'Copiar número',
      copied: 'Copiado',
      replayDeal: 'Repetir mão',
      nextDeal: 'Próxima mão',
      newMatch: 'Nova partida',
    },
    settings: {
      ariaLabel: 'Configuração da mesa',
      heading: 'Configuração da mesa',
      subtitle: 'Os bots escolhidos mantêm-se fixos durante toda a mão.',
      closeAria: 'Fechar configuração da mesa',
      presets: {
        allNeural: 'Tudo IA Neural',
        allHandbook: 'Tudo bots do manual',
        handbookPartner: 'Parceiro do manual vs IA',
        earlyAi: 'IA inicial arquivada',
      },
      seatRoles: {
        partner: 'Lugar de cima (o teu parceiro)',
        leftOpp: 'Lugar esquerdo (adversário)',
        rightOpp: 'Lugar direito (adversário)',
      },
      neuralLoadingNotice:
        'A IA Neural ainda está a carregar. Até terminar, esses lugares jogam com o bot do manual.',
      neuralFallbackNotice:
        'A IA Neural não carregou. Esses lugares vão jogar com o bot do manual.',
      botSpeed: 'Velocidade de jogo',
      speedFast: 'Rápido (0,3 segundos)',
      speedNormal: 'Normal (0,6 segundos)',
      speedRelaxed: 'Lento (1,0 segundo)',
      dealNumberOptional: 'Número da mão (opcional)',
      randomDealPlaceholder: 'Mão aleatória',
      cancel: 'Cancelar',
      apply: 'Aplicar e dar cartas',
    },
    inspector: {
      title: (playerName) => `Rede da IA inicial (${playerName})`,
      closeAria: 'Fechar inspetor de rede',
      leadBrain: 'Saída',
      followBrain: 'Assistir',
      positiveSign: 'peso +1 (contínuo)',
      negativeSign: 'peso -1 (tracejado)',
      disabledConn: 'desligado',
      activeNode: 'ativo',
      idleNode: 'inativo',
      outputDescriptions: [
        'RANK prefere cartas mais altas quando positivo.',
        'POINTS prefere cartas com pontos quando positivo.',
        'TRUMP prefere jogar trunfo em vez de o guardar.',
        'WINS prefere ganhar a vaza em vez de largar.',
        'CAPTURES valoriza ganhar pontos na vaza atual.',
        'VOID prefere jogar a última carta de um naipe.',
      ],
    },
  },
};
