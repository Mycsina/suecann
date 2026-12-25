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
    handbookHint: (card: string) => string;
    inspectWannTitle: string;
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
    handbookOnlyMode: string;
    bestMovePoints: string;
    bestMoveWin: string;
    pointsGap: (pts: string) => string;
    winGap: (pp: string) => string;
    youPlayed: string;
    handbookChoice: string;
    neuralChoice: string;
    earlyGameDetail: (playedPts: string, bestPts: string) => string;
    lateGameDetail: (playedPct: string, bestPct: string) => string;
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
  handbook: {
    rulesHeading: string;
    rulesSubtitle: string;
    whenApplies: string;
    action: string;
    counterfactualEvidence: string;
    fullGameValidation: string;
    exception: string;
    wisdomHeading: string;
    wisdomSubtitle: string;
    filterAll: string;
    pointsLabel: string;
    winLabel: string;
    statesLabel: string;
    paretoHeading: string;
    paretoSubtitle: string;
    paretoObjectiveAria: string;
    paretoSvgAria: string;
    phaseAligned: string;
    pureWin: string;
    leavesAxis: string;
    regretAxisPhase: string;
    regretAxisWin: string;
    paretoPointSummary: (leaves: number, sharePct: string) => string;
    paretoMetricPhase: (obj: string, pts: string) => string;
    paretoMetricWin: (winPp: string, pts: string) => string;
    paretoAllocation: (alloc: string) => string;
    confirmatoryHeading: string;
    confirmatoryChip: string;
    confirmatorySubtitle: string;
    marginLabel: string;
    strictWinLabel: string;
    policyGapFootnote: string;
    researchModeHeading: string;
    researchModeSubtitle: string;
    wannInspectorOn: string;
    wannInspectorOff: string;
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
    handbookAgreement: string;
    nonForcedTurns: string;
    cleanRulesLabel: string;
    notAvailable: string;
    biggestGapsHeading: string;
    trickMoveLine: (trick: number, seat: string, card: string) => string;
    preferredLine: (nnCard: string, hbCard: string) => string;
    cleanHandBanner: string;
    rulesSeenHeading: string;
    dealSeedLabel: string;
    copySeed: string;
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
      legacyWann: string;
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
    dealSeedOptional: string;
    randomSeedPlaceholder: string;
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
    brandSubtitle: 'Play and empirical handbook',
    bootFailed: 'Sueca Lab failed to start',
    bootLoading: 'Shuffling the deck and loading the strategy engine...',
    us: 'Us',
    them: 'Them',
    pointsLeft: (n) => `${n} points left`,
    pointsToWinTitle: '61 points win the deal',
    trump: 'Trump',
    trumpTitle: (suitName) => `Trump suit is ${suitName}`,
    trick: 'Trick',
    trickTitle: 'Current trick out of 10',
    match: 'Match',
    matchTitle: 'Match game points, first to 4 wins',
    tableButton: 'Table',
    newMatchButton: 'New match',
    tabs: {
      play: 'Play',
      coach: 'Coach',
      handbook: 'Handbook',
      research: 'Research',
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
      both: 'Both',
      neural: 'Neural',
      handbook: 'Rule',
    },
    table: {
      ariaLabel: 'Sueca card table',
      yourHandAria: 'Your hand',
      voidTitle: 'Publicly revealed voids',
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
      forcedHint: (card) => `Only one legal card is available (${card}).`,
      bothHint: (card) => `Both Neural v3 and the handbook prefer ${card}.`,
      splitHint: (neuralCard, handbookCard) =>
        `Neural v3 prefers ${neuralCard}. The handbook prefers ${handbookCard}.`,
      handbookHint: (card) => `The handbook prefers ${card}.`,
      inspectWannTitle: 'Open the archived WANN inspector',
      openEvidenceHint: (cue) => `${cue} Click to open the handbook evidence.`,
    },
    coach: {
      winProbabilityHeading: 'Win probability',
      statusReady: 'v3_s2 active',
      statusLoading: 'Loading v3_s2',
      statusFallback: 'Handbook only',
      winLabel: 'Win',
      tieLabel: 'Tie',
      lossLabel: 'Loss',
      estimatedPoints: 'Estimated points',
      pulseAria: 'Estimated win, tie, and loss probabilities',
      pulseFootnote: (trickNumber) =>
        `Direct v3_s2 estimate from your turn on trick ${trickNumber}. It reads only your hand and public plays.`,
      pulseFallbackEmpty:
        'Neural weights did not load. The table is using the validated F+Clean2 handbook rules.',
      pulseWaitingEmpty:
        'Play your first turn to see estimated win probability and expected card points.',
      moveReviewHeading: 'Move review',
      prevMoveAria: 'Previous move',
      nextMoveAria: 'Next move',
      trickCounter: (trick, idx, total) => `Trick ${trick} (${idx}/${total})`,
      forcedMove: 'Forced move',
      handbookOnlyMode: 'Handbook only',
      bestMovePoints: 'Best move (0.0 points gap)',
      bestMoveWin: 'Best move (0.0 percentage points gap)',
      pointsGap: (pts) => `-${pts} expected points`,
      winGap: (pp) => `-${pp} percentage points`,
      youPlayed: 'You played',
      handbookChoice: 'Handbook',
      neuralChoice: 'Neural v3',
      earlyGameDetail: (playedPts, bestPts) =>
        `On tricks 1 to 5, v3_s2 scores expected card points (${playedPts} against ${bestPts} points).`,
      lateGameDetail: (playedPct, bestPct) =>
        `On tricks 6 to 10, v3_s2 scores win probability (${playedPct}% against ${bestPct}%).`,
      disagreeHeading: 'When the coach disagrees',
      disagreeBody: (ruleLabel, hbCard, nnCard) =>
        `The handbook (${ruleLabel}) picks ${hbCard}. Neural v3 picks ${nnCard} using the full play history and inferred card locations.`,
      seeEvidence: 'Open handbook evidence',
      reviewEmpty:
        'After you play a card, this panel compares your move with both the handbook rules and Neural v3.',
      radarHeading: 'Hidden-card belief radar',
      radarCardsCount: (n) => `${n} key cards`,
      radarPublicLabel: 'Public estimates',
      show: 'Show',
      hide: 'Hide',
      radarFootnote:
        'Estimated locations of unseen trumps, Aces, and Sevens based only on public plays and revealed voids.',
      radarCardCol: 'Card',
      radarEmpty: 'Wait for your turn with Neural v3 active to view estimated card locations.',
    },
    handbook: {
      rulesHeading: 'Five validated Sueca rules',
      rulesSubtitle:
        'Each rule passed both 128-world counterfactual evaluation and independent 3,000-deal full-game tests.',
      whenApplies: 'When it applies',
      action: 'Action',
      counterfactualEvidence: 'Counterfactual evidence',
      fullGameValidation: 'Full-game validation',
      exception: 'Exception',
      wisdomHeading: 'Portuguese Sueca wisdom (W1 to W10)',
      wisdomSubtitle:
        'Held-out 6,000-deal estimates under CriticDepth1PIMC(128). For W1 to W5, each delta compares the teacher highest-valued legal card in each action class.',
      filterAll: 'All 10',
      pointsLabel: 'Points',
      winLabel: 'Win',
      statesLabel: 'States',
      paretoHeading: 'Complexity and regret frontier',
      paretoSubtitle:
        'Total decision-tree leaves across six binary dilemmas. Constant choices cost zero leaves.',
      paretoObjectiveAria: 'Pareto frontier objective',
      paretoSvgAria: 'Pareto frontier comparing decision-tree leaves with held-out regret',
      phaseAligned: 'Phase-aligned',
      pureWin: 'Pure win',
      leavesAxis: 'Leaves',
      regretAxisPhase: 'Regret (x 0.001)',
      regretAxisWin: 'Win regret (percentage points)',
      paretoPointSummary: (leaves, sharePct) => `${leaves} leaves (${sharePct}% of 31-leaf gain)`,
      paretoMetricPhase: (obj, pts) => `${obj} objective, ${pts} points`,
      paretoMetricWin: (winPp, pts) => `${winPp} percentage points, ${pts} points`,
      paretoAllocation: (alloc) => `Allocation uses ${alloc}.`,
      confirmatoryHeading: 'Confirmatory validation (seed 20261701)',
      confirmatoryChip: '3,000 deals',
      confirmatorySubtitle:
        'F+Clean2 (FeedAndLead plus SingletonVoid and Trump4Plus) changes only 2.9% to 3.1% of non-forced moves. It beats F+All5 and clears zero against both FeedAndLead and v3_s2 Direct. Win margin equals P(win) minus P(loss).',
      marginLabel: 'Margin',
      strictWinLabel: 'Strict win',
      policyGapFootnote:
        'F+Clean2 still trails zero-search v3_s2 Direct by -14.867 percentage points win margin (-16.250 percentage points for FeedAndLead). That gap measures the full difference between static rules and the neural player.',
      researchModeHeading: 'Research mode',
      researchModeSubtitle:
        'Enable the archived Phase 1 WANN network inspector during play when WANN bots are seated. It stays off by default so live games never expose hidden hands.',
      wannInspectorOn: 'Disable omniscient WANN inspector',
      wannInspectorOff: 'Enable omniscient WANN inspector',
    },
    debrief: {
      ariaLabel: 'Deal debrief',
      matchVictory: 'Match won',
      matchComplete: 'Match complete',
      dealDebrief: 'Deal debrief',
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
      totalDeckPoints: '120 points',
      neuralAgreement: 'Neural v3 agreement',
      handbookAgreement: 'Handbook agreement',
      nonForcedTurns: 'non-forced turns',
      cleanRulesLabel: 'F+Clean2 rules',
      notAvailable: 'Not available',
      biggestGapsHeading: 'Biggest decision gaps',
      trickMoveLine: (trick, seat, card) => `Trick ${trick}. ${seat} played ${card}.`,
      preferredLine: (nnCard, hbCard) => `Neural v3 preferred ${nnCard}. Handbook preferred ${hbCard}.`,
      cleanHandBanner: 'Clean deal. Every decision matched Neural v3 closely.',
      rulesSeenHeading: 'Handbook rules in this deal',
      dealSeedLabel: 'Deal seed',
      copySeed: 'Copy seed',
      copied: 'Copied',
      replayDeal: 'Replay deal',
      nextDeal: 'Next deal',
      newMatch: 'New match',
    },
    settings: {
      ariaLabel: 'Table setup',
      heading: 'Table setup',
      subtitle: 'Bot choices stay pinned for the whole deal so seats never switch mid-hand.',
      closeAria: 'Close table setup',
      presets: {
        allNeural: 'All Neural v3',
        allHandbook: 'All Handbook',
        handbookPartner: 'Handbook partner vs Neural',
        legacyWann: 'Legacy WANN',
      },
      seatRoles: {
        partner: 'Seat 2 (Top, your team)',
        leftOpp: 'Seat 1 (Left)',
        rightOpp: 'Seat 3 (Right)',
      },
      neuralLoadingNotice:
        'Neural v3 weights (2.4 MB) are still downloading. Deals use Handbook until loading finishes.',
      neuralFallbackNotice:
        'Neural v3 weights failed to load. Seats assigned to Neural v3 will play Handbook (F+Clean2).',
      botSpeed: 'Bot speed',
      speedFast: 'Fast (0.3 seconds)',
      speedNormal: 'Normal (0.6 seconds)',
      speedRelaxed: 'Relaxed (1.0 second)',
      dealSeedOptional: 'Deal seed (optional)',
      randomSeedPlaceholder: 'Random seed',
      cancel: 'Cancel',
      apply: 'Apply and deal new hand',
    },
    inspector: {
      title: (playerName) => `WANN inspector (${playerName})`,
      closeAria: 'Close WANN inspector',
      leadBrain: 'Lead',
      followBrain: 'Follow',
      positiveSign: '+1 sign (solid)',
      negativeSign: '-1 sign (dashed)',
      disabledConn: 'disabled',
      activeNode: 'active > 0.45',
      idleNode: 'idle',
      outputDescriptions: [
        'RANK weights card rank, preferring higher ranks when positive.',
        'POINTS weights card point value, preferring scoring cards when positive.',
        'TRUMP weights playing a trump card versus holding it.',
        'WINS weights winning the current trick versus conceding it.',
        'CAPTURES weights the total points captured when winning the trick.',
        'VOID weights playing the last card of a suit to create a void.',
      ],
    },
  },
  pt: {
    brandTitle: 'Sueca Lab',
    brandSubtitle: 'Jogo e manual empírico',
    bootFailed: 'O Sueca Lab falhou ao iniciar',
    bootLoading: 'A baralhar as cartas e a carregar o motor de estratégia...',
    us: 'Nós',
    them: 'Eles',
    pointsLeft: (n) => `${n} pontos por jogar`,
    pointsToWinTitle: '61 pontos ganham o jogo',
    trump: 'Trunfo',
    trumpTitle: (suitName) => `O naipe de trunfo é ${suitName}`,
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
      research: 'Estudo',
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
      }${!playable ? ', jogada ilegal' : ''}`,
    cardsRemaining: (n) => `${n} cartas na mão`,
    zeroCards: '0 cartas',
    hintTags: {
      both: 'Ambos',
      neural: 'Neural',
      handbook: 'Regra',
    },
    table: {
      ariaLabel: 'Mesa de Sueca',
      yourHandAria: 'A tua mão',
      voidTitle: 'Falhas reveladas na mesa',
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
      bothHint: (card) => `Tanto o Neural v3 como o manual preferem ${card}.`,
      splitHint: (neuralCard, handbookCard) =>
        `O Neural v3 prefere ${neuralCard}. O manual prefere ${handbookCard}.`,
      handbookHint: (card) => `O manual prefere ${card}.`,
      inspectWannTitle: 'Abrir o inspetor arquivado da WANN',
      openEvidenceHint: (cue) => `${cue} Clica para abrir a evidência do manual.`,
    },
    coach: {
      winProbabilityHeading: 'Probabilidade de vitória',
      statusReady: 'v3_s2 ativo',
      statusLoading: 'A carregar v3_s2',
      statusFallback: 'Apenas manual',
      winLabel: 'Vitória',
      tieLabel: 'Empate',
      lossLabel: 'Derrota',
      estimatedPoints: 'Pontos estimados',
      pulseAria: 'Probabilidades estimadas de vitória, empate e derrota',
      pulseFootnote: (trickNumber) =>
        `Estimativa direta do v3_s2 na tua vez na vaza ${trickNumber}. Usa apenas a tua mão e as jogadas públicas.`,
      pulseFallbackEmpty:
        'Os pesos neurais não carregaram. A mesa usa as regras validadas do manual F+Clean2.',
      pulseWaitingEmpty:
        'Faz a tua primeira jogada para ver a probabilidade de vitória e os pontos esperados.',
      moveReviewHeading: 'Análise da jogada',
      prevMoveAria: 'Jogada anterior',
      nextMoveAria: 'Jogada seguinte',
      trickCounter: (trick, idx, total) => `Vaza ${trick} (${idx}/${total})`,
      forcedMove: 'Jogada forçada',
      handbookOnlyMode: 'Apenas manual',
      bestMovePoints: 'Melhor jogada (0.0 pontos de perda)',
      bestMoveWin: 'Melhor jogada (0.0 pontos percentuais de perda)',
      pointsGap: (pts) => `-${pts} pontos esperados`,
      winGap: (pp) => `-${pp} pontos percentuais`,
      youPlayed: 'Jogaste',
      handbookChoice: 'Manual',
      neuralChoice: 'Neural v3',
      earlyGameDetail: (playedPts, bestPts) =>
        `Nas vazas 1 a 5, o v3_s2 avalia pontos esperados (${playedPts} contra ${bestPts} pontos).`,
      lateGameDetail: (playedPct, bestPct) =>
        `Nas vazas 6 a 10, o v3_s2 avalia probabilidade de vitória (${playedPct}% contra ${bestPct}%).`,
      disagreeHeading: 'Quando o treinador discorda',
      disagreeBody: (ruleLabel, hbCard, nnCard) =>
        `O manual (${ruleLabel}) escolhe ${hbCard}. O Neural v3 escolhe ${nnCard} com base no histórico completo e na inferência de cartas.`,
      seeEvidence: 'Abrir evidência do manual',
      reviewEmpty:
        'Depois de cada carta que jogares, este painel compara a tua escolha com o manual e com o Neural v3.',
      radarHeading: 'Radar de cartas ocultas',
      radarCardsCount: (n) => `${n} cartas chave`,
      radarPublicLabel: 'Estimativas públicas',
      show: 'Mostrar',
      hide: 'Ocultar',
      radarFootnote:
        'Probabilidade estimada de quem tem os trunfos, Ases e Setes ainda por sair, apenas com informação pública.',
      radarCardCol: 'Carta',
      radarEmpty: 'Espera pela tua vez com o Neural v3 ativo para ver as probabilidades das cartas.',
    },
    handbook: {
      rulesHeading: 'Cinco regras validadas de Sueca',
      rulesSubtitle:
        'Cada regra passou pela descoberta contrafactual em 128 mundos e pela validação em 3.000 jogos completos.',
      whenApplies: 'Quando se aplica',
      action: 'Ação',
      counterfactualEvidence: 'Evidência contrafactual',
      fullGameValidation: 'Validação em jogo completo',
      exception: 'Exceção',
      wisdomHeading: 'Sabedoria tradicional da Sueca (W1 a W10)',
      wisdomSubtitle:
        'Estimativas em 6.000 jogos de teste com CriticDepth1PIMC(128). De W1 a W5, cada diferença compara a melhor carta legal do professor em cada classe.',
      filterAll: 'Todas as 10',
      pointsLabel: 'Pontos',
      winLabel: 'Vitória',
      statesLabel: 'Estados',
      paretoHeading: 'Fronteira de complexidade e arrependimento',
      paretoSubtitle:
        'Total de folhas de árvores de decisão nos seis dilemas binários. Regras constantes custam zero folhas.',
      paretoObjectiveAria: 'Objetivo da fronteira de Pareto',
      paretoSvgAria: 'Fronteira de Pareto entre folhas da árvore e arrependimento fora da amostra',
      phaseAligned: 'Por fase',
      pureWin: 'Vitória pura',
      leavesAxis: 'Folhas',
      regretAxisPhase: 'Arrependimento (x 0.001)',
      regretAxisWin: 'Perda de vitória (pontos percentuais)',
      paretoPointSummary: (leaves, sharePct) => `${leaves} folhas (${sharePct}% do ganho de 31 folhas)`,
      paretoMetricPhase: (obj, pts) => `${obj} objetivo, ${pts} pontos`,
      paretoMetricWin: (winPp, pts) => `${winPp} pontos percentuais, ${pts} pontos`,
      paretoAllocation: (alloc) => `Alocação com ${alloc}.`,
      confirmatoryHeading: 'Validação confirmatória (seed 20261701)',
      confirmatoryChip: '3.000 jogos',
      confirmatorySubtitle:
        'O F+Clean2 (FeedAndLead com SingletonVoid e Trump4Plus) altera apenas 2,9% a 3,1% das decisões não forçadas. Bate o F+All5 e supera zero contra o FeedAndLead e o v3_s2 Direct. A margem de vitória é P(vitória) menos P(derrota).',
      marginLabel: 'Margem',
      strictWinLabel: 'Vitória estrita',
      policyGapFootnote:
        'O F+Clean2 ainda fica -14,867 pontos percentuais atrás do v3_s2 Direct (-16,250 pontos percentuais para o FeedAndLead). Essa diferença mede a distância total entre regras compactas e o jogador neural.',
      researchModeHeading: 'Modo de investigação',
      researchModeSubtitle:
        'Ativa o inspetor arquivado da rede WANN da Fase 1 quando houver bots WANN na mesa. Fica desligado por defeito para não expor mãos ocultas durante o jogo.',
      wannInspectorOn: 'Desativar inspetor WANN omnisciente',
      wannInspectorOff: 'Ativar inspetor WANN omnisciente',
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
      totalDeckPoints: '120 pontos',
      neuralAgreement: 'Acordo com Neural v3',
      handbookAgreement: 'Acordo com o manual',
      nonForcedTurns: 'jogadas não forçadas',
      cleanRulesLabel: 'regras F+Clean2',
      notAvailable: 'Indisponível',
      biggestGapsHeading: 'Maiores desvios de decisão',
      trickMoveLine: (trick, seat, card) => `Vaza ${trick}. ${seat} jogou ${card}.`,
      preferredLine: (nnCard, hbCard) => `O Neural v3 preferiu ${nnCard}. O manual preferiu ${hbCard}.`,
      cleanHandBanner: 'Mão limpa. Todas as decisões acompanharam de perto o Neural v3.',
      rulesSeenHeading: 'Regras do manual nesta mão',
      dealSeedLabel: 'Seed da mão',
      copySeed: 'Copiar seed',
      copied: 'Copiado',
      replayDeal: 'Repetir mão',
      nextDeal: 'Próxima mão',
      newMatch: 'Nova partida',
    },
    settings: {
      ariaLabel: 'Configuração da mesa',
      heading: 'Configuração da mesa',
      subtitle: 'Os bots ficam fixos durante toda a mão para nunca mudarem a meio do jogo.',
      closeAria: 'Fechar configuração da mesa',
      presets: {
        allNeural: 'Tudo Neural v3',
        allHandbook: 'Tudo Manual',
        handbookPartner: 'Parceiro Manual vs Neural',
        legacyWann: 'WANN legado',
      },
      seatRoles: {
        partner: 'Lugar 2 (Topo, a tua equipa)',
        leftOpp: 'Lugar 1 (Esquerda)',
        rightOpp: 'Lugar 3 (Direita)',
      },
      neuralLoadingNotice:
        'Os pesos do Neural v3 (2,4 MB) ainda estão a transferir. As mãos usam o manual até terminar.',
      neuralFallbackNotice:
        'Os pesos do Neural v3 falharam ao carregar. Os lugares atribuídos ao Neural v3 jogam com o manual F+Clean2.',
      botSpeed: 'Ritmo dos bots',
      speedFast: 'Rápido (0,3 segundos)',
      speedNormal: 'Normal (0,6 segundos)',
      speedRelaxed: 'Calmo (1,0 segundo)',
      dealSeedOptional: 'Seed da mão (opcional)',
      randomSeedPlaceholder: 'Seed aleatória',
      cancel: 'Cancelar',
      apply: 'Aplicar e dar nova mão',
    },
    inspector: {
      title: (playerName) => `Inspetor WANN (${playerName})`,
      closeAria: 'Fechar inspetor WANN',
      leadBrain: 'Saída',
      followBrain: 'Assistir',
      positiveSign: 'sinal +1 (contínuo)',
      negativeSign: 'sinal -1 (tracejado)',
      disabledConn: 'desativada',
      activeNode: 'ativo > 0.45',
      idleNode: 'inativo',
      outputDescriptions: [
        'RANK pondera o valor hierárquico da carta, preferindo cartas altas quando positivo.',
        'POINTS pondera os pontos da carta, preferindo cartas pontuadas quando positivo.',
        'TRUMP pondera jogar trunfo em vez de o guardar.',
        'WINS pondera ganhar a vaza atual em vez de a ceder.',
        'CAPTURES pondera os pontos capturados ao ganhar a vaza.',
        'VOID pondera jogar a última carta de um naipe para criar falha.',
      ],
    },
  },
};
