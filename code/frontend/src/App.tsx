import { useCallback, useEffect, useRef, useState } from 'react';
import init, { SuecaLabSession } from './wasm/sueca_wasm';
import bestGenome from './best_genome_final.json';
import neuralWeightsUrl from './assets/neural_teacher_v3_s2.bin?url';
import { COPY, getInitialLocale, saveLocale, type Locale } from './i18n';
import {
  type BotTypeId,
  type HumanCoachSnapshot,
  type MobileTab,
  type MoveReviewEntry,
  type NeuralLoadStatus,
  type SideTab,
  type WasmGameState,
  getSuits,
  seatLabel,
} from './types';
import {
  appendPlayLog,
  clearPlayLog,
  createPlayLogDealRecord,
  exportPlayLogJson,
  loadLoggingEnabled,
  loadPlayLog,
  loadRemoteSharingEnabled,
  saveLoggingEnabled,
  saveRemoteSharingEnabled,
  submitPlayLogDeal,
  type PlayLogMove,
} from './data/playLog';
import { TableArena } from './components/TableArena';
import { CoachPanel } from './components/CoachPanel';
import { HandbookDrawer, type LocalStorageNotice, type RemoteShareStatus } from './components/HandbookDrawer';
import { DealDebriefModal } from './components/DealDebriefModal';
import { SettingsModal } from './components/SettingsModal';
import NetworkInspectorPanel, { type NetworkEval } from './components/NetworkInspectorPanel';

const EXPECTED_WEIGHT_BYTES = 2_447_580;

function randomSeed(): number {
  return Math.floor(Math.random() * 1_000_000_000);
}

function validateNeuralPayload(buf: ArrayBuffer): Uint8Array {
  const bytes = new Uint8Array(buf);
  if (bytes.byteLength !== EXPECTED_WEIGHT_BYTES) {
    throw new Error(
      `Unexpected neural weights size: ${bytes.byteLength} (expected ${EXPECTED_WEIGHT_BYTES})`,
    );
  }
  const magic = String.fromCharCode(...bytes.slice(0, 8));
  const version = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(8, true);
  if (magic !== 'SUECANN2' || version !== 2) {
    throw new Error(`Unexpected neural weights header: ${magic} v${version}`);
  }
  return bytes;
}

export function App() {
  const [locale, setLocale] = useState<Locale>(() => getInitialLocale());
  const [wasmReady, setWasmReady] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);
  const [neuralStatus, setNeuralStatus] = useState<NeuralLoadStatus>('loading');

  const [gameState, setGameState] = useState<WasmGameState | null>(null);
  const [dealSeed, setDealSeed] = useState<number>(() => randomSeed());

  const [preferredBots, setPreferredBots] = useState<[BotTypeId, BotTypeId, BotTypeId]>([0, 0, 0]);
  const [botDelayMs, setBotDelayMs] = useState<number>(620);

  const [matchScoreUs, setMatchScoreUs] = useState(0);
  const [matchScoreThem, setMatchScoreThem] = useState(0);

  const [visualTrickCards, setVisualTrickCards] = useState<number[]>([]);
  const [visualTrickSeats, setVisualTrickSeats] = useState<number[]>([]);
  const [visualTrickWinner, setVisualTrickWinner] = useState<number | null>(null);
  const [trickBanner, setTrickBanner] = useState<{ winner: number; points: number } | null>(null);
  const [isThinking, setIsThinking] = useState(false);

  const [hintsEnabled, setHintsEnabled] = useState(false);
  const [liveSnapshot, setLiveSnapshot] = useState<HumanCoachSnapshot | null>(null);
  const [latestPulse, setLatestPulse] = useState<{
    winProb: number;
    tieProb: number;
    lossProb: number;
    ptsEv: number;
    trickNumber: number;
  } | null>(null);
  const [moveHistory, setMoveHistory] = useState<MoveReviewEntry[]>([]);
  const [loggingEnabled, setLoggingEnabled] = useState(loadLoggingEnabled);
  const [remoteSharingEnabled, setRemoteSharingEnabled] = useState(loadRemoteSharingEnabled);
  const [playLog, setPlayLog] = useState(loadPlayLog);
  const [localStorageWarning, setLocalStorageWarning] = useState<LocalStorageNotice>(null);
  const [remoteShareStatus, setRemoteShareStatus] = useState<RemoteShareStatus>('idle');

  const [sideTab, setSideTab] = useState<SideTab>('coach');
  const [mobileTab, setMobileTab] = useState<MobileTab>('play');
  const [focusedRuleId, setFocusedRuleId] = useState<string | null>(null);
  const [focusedWisdomId, setFocusedWisdomId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [researchInspectorEnabled, setResearchInspectorEnabled] = useState(false);
  const [inspectedSeat, setInspectedSeat] = useState<number | null>(null);
  const [wannEvalData, setWannEvalData] = useState<NetworkEval | null>(null);

  const sessionRef = useRef<SuecaLabSession | null>(null);
  const dealGenRef = useRef<number>(0);
  const timersRef = useRef<Set<number>>(new Set());
  const preferredBotsRef = useRef<[BotTypeId, BotTypeId, BotTypeId]>(preferredBots);
  const botDelayRef = useRef<number>(botDelayMs);
  const dealScoredGenRef = useRef<number>(-1);
  const dealSeedRef = useRef(dealSeed);
  const loggingEnabledRef = useRef(loggingEnabled);
  const remoteSharingEnabledRef = useRef(remoteSharingEnabled);
  const lastSubmittedDealGenRef = useRef(-1);
  const moveHistoryRef = useRef<PlayLogMove[]>([]);

  const copy = COPY[locale];

  useEffect(() => {
    document.documentElement.lang = locale === 'pt' ? 'pt-PT' : 'en';
    saveLocale(locale);
  }, [locale]);

  useEffect(() => {
    preferredBotsRef.current = preferredBots;
  }, [preferredBots]);

  useEffect(() => {
    botDelayRef.current = botDelayMs;
  }, [botDelayMs]);

  const clearAllTimers = useCallback(() => {
    timersRef.current.forEach((id) => window.clearTimeout(id));
    timersRef.current.clear();
  }, []);

  const scheduleTimer = useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(() => {
      timersRef.current.delete(id);
      fn();
    }, ms);
    timersRef.current.add(id);
    return id;
  }, []);

  const refreshHumanCoach = useCallback((session: SuecaLabSession, state: WasmGameState) => {
    if (state.is_over || state.current_player !== 0) {
      setLiveSnapshot(null);
      return;
    }
    try {
      const snap = JSON.parse(session.get_human_coach_snapshot()) as HumanCoachSnapshot;
      setLiveSnapshot(snap);
      if (
        snap.neural_loaded &&
        snap.state_win_prob !== null &&
        snap.state_tie_prob !== null &&
        snap.state_loss_prob !== null &&
        snap.state_pts_ev !== null
      ) {
        setLatestPulse({
          winProb: snap.state_win_prob,
          tieProb: snap.state_tie_prob,
          lossProb: snap.state_loss_prob,
          ptsEv: snap.state_pts_ev,
          trickNumber: snap.trick_number,
        });
      }
    } catch {
      setLiveSnapshot(null);
    }
  }, []);

  const syncFromSession = useCallback(
    (session: SuecaLabSession, gen: number): WasmGameState | null => {
      if (gen !== dealGenRef.current) return null;
      const parsed = JSON.parse(session.get_state_json()) as WasmGameState;
      setGameState(parsed);
      setVisualTrickCards(parsed.current_trick);
      setVisualTrickSeats(parsed.current_trick_seats);
      setVisualTrickWinner(parsed.current_trick_winner);
      refreshHumanCoach(session, parsed);

      if (parsed.is_over && dealScoredGenRef.current !== gen) {
        dealScoredGenRef.current = gen;
        if (parsed.game_points_02 > 0) {
          setMatchScoreUs((prev) => prev + parsed.game_points_02);
        }
        if (parsed.game_points_13 > 0) {
          setMatchScoreThem((prev) => prev + parsed.game_points_13);
        }
        if (loggingEnabledRef.current || remoteSharingEnabledRef.current) {
          const record = createPlayLogDealRecord(parsed, dealSeedRef.current, moveHistoryRef.current);
          if (loggingEnabledRef.current) {
            const { records, persisted } = appendPlayLog(record);
            setPlayLog(records);
            setLocalStorageWarning(persisted ? null : 'saveFailed');
          }
          if (remoteSharingEnabledRef.current) {
            lastSubmittedDealGenRef.current = gen;
            setRemoteShareStatus('idle');
            void submitPlayLogDeal(record).then((result) => {
              if (lastSubmittedDealGenRef.current === gen) {
                setRemoteShareStatus(result === 'ok' ? 'shared' : result);
              }
            });
          }
        }
      }
      return parsed;
    },
    [refreshHumanCoach],
  );

  const advanceBots = useCallback(
    (initialGen: number) => {
      const stepBot = (gen: number) => {
        if (gen !== dealGenRef.current) return;
        const session = sessionRef.current;
        if (!session) return;

        const state = JSON.parse(session.get_state_json()) as WasmGameState;
        if (state.is_over || state.current_player === 0) {
          setIsThinking(false);
          return;
        }

        setIsThinking(true);
        scheduleTimer(() => {
          if (gen !== dealGenRef.current) return;
          const activeSession = sessionRef.current;
          if (!activeSession || activeSession.is_game_over() || activeSession.current_player() === 0) {
            setIsThinking(false);
            return;
          }

          const prevTrickNumber = (JSON.parse(activeSession.get_state_json()) as WasmGameState)
            .trick_number;

          try {
            activeSession.play_bot_turn();
          } catch (err) {
            console.error('Bot turn failed:', err);
            setIsThinking(false);
            return;
          }

          if (gen !== dealGenRef.current) return;
          const next = JSON.parse(activeSession.get_state_json()) as WasmGameState;
          const trickCompleted = next.trick_number > prevTrickNumber && next.last_trick !== null;

          if (trickCompleted && next.last_trick) {
            if (next.is_over) syncFromSession(activeSession, gen);
            else setGameState(next);
            setVisualTrickCards(next.last_trick.cards);
            setVisualTrickSeats(next.last_trick.seats);
            setVisualTrickWinner(next.last_trick.winner);
            setTrickBanner({ winner: next.last_trick.winner, points: next.last_trick.points });
            setLiveSnapshot(null);

            scheduleTimer(() => {
              if (gen !== dealGenRef.current) return;
              setTrickBanner(null);
              const refreshed = syncFromSession(activeSession, gen);
              if (refreshed && !refreshed.is_over && refreshed.current_player !== 0) {
                stepBot(gen);
              } else {
                setIsThinking(false);
              }
            }, 1050);
          } else {
            const refreshed = syncFromSession(activeSession, gen);
            if (refreshed && !refreshed.is_over && refreshed.current_player !== 0) {
              stepBot(gen);
            } else {
              setIsThinking(false);
            }
          }
        }, botDelayRef.current);
      };

      stepBot(initialGen);
    },
    [scheduleTimer, syncFromSession],
  );

  const applyPinnedBotsForDeal = useCallback(
    (session: SuecaLabSession, bots: [BotTypeId, BotTypeId, BotTypeId]) => {
      const neuralLoaded = session.is_neural_loaded();
      const effective = bots.map((b) => (b === 0 && !neuralLoaded ? 1 : b)) as [
        number,
        number,
        number,
      ];
      session.set_bot_types(effective[0], effective[1], effective[2]);
    },
    [],
  );

  const startDeal = useCallback(
    (
      seed: number,
      options?: {
        resetMatch?: boolean;
        bots?: [BotTypeId, BotTypeId, BotTypeId];
      },
    ) => {
      const session = sessionRef.current;
      if (!session) return;

      clearAllTimers();
      dealGenRef.current += 1;
      const gen = dealGenRef.current;

      if (options?.resetMatch) {
        setMatchScoreUs(0);
        setMatchScoreThem(0);
      }

      const botsToUse = options?.bots ?? preferredBotsRef.current;
      applyPinnedBotsForDeal(session, botsToUse);
      session.reset_deal(BigInt(seed));

      dealSeedRef.current = seed;
      moveHistoryRef.current = [];
      setDealSeed(seed);
      setTrickBanner(null);
      setIsThinking(false);
      setMoveHistory([]);
      setLatestPulse(null);
      setLiveSnapshot(null);
      setInspectedSeat(null);
      setWannEvalData(null);

      const state = syncFromSession(session, gen);
      if (state && !state.is_over && state.current_player !== 0) {
        advanceBots(gen);
      }
    },
    [advanceBots, applyPinnedBotsForDeal, clearAllTimers, syncFromSession],
  );

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    async function boot() {
      try {
        await init();
        if (cancelled) return;

        const initialSeed = randomSeed();
        const session = new SuecaLabSession(JSON.stringify(bestGenome), BigInt(initialSeed));
        sessionRef.current = session;
        setWasmReady(true);

        const weightPromise = fetch(neuralWeightsUrl, { signal: controller.signal })
          .then((res) => {
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            return res.arrayBuffer();
          })
          .then((buf) => validateNeuralPayload(buf))
          .then((bytes) => {
            if (cancelled || !sessionRef.current) return false;
            sessionRef.current.load_neural_weights(bytes);
            setNeuralStatus('ready');
            return true;
          })
          .catch((err) => {
            if (cancelled || (err as Error).name === 'AbortError') return false;
            console.warn('Neural v3 weights failed to load, using Handbook fallback:', err);
            setNeuralStatus('fallback');
            return false;
          });

        await Promise.race([
          weightPromise,
          new Promise((resolve) => window.setTimeout(resolve, 450)),
        ]);

        if (cancelled || !sessionRef.current) return;
        startDeal(initialSeed, { resetMatch: true });

        weightPromise.then((loaded) => {
          if (!loaded || cancelled || !sessionRef.current) return;
          const active = sessionRef.current;
          const st = JSON.parse(active.get_state_json()) as WasmGameState;
          if (st.played_cards_count === 0) {
            applyPinnedBotsForDeal(active, preferredBotsRef.current);
            const updated = JSON.parse(active.get_state_json()) as WasmGameState;
            setGameState(updated);
            refreshHumanCoach(active, updated);
          } else {
            setGameState(st);
            refreshHumanCoach(active, st);
          }
        });
      } catch (err) {
        if (!cancelled) {
          console.error('Failed to initialize Sueca Lab WASM:', err);
          setInitError(String(err));
        }
      }
    }

    boot();

    return () => {
      cancelled = true;
      controller.abort();
      clearAllTimers();
      if (sessionRef.current) {
        sessionRef.current.free();
        sessionRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const inspectSeatNow = useCallback(
    (seat: number | null, allowResearch: boolean, isOver: boolean) => {
      const session = sessionRef.current;
      if (seat === null || !session || (!allowResearch && !isOver)) {
        setInspectedSeat(null);
        setWannEvalData(null);
        return;
      }
      setInspectedSeat(seat);
      try {
        const json = session.get_realtime_bot_eval(seat, allowResearch || isOver);
        setWannEvalData(JSON.parse(json) as NetworkEval);
      } catch {
        setWannEvalData(null);
      }
    },
    [],
  );

  const handlePlayCard = useCallback(
    (card: number) => {
      const session = sessionRef.current;
      if (
        !session ||
        !gameState ||
        gameState.is_over ||
        gameState.current_player !== 0 ||
        trickBanner
      ) {
        return;
      }
      const gen = dealGenRef.current;
      const preSnapshot = liveSnapshot;
      const prevTrickNumber = gameState.trick_number;

      try {
        session.play_player_card(card);
      } catch (err) {
        console.error('Illegal card play:', err);
        return;
      }

      if (preSnapshot) {
        const playedEval = preSnapshot.legal_evals.find((e) => e.card === card) ?? null;
        const bestNeuralEval =
          preSnapshot.neural_card !== null
            ? (preSnapshot.legal_evals.find((e) => e.card === preSnapshot.neural_card) ?? null)
            : null;
        const handbookEval =
          preSnapshot.legal_evals.find((e) => e.card === preSnapshot.handbook_card) ?? null;

        const reviewEntry: MoveReviewEntry = {
          trickNumber: preSnapshot.trick_number,
          seatInTrick: preSnapshot.seat_in_trick,
          playedCard: card,
          snapshot: preSnapshot,
          playedEval,
          bestNeuralEval,
          handbookEval,
          matchedNeural: preSnapshot.neural_card === card,
          matchedHandbook: preSnapshot.handbook_card === card,
        };
        moveHistoryRef.current.push(reviewEntry);
        setMoveHistory((prev) => [...prev, reviewEntry]);
      } else {
        moveHistoryRef.current.push({
          trickNumber: prevTrickNumber,
          seatInTrick: gameState.current_trick.length + 1,
          playedCard: card,
          snapshot: null,
          playedEval: null,
        });
      }

      const next = JSON.parse(session.get_state_json()) as WasmGameState;
      const trickCompleted = next.trick_number > prevTrickNumber && next.last_trick !== null;

      if (trickCompleted && next.last_trick) {
        if (next.is_over) syncFromSession(session, gen);
        else setGameState(next);
        setVisualTrickCards(next.last_trick.cards);
        setVisualTrickSeats(next.last_trick.seats);
        setVisualTrickWinner(next.last_trick.winner);
        setTrickBanner({ winner: next.last_trick.winner, points: next.last_trick.points });
        setLiveSnapshot(null);

        scheduleTimer(() => {
          if (gen !== dealGenRef.current) return;
          setTrickBanner(null);
          const refreshed = syncFromSession(session, gen);
          if (refreshed && !refreshed.is_over && refreshed.current_player !== 0) {
            advanceBots(gen);
          }
        }, 1050);
      } else {
        const refreshed = syncFromSession(session, gen);
        if (refreshed && !refreshed.is_over && refreshed.current_player !== 0) {
          advanceBots(gen);
        }
      }
    },
    [advanceBots, gameState, liveSnapshot, scheduleTimer, syncFromSession, trickBanner],
  );

  const handleOpenRule = useCallback((ruleId: string, wisdomId?: string) => {
    setFocusedRuleId(ruleId);
    setFocusedWisdomId(wisdomId ?? null);
    setSideTab('handbook');
    setMobileTab('handbook');
  }, []);

  const handleToggleLogging = (enabled: boolean) => {
    loggingEnabledRef.current = enabled;
    setLoggingEnabled(enabled);
    saveLoggingEnabled(enabled);
  };

  const handleToggleRemoteSharing = (enabled: boolean) => {
    remoteSharingEnabledRef.current = enabled;
    setRemoteSharingEnabled(enabled);
    saveRemoteSharingEnabled(enabled);
  };

  const handleExportPlayLog = () => {
    const file = new Blob([exportPlayLogJson(playLog)], { type: 'application/json' });
    const url = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'sueca-lab-deals.json';
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleClearPlayLog = () => {
    const cleared = clearPlayLog();
    if (cleared) setPlayLog([]);
    setLocalStorageWarning(cleared ? null : 'clearFailed');
  };

  const handleOpenCoachReview = useCallback(() => {
    setSideTab('coach');
    setMobileTab('coach');
  }, []);

  const handleApplySettings = useCallback(
    (config: {
      botTypes: [BotTypeId, BotTypeId, BotTypeId];
      botDelayMs: number;
      customSeed: number | null;
    }) => {
      setPreferredBots(config.botTypes);
      preferredBotsRef.current = config.botTypes;
      setBotDelayMs(config.botDelayMs);
      botDelayRef.current = config.botDelayMs;
      setSettingsOpen(false);
      startDeal(config.customSeed ?? randomSeed(), {
        resetMatch: false,
        bots: config.botTypes,
      });
    },
    [startDeal],
  );

  if (initError) {
    return (
      <div className="boot-screen">
        <h1>{copy.bootFailed}</h1>
        <p>{initError}</p>
      </div>
    );
  }

  if (!wasmReady || !gameState) {
    return (
      <div className="boot-screen">
        <div className="boot-mark">♠ ♥ ♦ ♣</div>
        <h1>{copy.brandTitle}</h1>
        <p>{copy.bootLoading}</p>
      </div>
    );
  }

  const suits = getSuits(locale);
  const trumpMeta = suits[gameState.trump];
  const pointsRemaining = Math.max(0, 120 - gameState.team_02_score - gameState.team_13_score);
  const usBarPct = (gameState.team_02_score / 120) * 100;
  const themBarPct = (gameState.team_13_score / 120) * 100;

  const canInspectSeat = (seat: number) =>
    (researchInspectorEnabled || gameState.is_over) && gameState.bot_types[seat] === 3;

  const activeWannGenome =
    wannEvalData?.brain_type === 'lead' ? bestGenome.lead : bestGenome.follow;

  return (
    <div className="lab-shell">
      <header className="lab-header">
        <div className="brand-cluster">
          <div className="brand-title-row">
            <h1 className="brand-title">{copy.brandTitle}</h1>
            <span
              className={`neural-dot neural-dot--${neuralStatus}`}
              title={
                neuralStatus === 'ready'
                  ? copy.coach.statusReady
                  : neuralStatus === 'loading'
                    ? copy.coach.statusLoading
                    : copy.coach.statusFallback
              }
            />
          </div>
          <span className="brand-sub">{copy.brandSubtitle}</span>
        </div>

        <div className="score-race" aria-label={copy.pointsToWinTitle}>
          <div className="score-race-numbers">
            <span className="score-team score-team--us">
              {copy.us} <strong>{gameState.team_02_score}</strong>
            </span>
            <span className="score-remaining">{copy.pointsLeft(pointsRemaining)}</span>
            <span className="score-team score-team--them">
              <strong>{gameState.team_13_score}</strong> {copy.them}
            </span>
          </div>
          <div className="score-race-bar">
            <div className="score-race-fill score-race-fill--us" style={{ width: `${usBarPct}%` }} />
            <div className="score-race-midline" title={copy.pointsToWinTitle} />
            <div
              className="score-race-fill score-race-fill--them"
              style={{ width: `${themBarPct}%` }}
            />
          </div>
        </div>

        <div className="header-meta">
          <div
            className={`trump-pill ${trumpMeta.isRed ? 'trump-pill--red' : 'trump-pill--ink'}`}
            title={copy.trumpTitle(trumpMeta.name)}
          >
            <span className="trump-pill-symbol">{trumpMeta.symbol}</span>
            <span>{copy.trump}</span>
          </div>

          <div className="meta-chip" title={copy.trickTitle}>
            <span>{copy.trick}</span>
            <strong>{Math.min(gameState.trick_number + (gameState.is_over ? 0 : 1), 10)}/10</strong>
          </div>

          <div className="meta-chip" title={copy.matchTitle}>
            <span>{copy.match}</span>
            <strong>
              {matchScoreUs}/{matchScoreThem}
            </strong>
          </div>

          <div className="lang-toggle" role="group" aria-label="Language">
            <button
              type="button"
              className={`lang-btn ${locale === 'en' ? 'is-active' : ''}`}
              aria-pressed={locale === 'en'}
              onClick={() => setLocale('en')}
            >
              EN
            </button>
            <button
              type="button"
              className={`lang-btn ${locale === 'pt' ? 'is-active' : ''}`}
              aria-pressed={locale === 'pt'}
              onClick={() => setLocale('pt')}
            >
              PT
            </button>
          </div>

          <button type="button" className="header-btn" onClick={() => setSettingsOpen(true)}>
            {copy.tableButton}
          </button>

          <button
            type="button"
            className="header-btn header-btn--subtle"
            onClick={() => startDeal(randomSeed(), { resetMatch: true })}
          >
            {copy.newMatchButton}
          </button>
        </div>
      </header>

      <main className="lab-workspace">
        <div className={`workspace-table ${mobileTab !== 'play' ? 'is-hidden-mobile' : ''}`}>
          <TableArena
            locale={locale}
            gameState={gameState}
            visualTrickCards={visualTrickCards}
            visualTrickSeats={visualTrickSeats}
            visualTrickWinner={visualTrickWinner}
            trickBanner={trickBanner}
            coachSnapshot={liveSnapshot}
            hintsEnabled={hintsEnabled}
            onToggleHints={() => setHintsEnabled((prev) => !prev)}
            onPlayCard={handlePlayCard}
            onOpenRule={handleOpenRule}
            onOpenCoachReview={handleOpenCoachReview}
            hasLastReview={moveHistory.length > 0}
            isThinking={isThinking}
            canInspectSeat={canInspectSeat}
            inspectedSeat={inspectedSeat}
            onInspectSeat={(seat) =>
              inspectSeatNow(
                inspectedSeat === seat ? null : seat,
                researchInspectorEnabled,
                gameState.is_over,
              )
            }
          />
        </div>

        <aside
          className={`workspace-rail ${mobileTab === 'play' ? 'is-hidden-mobile' : ''}`}
          aria-label={copy.tabs.handbook}
        >
          <nav className="rail-tabs" role="tablist">
            {(
              [
                { id: 'coach', label: copy.tabs.coach },
                { id: 'handbook', label: copy.tabs.handbook },
                { id: 'research', label: copy.tabs.research },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={sideTab === tab.id}
                className={`rail-tab ${sideTab === tab.id ? 'is-active' : ''}`}
                onClick={() => {
                  setSideTab(tab.id);
                  setMobileTab(tab.id);
                }}
              >
                {tab.label}
                {tab.id === 'coach' && moveHistory.length > 0 && (
                  <span className="rail-tab-count">{moveHistory.length}</span>
                )}
              </button>
            ))}
          </nav>

          <div className="rail-scroll">
            {sideTab === 'coach' ? (
              <CoachPanel
                locale={locale}
                neuralStatus={neuralStatus}
                latestPulse={latestPulse}
                liveSnapshot={liveSnapshot}
                moveHistory={moveHistory}
                onOpenRule={handleOpenRule}
              />
            ) : (
              <HandbookDrawer
                locale={locale}
                mode={sideTab}
                focusedRuleId={focusedRuleId}
                focusedWisdomId={focusedWisdomId}
                playLog={playLog}
                loggingEnabled={loggingEnabled}
                onToggleLogging={handleToggleLogging}
                remoteSharingEnabled={remoteSharingEnabled}
                onToggleRemoteSharing={handleToggleRemoteSharing}
                remoteShareStatus={remoteShareStatus}
                localStorageNotice={localStorageWarning}
                onExportPlayLog={handleExportPlayLog}
                onClearPlayLog={handleClearPlayLog}
                researchInspectorEnabled={researchInspectorEnabled}
                onToggleResearchInspector={() => {
                  const next = !researchInspectorEnabled;
                  setResearchInspectorEnabled(next);
                  if (!next && !gameState.is_over) {
                    setInspectedSeat(null);
                    setWannEvalData(null);
                  }
                }}
              />
            )}
          </div>
        </aside>
      </main>

      <nav className="mobile-bottom-nav" aria-label="Navigation">
        {(
          [
            { id: 'play', label: copy.tabs.play },
            { id: 'coach', label: copy.tabs.coach },
            { id: 'handbook', label: copy.tabs.handbook },
            { id: 'research', label: copy.tabs.research },
          ] as const
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            className={`mobile-nav-btn ${mobileTab === item.id ? 'is-active' : ''}`}
            onClick={() => {
              setMobileTab(item.id);
              if (item.id !== 'play') setSideTab(item.id);
            }}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {gameState.is_over && !trickBanner && (
        <DealDebriefModal
          locale={locale}
          gameState={gameState}
          matchScoreUs={matchScoreUs}
          matchScoreThem={matchScoreThem}
          dealSeed={dealSeed}
          moveHistory={moveHistory}
          onNextDeal={() => startDeal(randomSeed(), { resetMatch: false })}
          onReplayDeal={() => startDeal(dealSeed, { resetMatch: false })}
          onNewMatch={() => startDeal(randomSeed(), { resetMatch: true })}
        />
      )}

      {settingsOpen && (
        <SettingsModal
          locale={locale}
          botTypes={preferredBots}
          botDelayMs={botDelayMs}
          neuralStatus={neuralStatus}
          onClose={() => setSettingsOpen(false)}
          onApply={handleApplySettings}
        />
      )}

      {inspectedSeat !== null && activeWannGenome && (
        <NetworkInspectorPanel
          locale={locale}
          genome={activeWannGenome}
          evalData={wannEvalData}
          playerName={seatLabel(inspectedSeat, locale)}
          onClose={() => setInspectedSeat(null)}
        />
      )}
    </div>
  );
}

export default App;
