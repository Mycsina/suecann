import React, { useState } from 'react';
import {
  CONFIRMATORY_RESULTS,
  HANDBOOK_RULES,
  PARETO_PHASE_ALIGNED,
  PARETO_PURE_WIN,
  WISDOM_VERDICTS,
} from '../data/handbookData';

interface HandbookDrawerProps {
  mode: 'handbook' | 'research';
  focusedRuleId: string | null;
  focusedWisdomId: string | null;
  researchInspectorEnabled: boolean;
  onToggleResearchInspector: () => void;
}

const ParetoChart: React.FC = () => {
  const [objective, setObjective] = useState<'phase' | 'win'>('phase');
  const [selectedBudget, setSelectedBudget] = useState<number>(8);

  const series = objective === 'phase' ? PARETO_PHASE_ALIGNED : PARETO_PURE_WIN;
  const activePoint = series.find((pt) => pt.budget === selectedBudget) ?? series[3];

  const width = 340;
  const height = 165;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const yValues = series.map((pt) =>
    objective === 'phase' ? pt.objectiveRegret * 1000 : pt.winRegretPp,
  );
  const yMin = Math.min(...yValues) * 0.94;
  const yMax = Math.max(...yValues) * 1.04;

  const xPos = (leaves: number) => padL + (leaves / 32) * innerW;
  const yPos = (val: number) => padT + ((yMax - val) / (yMax - yMin || 1)) * innerH;

  const pathD = series
    .map((pt, idx) => {
      const val = objective === 'phase' ? pt.objectiveRegret * 1000 : pt.winRegretPp;
      return `${idx === 0 ? 'M' : 'L'} ${xPos(pt.leavesUsed).toFixed(1)} ${yPos(val).toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="pareto-card">
      <div className="pareto-header">
        <div>
          <h4>Complexity vs. Regret Frontier</h4>
          <p className="panel-footnote">
            Total decision-tree leaves across 6 binary dilemmas (constants cost 0 leaves).
          </p>
        </div>
        <div className="segmented-toggle" role="tablist" aria-label="Pareto objective">
          <button
            type="button"
            role="tab"
            aria-selected={objective === 'phase'}
            className={objective === 'phase' ? 'is-active' : ''}
            onClick={() => setObjective('phase')}
          >
            Phase-aligned
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={objective === 'win'}
            className={objective === 'win' ? 'is-active' : ''}
            onClick={() => setObjective('win')}
          >
            Pure win
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="pareto-svg"
        role="img"
        aria-label="Pareto frontier of rule complexity versus held-out regret"
      >
        {[0, 0.5, 1].map((frac) => {
          const y = padT + frac * innerH;
          const labelVal = yMax - frac * (yMax - yMin);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} className="pareto-grid" />
              <text x={padL - 6} y={y + 3} textAnchor="end" className="pareto-axis-label">
                {objective === 'phase' ? labelVal.toFixed(1) : `${labelVal.toFixed(2)}`}
              </text>
            </g>
          );
        })}

        {[0, 8, 16, 24, 32].map((leafTick) => (
          <text
            key={leafTick}
            x={xPos(leafTick)}
            y={height - 6}
            textAnchor="middle"
            className="pareto-axis-label"
          >
            {leafTick}
          </text>
        ))}

        <path d={pathD} className="pareto-line" fill="none" />

        {series.map((pt) => {
          const val = objective === 'phase' ? pt.objectiveRegret * 1000 : pt.winRegretPp;
          const cx = xPos(pt.leavesUsed);
          const cy = yPos(val);
          const isSelected = pt.budget === activePoint.budget;
          return (
            <g
              key={pt.budget}
              className="pareto-point"
              onClick={() => setSelectedBudget(pt.budget)}
            >
              <circle
                cx={cx}
                cy={cy}
                r={isSelected ? 6 : 4.2}
                className={isSelected ? 'pareto-dot is-selected' : 'pareto-dot'}
              />
            </g>
          );
        })}

        <text x={width / 2 + 12} y={height - 1} textAnchor="middle" className="pareto-caption">
          Leaves
        </text>
        <text x={6} y={11} className="pareto-caption">
          {objective === 'phase' ? 'Regret (×1e-3)' : 'Win regret (pp)'}
        </text>
      </svg>

      <div className="pareto-detail">
        <div className="pareto-detail-row">
          <strong>
            {activePoint.leavesUsed} leaves ({activePoint.sharePct.toFixed(1)}% of 31-leaf gain)
          </strong>
          <span className="pareto-metric">
            {objective === 'phase'
              ? `${activePoint.objectiveRegret.toFixed(6)} obj · ${activePoint.ptsRegret.toFixed(3)} pts`
              : `${activePoint.winRegretPp.toFixed(3)} pp win · ${activePoint.ptsRegret.toFixed(3)} pts`}
          </span>
        </div>
        <p className="panel-footnote">Allocation: {activePoint.allocation}.</p>
      </div>
    </div>
  );
};

export const HandbookDrawer: React.FC<HandbookDrawerProps> = ({
  mode,
  focusedRuleId,
  focusedWisdomId,
  researchInspectorEnabled,
  onToggleResearchInspector,
}) => {
  const [expandedRule, setExpandedRule] = useState<string | null>(focusedRuleId ?? 'rule_feed');
  const [wisdomFilter, setWisdomFilter] = useState<string>('ALL');

  const activeRuleId = focusedRuleId ?? expandedRule;

  if (mode === 'handbook') {
    const filteredWisdom =
      wisdomFilter === 'ALL'
        ? WISDOM_VERDICTS
        : WISDOM_VERDICTS.filter((w) => w.verdictTag === wisdomFilter);

    return (
      <div className="handbook-view">
        <div className="panel-card">
          <div className="panel-card-header">
            <h3>Five Validated Sueca Rules</h3>
            <span className="status-chip status-chip--ready">F+Clean2</span>
          </div>
          <p className="panel-footnote">
            Every rule below survived both counterfactual 128-world discovery and independent
            3,000-deal full-game validation.
          </p>

          <div className="rule-accordion-list">
            {HANDBOOK_RULES.map((rule) => {
              const isOpen = activeRuleId === rule.id;
              return (
                <div
                  key={rule.id}
                  className={`rule-card ${isOpen ? 'is-open' : ''}`}
                >
                  <button
                    type="button"
                    className="rule-card-trigger"
                    onClick={() => setExpandedRule(isOpen ? null : rule.id)}
                    aria-expanded={isOpen}
                  >
                    <span className="rule-num">R{rule.number}</span>
                    <span className="rule-title-block">
                      <strong>{rule.shortLabel}</strong>
                      <span className="rule-code">{rule.code}</span>
                    </span>
                    <span className="rule-chevron">{isOpen ? '−' : '+'}</span>
                  </button>

                  {isOpen && (
                    <div className="rule-card-body">
                      <p className="rule-headline">{rule.title}</p>
                      <dl className="rule-dl">
                        <dt>When it applies</dt>
                        <dd>{rule.condition}</dd>
                        <dt>Action</dt>
                        <dd>{rule.recommendation}</dd>
                        <dt>Counterfactual evidence</dt>
                        <dd>{rule.counterfactualEvidence}</dd>
                        <dt>Full-game validation</dt>
                        <dd>{rule.fullGameEvidence}</dd>
                        <dt>Exception</dt>
                        <dd>{rule.exception}</dd>
                      </dl>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-card-header">
            <h3>Portuguese Sueca Wisdom (W1–W10)</h3>
          </div>
          <p className="panel-footnote">
            Held-out 6,000-deal estimates under CriticDepth1PIMC(128). For W1–W5, each delta
            compares the teacher’s best legal card in each action class (opportunity cost, not
            random alternatives).
          </p>

          <div className="filter-row">
            {['ALL', 'Confirmed', 'Refined', 'Conditional', 'Refuted'].map((tag) => (
              <button
                key={tag}
                type="button"
                className={`filter-chip ${wisdomFilter === tag ? 'is-active' : ''}`}
                onClick={() => setWisdomFilter(tag)}
              >
                {tag === 'ALL' ? 'All 10' : tag}
              </button>
            ))}
          </div>

          <div className="wisdom-list">
            {filteredWisdom.map((item) => (
              <div
                key={item.id}
                className={`wisdom-item ${focusedWisdomId === item.id ? 'is-highlighted' : ''}`}
              >
                <div className="wisdom-top">
                  <span className="wisdom-id">{item.id}</span>
                  <strong className="wisdom-q">{item.question}</strong>
                  <span className={`verdict-badge verdict-badge--${item.verdictTag.toLowerCase()}`}>
                    {item.verdictTag}
                  </span>
                </div>
                <div className="wisdom-stats">
                  <span>Pts: {item.ptsDelta}</span>
                  <span>Win: {item.winDelta}</span>
                  <span>N={item.states}</span>
                </div>
                <p className="wisdom-summary">{item.summary}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="research-view">
      <ParetoChart />

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>Confirmatory Validation (seed 20261701)</h3>
          <span className="status-chip status-chip--ready">3,000 deals</span>
        </div>
        <p className="panel-footnote">
          F+Clean2 (FeedAndLead + SingletonVoid + Trump4Plus) changes only 2.9% to 3.1% of
          non-forced moves, strictly beating F+All5 and clearing zero against both FeedAndLead and
          v3_s2 Direct. Win margin is P(win) − P(loss).
        </p>

        <div className="results-list">
          {CONFIRMATORY_RESULTS.map((row) => (
            <div key={row.label} className={`result-row result-row--${row.tone}`}>
              <div className="result-label">{row.label}</div>
              <div className="result-metrics">
                <span>Margin: <strong>{row.winMargin}</strong></span>
                <span>Pts: {row.pts}</span>
                <span>Win: {row.strictWin}</span>
              </div>
            </div>
          ))}
        </div>

        <p className="panel-footnote">
          Aggregate policy gap: F+Clean2 still trails zero-search v3_s2 Direct by −14.867 pp win
          margin (−16.250 pp for FeedAndLead), leaving a large gap between compact static rules and
          full-history neural play.
        </p>
      </div>

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>Advanced Research Mode</h3>
        </div>
        <p className="panel-footnote">
          Unlock the archived Phase 1 WANN network inspector during play (only visible when WANN
          bots are seated). Disabled by default to prevent private-hand leakage during live play.
        </p>
        <button
          type="button"
          className={`research-toggle-btn ${researchInspectorEnabled ? 'is-on' : ''}`}
          onClick={onToggleResearchInspector}
        >
          {researchInspectorEnabled
            ? 'Omniscient WANN Inspector: Enabled'
            : 'Enable Omniscient WANN Inspector'}
        </button>
      </div>
    </div>
  );
};

export default HandbookDrawer;
