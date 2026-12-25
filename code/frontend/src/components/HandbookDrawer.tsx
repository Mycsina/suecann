import React, { useState } from 'react';
import { getHandbookContent, type VerdictKey } from '../data/handbookData';
import { COPY, type Locale } from '../i18n';

interface HandbookDrawerProps {
  locale: Locale;
  mode: 'handbook' | 'research';
  focusedRuleId: string | null;
  focusedWisdomId: string | null;
  researchInspectorEnabled: boolean;
  onToggleResearchInspector: () => void;
}

const ParetoChart: React.FC<{ locale: Locale }> = ({ locale }) => {
  const [objective, setObjective] = useState<'phase' | 'win'>('phase');
  const [selectedBudget, setSelectedBudget] = useState<number>(8);
  const copy = COPY[locale].handbook;
  const content = getHandbookContent(locale);

  const series = objective === 'phase' ? content.paretoPhase : content.paretoWin;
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
          <h4>{copy.paretoHeading}</h4>
          <p className="panel-footnote">{copy.paretoSubtitle}</p>
        </div>
        <div className="segmented-toggle" role="tablist" aria-label={copy.paretoObjectiveAria}>
          <button
            type="button"
            role="tab"
            aria-selected={objective === 'phase'}
            className={objective === 'phase' ? 'is-active' : ''}
            onClick={() => setObjective('phase')}
          >
            {copy.phaseAligned}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={objective === 'win'}
            className={objective === 'win' ? 'is-active' : ''}
            onClick={() => setObjective('win')}
          >
            {copy.pureWin}
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="pareto-svg"
        role="img"
        aria-label={copy.paretoSvgAria}
      >
        {[0, 0.5, 1].map((frac) => {
          const y = padT + frac * innerH;
          const labelVal = yMax - frac * (yMax - yMin);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} className="pareto-grid" />
              <text x={padL - 6} y={y + 3} textAnchor="end" className="pareto-axis-label">
                {objective === 'phase' ? labelVal.toFixed(1) : labelVal.toFixed(2)}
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
          {copy.leavesAxis}
        </text>
        <text x={6} y={11} className="pareto-caption">
          {objective === 'phase' ? copy.regretAxisPhase : copy.regretAxisWin}
        </text>
      </svg>

      <div className="pareto-detail">
        <div className="pareto-detail-row">
          <strong>{copy.paretoPointSummary(activePoint.leavesUsed, activePoint.sharePct.toFixed(1))}</strong>
          <span className="pareto-metric">
            {objective === 'phase'
              ? copy.paretoMetricPhase(
                  activePoint.objectiveRegret.toFixed(6),
                  activePoint.ptsRegret.toFixed(3),
                )
              : copy.paretoMetricWin(
                  activePoint.winRegretPp.toFixed(3),
                  activePoint.ptsRegret.toFixed(3),
                )}
          </span>
        </div>
        <p className="panel-footnote">{copy.paretoAllocation(activePoint.allocation)}</p>
      </div>
    </div>
  );
};

export const HandbookDrawer: React.FC<HandbookDrawerProps> = ({
  locale,
  mode,
  focusedRuleId,
  focusedWisdomId,
  researchInspectorEnabled,
  onToggleResearchInspector,
}) => {
  const [expandedRule, setExpandedRule] = useState<string | null>(focusedRuleId ?? 'rule_feed');
  const [wisdomFilter, setWisdomFilter] = useState<'ALL' | VerdictKey>('ALL');
  const copy = COPY[locale].handbook;
  const content = getHandbookContent(locale);

  const activeRuleId = focusedRuleId ?? expandedRule;

  if (mode === 'handbook') {
    const filteredWisdom =
      wisdomFilter === 'ALL'
        ? content.wisdom
        : content.wisdom.filter((w) => w.verdictKey === wisdomFilter);

    const filterKeys: Array<'ALL' | VerdictKey> = [
      'ALL',
      'confirmed',
      'refined',
      'conditional',
      'refuted',
    ];

    return (
      <div className="handbook-view">
        <div className="panel-card">
          <div className="panel-card-header">
            <h3>{copy.rulesHeading}</h3>
            <span className="status-chip status-chip--ready">F+Clean2</span>
          </div>
          <p className="panel-footnote">{copy.rulesSubtitle}</p>

          <div className="rule-accordion-list">
            {content.rules.map((rule) => {
              const isOpen = activeRuleId === rule.id;
              return (
                <div key={rule.id} className={`rule-card ${isOpen ? 'is-open' : ''}`}>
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
                    <span className="rule-chevron">{isOpen ? '-' : '+'}</span>
                  </button>

                  {isOpen && (
                    <div className="rule-card-body">
                      <p className="rule-headline">{rule.title}</p>
                      <dl className="rule-dl">
                        <dt>{copy.whenApplies}</dt>
                        <dd>{rule.condition}</dd>
                        <dt>{copy.action}</dt>
                        <dd>{rule.recommendation}</dd>
                        <dt>{copy.counterfactualEvidence}</dt>
                        <dd>{rule.counterfactualEvidence}</dd>
                        <dt>{copy.fullGameValidation}</dt>
                        <dd>{rule.fullGameEvidence}</dd>
                        <dt>{copy.exception}</dt>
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
            <h3>{copy.wisdomHeading}</h3>
          </div>
          <p className="panel-footnote">{copy.wisdomSubtitle}</p>

          <div className="filter-row">
            {filterKeys.map((key) => (
              <button
                key={key}
                type="button"
                className={`filter-chip ${wisdomFilter === key ? 'is-active' : ''}`}
                onClick={() => setWisdomFilter(key)}
              >
                {key === 'ALL' ? copy.filterAll : content.verdictFilterLabels[key]}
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
                  <span className={`verdict-badge verdict-badge--${item.verdictKey}`}>
                    {item.verdictLabel}
                  </span>
                </div>
                <div className="wisdom-stats">
                  <span>
                    {copy.pointsLabel} {item.ptsDelta}
                  </span>
                  <span>
                    {copy.winLabel} {item.winDelta}
                  </span>
                  <span>
                    {copy.statesLabel} {item.states}
                  </span>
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
      <ParetoChart locale={locale} />

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.confirmatoryHeading}</h3>
          <span className="status-chip status-chip--ready">{copy.confirmatoryChip}</span>
        </div>
        <p className="panel-footnote">{copy.confirmatorySubtitle}</p>

        <div className="results-list">
          {content.confirmatory.map((row) => (
            <div key={row.label} className={`result-row result-row--${row.tone}`}>
              <div className="result-label">{row.label}</div>
              <div className="result-metrics">
                <span>
                  {copy.marginLabel} <strong>{row.winMargin}</strong>
                </span>
                <span>
                  {copy.pointsLabel} {row.pts}
                </span>
                <span>
                  {copy.strictWinLabel} {row.strictWin}
                </span>
              </div>
            </div>
          ))}
        </div>

        <p className="panel-footnote">{copy.policyGapFootnote}</p>
      </div>

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.researchModeHeading}</h3>
        </div>
        <p className="panel-footnote">{copy.researchModeSubtitle}</p>
        <button
          type="button"
          className={`research-toggle-btn ${researchInspectorEnabled ? 'is-on' : ''}`}
          onClick={onToggleResearchInspector}
        >
          {researchInspectorEnabled ? copy.wannInspectorOn : copy.wannInspectorOff}
        </button>
      </div>
    </div>
  );
};

export default HandbookDrawer;
