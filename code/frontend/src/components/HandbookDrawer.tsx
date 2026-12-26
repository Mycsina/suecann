import React, { useState } from 'react';
import { getHandbookContent, type VerdictKey } from '../data/handbookData';
import { summarizePlayLog, type PlayLogDealRecord } from '../data/playLog';
import { COPY, type Locale } from '../i18n';

export type RemoteShareStatus = 'idle' | 'shared' | 'failed' | 'rejected';
export type LocalStorageNotice = 'saveFailed' | 'clearFailed' | null;

interface HandbookDrawerProps {
  locale: Locale;
  mode: 'handbook' | 'research';
  focusedRuleId: string | null;
  focusedWisdomId: string | null;
  researchInspectorEnabled: boolean;
  onToggleResearchInspector: () => void;
  playLog: PlayLogDealRecord[];
  loggingEnabled: boolean;
  onToggleLogging: (enabled: boolean) => void;
  remoteSharingEnabled: boolean;
  onToggleRemoteSharing: (enabled: boolean) => void;
  remoteShareStatus: RemoteShareStatus;
  localStorageNotice: LocalStorageNotice;
  onExportPlayLog: () => void;
  onClearPlayLog: () => void;
}

const ParetoChart: React.FC<{ locale: Locale }> = ({ locale }) => {
  const [metric, setMetric] = useState<'win' | 'points'>('win');
  const [selectedRules, setSelectedRules] = useState<number>(8);
  const copy = COPY[locale].handbook;
  const series = getHandbookContent(locale).pareto;
  const activePoint = series.find((pt) => pt.rules === selectedRules) ?? series[3];

  const width = 340;
  const height = 165;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const yValues = series.map((pt) => (metric === 'win' ? pt.winRegretPp : pt.ptsRegret));
  const yMin = Math.min(...yValues) * 0.94;
  const yMax = Math.max(...yValues) * 1.04;

  const xPos = (rules: number) => padL + (rules / 32) * innerW;
  const yPos = (val: number) => padT + ((yMax - val) / (yMax - yMin || 1)) * innerH;

  const pathD = series
    .map((pt, idx) => {
      const val = metric === 'win' ? pt.winRegretPp : pt.ptsRegret;
      return `${idx === 0 ? 'M' : 'L'} ${xPos(pt.rules).toFixed(1)} ${yPos(val).toFixed(1)}`;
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
            aria-selected={metric === 'win'}
            className={metric === 'win' ? 'is-active' : ''}
            onClick={() => setMetric('win')}
          >
            {copy.winOnly}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={metric === 'points'}
            className={metric === 'points' ? 'is-active' : ''}
            onClick={() => setMetric('points')}
          >
            {copy.earlyAndLate}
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
                {labelVal.toFixed(2)}
              </text>
            </g>
          );
        })}

        {[0, 8, 16, 24, 32].map((tick) => (
          <text
            key={tick}
            x={xPos(tick)}
            y={height - 6}
            textAnchor="middle"
            className="pareto-axis-label"
          >
            {tick}
          </text>
        ))}

        <path d={pathD} className="pareto-line" fill="none" />

        {series.map((pt) => {
          const val = metric === 'win' ? pt.winRegretPp : pt.ptsRegret;
          const cx = xPos(pt.rules);
          const cy = yPos(val);
          const isSelected = pt.rules === activePoint.rules;
          return (
            <g
              key={pt.rules}
              className="pareto-point"
              onClick={() => setSelectedRules(pt.rules)}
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
          {copy.rulesAxis}
        </text>
        <text x={6} y={11} className="pareto-caption">
          {metric === 'win' ? copy.costAxisWin : copy.costAxisPoints}
        </text>
      </svg>

      <div className="pareto-detail">
        <div className="pareto-detail-row">
          <strong>{copy.paretoPointSummary(activePoint.rules, String(activePoint.sharePct))}</strong>
          <span className="pareto-metric">
            {metric === 'win'
              ? copy.paretoMetricWin(activePoint.winRegretPp.toFixed(2))
              : copy.paretoMetricPoints(activePoint.ptsRegret.toFixed(2))}
          </span>
        </div>
        <p className="panel-footnote">{copy.paretoFocus(activePoint.focus)}</p>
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
  playLog,
  loggingEnabled,
  onToggleLogging,
  remoteSharingEnabled,
  onToggleRemoteSharing,
  remoteShareStatus,
  localStorageNotice,
  onExportPlayLog,
  onClearPlayLog,
}) => {
  const [expandedRule, setExpandedRule] = useState<string | null>(focusedRuleId ?? 'rule_feed');
  const [wisdomFilter, setWisdomFilter] = useState<'ALL' | VerdictKey>('ALL');
  const [exportedLog, setExportedLog] = useState(false);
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
            <span className="status-chip status-chip--ready">{copy.rulesChip}</span>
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
                    <span className="rule-num">{rule.number}</span>
                    <span className="rule-title-block">
                      <strong>{rule.shortLabel}</strong>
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
                        <dt>{copy.whyItWorks}</dt>
                        <dd>{rule.whyItWorks}</dd>
                        <dt>{copy.watchOut}</dt>
                        <dd>{rule.watchOut}</dd>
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
                  <span className="wisdom-id">{item.number}.</span>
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
                </div>
                <p className="wisdom-summary">{item.summary}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const logCopy = COPY[locale].playLog;
  const logSummary = summarizePlayLog(playLog);
  const formatLocale = locale === 'pt' ? 'pt-PT' : 'en';
  const numbers = new Intl.NumberFormat(formatLocale, { maximumFractionDigits: 1 });
  const percentages = new Intl.NumberFormat(formatLocale, {
    style: 'percent',
    maximumFractionDigits: 1,
  });
  const formatRate = (rate: number | null) =>
    rate === null ? logCopy.unavailable : percentages.format(rate / 100);
  const mostSkippedRule = content.rules.find((rule) => rule.id === logSummary.topRuleMistake?.ruleId);
  const logMetrics = [
    { label: logCopy.dealsLogged, value: numbers.format(logSummary.totalDeals) },
    { label: logCopy.neuralPartner, value: numbers.format(logSummary.neuralPartnerDeals) },
    { label: logCopy.neuralPartnerWinRate, value: formatRate(logSummary.neuralPartnerWinRate) },
    {
      label: logCopy.averagePoints,
      value: logSummary.averageTeamPoints === null
        ? logCopy.unavailable
        : numbers.format(logSummary.averageTeamPoints),
    },
    { label: logCopy.matchedNeural, value: formatRate(logSummary.aiAgreementPercentage) },
  ];

  return (
    <div className="research-view">
      <section className="panel-card" aria-labelledby="play-log-heading">
        <h3 id="play-log-heading">{logCopy.title}</h3>
        <label className="play-log-toggle">
          <input
            type="checkbox"
            checked={loggingEnabled}
            onChange={(event) => onToggleLogging(event.target.checked)}
            aria-describedby="play-log-privacy"
          />
          {logCopy.saveDeals}
        </label>
        <label className="play-log-toggle">
          <input
            type="checkbox"
            checked={remoteSharingEnabled}
            onChange={(event) => onToggleRemoteSharing(event.target.checked)}
            aria-describedby="play-log-privacy"
          />
          {logCopy.shareDeals}
        </label>
        <p id="play-log-privacy" className="panel-footnote">{logCopy.privacy}</p>
        <div className="panel-footnote" role="status">
          {remoteShareStatus !== 'idle' && <div>{logCopy.sharingStatus[remoteShareStatus]}</div>}
          {localStorageNotice && <div>{logCopy.storageNotice[localStorageNotice]}</div>}
        </div>

        {playLog.length === 0 ? (
          <p className="panel-empty">{logCopy.empty}</p>
        ) : (
          <dl className="play-log-metrics">
            {logMetrics.map(({ label, value }) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
            {mostSkippedRule && (
              <div className="play-log-rule">
                <dt>{logCopy.mostSkippedRule}</dt>
                <dd>{mostSkippedRule.title}</dd>
              </div>
            )}
          </dl>
        )}

        <div className="play-log-actions">
          <button
            type="button"
            className="research-toggle-btn is-on"
            disabled={playLog.length === 0}
            onClick={() => {
              onExportPlayLog();
              setExportedLog(true);
            }}
          >
            {logCopy.exportLog}
          </button>
          <button
            type="button"
            className="research-toggle-btn"
            disabled={playLog.length === 0}
            onClick={() => {
              onClearPlayLog();
              setExportedLog(false);
            }}
          >
            {logCopy.clearLog}
          </button>
          <span className="panel-footnote" role="status">
            {exportedLog ? logCopy.exported : ''}
          </span>
        </div>
      </section>

      <ParetoChart locale={locale} />

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.resultsHeading}</h3>
          <span className="status-chip status-chip--ready">{copy.resultsChip}</span>
        </div>
        <p className="panel-footnote">{copy.resultsSubtitle}</p>

        <div className="results-list">
          {content.matchups.map((row) => (
            <div key={row.label} className={`result-row result-row--${row.tone}`}>
              <div className="result-label">{row.label}</div>
              <div className="result-metrics">
                <span>
                  {copy.winMarginLabel} <strong>{row.winMargin}</strong>
                </span>
                <span>
                  {copy.pointsPerDealLabel} {row.pts}
                </span>
              </div>
            </div>
          ))}
        </div>

        <p className="panel-footnote">{copy.policyGapFootnote}</p>
      </div>

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.extraToolsHeading}</h3>
        </div>
        <p className="panel-footnote">{copy.extraToolsSubtitle}</p>
        <button
          type="button"
          className={`research-toggle-btn ${researchInspectorEnabled ? 'is-on' : ''}`}
          onClick={onToggleResearchInspector}
        >
          {researchInspectorEnabled ? copy.inspectorOn : copy.inspectorOff}
        </button>
      </div>
    </div>
  );
};

export default HandbookDrawer;
