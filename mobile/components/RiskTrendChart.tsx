import React, { useMemo } from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { Prediction } from '../services/api';
import { colors, radius, space, tabular, riskLevel, riskColor } from '../theme';

interface RiskTrendChartProps {
  predictions: Prediction[];
}

const PLOT_HEIGHT = 120;
const AXIS_GUTTER = 26;
/** Gridlines sit at the risk thresholds, matching the 48-hour forecast. */
const GUIDES = [0.7, 0.3];
/** Above this many readings the range is bucketed, so columns stay legible. */
const MAX_COLUMNS = 44;

/**
 * Collapses readings into at most MAX_COLUMNS buckets, keeping the WORST
 * reading in each. Averaging would flatten exactly the spikes this chart exists
 * to surface.
 *
 * Buckets by POSITION, not by wall-clock time: `predicted_at` is stamped with
 * server time at inference (inference.py), so a simulator run puts a dozen
 * forecasts inside a couple of minutes. Time-bucketing collapsed them all into
 * one column and the chart looked frozen.
 */
function bucket(values: number[]): number[] {
  if (values.length <= MAX_COLUMNS) return values;
  const out: number[] = [];
  for (let i = 0; i < MAX_COLUMNS; i++) {
    const start = Math.floor((i * values.length) / MAX_COLUMNS);
    const end = Math.max(start + 1, Math.floor(((i + 1) * values.length) / MAX_COLUMNS));
    out.push(Math.max(...values.slice(start, end)));
  }
  return out;
}

export function RiskTrendChart({ predictions }: RiskTrendChartProps) {
  const { columns, first, last, count } = useMemo(() => {
    // The API hands these back newest-first; a time series has to read forward.
    const points = predictions
      .map((p) => ({ t: new Date(p.predicted_at).getTime(), v: p.risk_12h ?? 0 }))
      .filter((p) => !isNaN(p.t))
      .sort((a, b) => a.t - b.t);

    return {
      columns: bucket(points.map((p) => p.v)),
      first: points[0]?.t,
      last: points[points.length - 1]?.t,
      count: points.length,
    };
  }, [predictions]);

  // Forecasts minutes apart need the clock; forecasts days apart need the date.
  const sameDay =
    first !== undefined &&
    last !== undefined &&
    new Date(first).toDateString() === new Date(last).toDateString();

  const stamp = (time: number) =>
    new Date(time).toLocaleString(
      undefined,
      sameDay
        ? { hour: '2-digit', minute: '2-digit' }
        : { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }
    );

  return (
    <View style={styles.card}>
      <View style={styles.head}>
        <Text style={styles.title}>Risk over time</Text>
        <Text style={styles.subtitle}>
          Your 12-hour risk at every forecast the model has run.
        </Text>
      </View>

      {count === 0 ? (
        <View style={styles.empty}>
          <Text style={styles.emptyText}>
            No forecasts yet. Each new prediction adds a bar here.
          </Text>
        </View>
      ) : (
        <>
          <View style={styles.plot}>
            {GUIDES.map((guide) => (
              <View key={guide} style={[styles.guide, { top: PLOT_HEIGHT * (1 - guide) }]} />
            ))}
            <View style={[styles.guide, styles.baseline, { top: PLOT_HEIGHT - 1 }]} />

            {GUIDES.map((guide) => (
              <Text
                key={guide}
                style={[styles.guideLabel, { top: PLOT_HEIGHT * (1 - guide) - 7 }]}
              >
                {guide * 100}
              </Text>
            ))}

            <View style={styles.columns}>
              {columns.map((value, index) => (
                <View key={index} style={styles.column}>
                  <View
                    style={{
                      // A 2px floor keeps a near-zero reading visible as a tick
                      // rather than vanishing into the baseline.
                      height: Math.max(value * PLOT_HEIGHT, 2),
                      borderRadius: 1.5,
                      backgroundColor: riskColor[riskLevel(value)],
                    }}
                  />
                </View>
              ))}
            </View>
          </View>

          <View style={styles.footer}>
            <Text style={styles.footerText}>
              {first !== undefined ? stamp(first) : ''}
              {last !== undefined && first !== last ? ` – ${stamp(last)}` : ''}
            </Text>
            <Text style={styles.footerText}>
              {count} forecast{count === 1 ? '' : 's'}
              {count > MAX_COLUMNS ? ', worst per bar' : ''}
            </Text>
          </View>
        </>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.card,
    padding: space.xl,
  },
  head: {
    gap: space.xs,
  },
  title: {
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: colors.text,
  },
  subtitle: {
    fontSize: 13,
    lineHeight: 17,
    color: colors.textMuted,
  },
  plot: {
    height: PLOT_HEIGHT,
    marginTop: 18,
  },
  guide: {
    position: 'absolute',
    left: 0,
    right: AXIS_GUTTER,
    height: 1,
    backgroundColor: colors.line,
  },
  baseline: {
    backgroundColor: colors.lineStrong,
  },
  guideLabel: {
    position: 'absolute',
    right: 0,
    fontSize: 10,
    color: colors.textDim,
    ...tabular,
  },
  columns: {
    position: 'absolute',
    left: 0,
    right: AXIS_GUTTER,
    top: 0,
    bottom: 0,
    flexDirection: 'row',
    alignItems: 'flex-end',
    gap: 2,
  },
  column: {
    flex: 1,
    justifyContent: 'flex-end',
  },
  footer: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: space.md,
    marginTop: space.md,
  },
  footerText: {
    fontSize: 11,
    color: colors.textDim,
    ...tabular,
  },
  empty: {
    paddingVertical: space.xxxl,
    alignItems: 'center',
  },
  emptyText: {
    fontSize: 14,
    lineHeight: 20,
    color: colors.textMuted,
    textAlign: 'center',
  },
});
