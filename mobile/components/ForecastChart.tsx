import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { colors, radius, space, tabular, riskLevel, riskColor } from '../theme';

interface ForecastChartProps {
  risk12h: number;
  risk24h: number;
  risk48h: number;
  uncertainty: number;
}

const PLOT_HEIGHT = 150;
const BAR_WIDTH = 46;
/** Gridlines sit at the risk thresholds, so bar height reads against them. */
const GUIDES = [0.7, 0.3];

export function ForecastChart({
  risk12h,
  risk24h,
  risk48h,
  uncertainty,
}: ForecastChartProps) {
  const series = [
    { label: '12h', value: risk12h },
    { label: '24h', value: risk24h },
    { label: '48h', value: risk48h },
  ];

  return (
    <View style={styles.container}>
      <View style={styles.row}>
        {series.map((point) => (
          <Text key={point.label} style={styles.value}>
            {(point.value * 100).toFixed(1)}%
          </Text>
        ))}
      </View>

      <View style={styles.plot}>
        {GUIDES.map((guide) => (
          <View
            key={guide}
            style={[styles.guide, { top: PLOT_HEIGHT * (1 - guide) }]}
          />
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

        <View style={styles.bars}>
          {series.map((point) => {
            const clamped = Math.min(Math.max(point.value, 0), 1);
            const bandLow = Math.max(clamped - uncertainty, 0);
            const bandHigh = Math.min(clamped + uncertainty, 1);
            return (
              <View key={point.label} style={styles.barColumn}>
                <View style={styles.track}>
                  <View
                    style={[
                      styles.fill,
                      {
                        height: clamped * PLOT_HEIGHT,
                        backgroundColor: riskColor[riskLevel(clamped)],
                      },
                    ]}
                  />
                  <View
                    style={[
                      styles.band,
                      {
                        bottom: bandLow * PLOT_HEIGHT,
                        height: (bandHigh - bandLow) * PLOT_HEIGHT,
                      },
                    ]}
                  />
                </View>
              </View>
            );
          })}
        </View>
      </View>

      <View style={styles.row}>
        {series.map((point) => (
          <Text key={point.label} style={styles.label}>
            {point.label}
          </Text>
        ))}
      </View>
    </View>
  );
}

/** Leaves room for the gridline numbers down the right edge. */
const AXIS_GUTTER = 26;

const styles = StyleSheet.create({
  container: {
    gap: space.sm,
  },
  row: {
    flexDirection: 'row',
    paddingRight: AXIS_GUTTER,
  },
  value: {
    flex: 1,
    textAlign: 'center',
    fontSize: 13,
    fontWeight: '700',
    color: colors.text,
    ...tabular,
  },
  label: {
    flex: 1,
    textAlign: 'center',
    fontSize: 12,
    fontWeight: '500',
    color: colors.textMuted,
  },
  plot: {
    height: PLOT_HEIGHT,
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
  bars: {
    position: 'absolute',
    left: 0,
    right: AXIS_GUTTER,
    top: 0,
    bottom: 0,
    flexDirection: 'row',
  },
  barColumn: {
    flex: 1,
    alignItems: 'center',
  },
  track: {
    width: BAR_WIDTH,
    height: PLOT_HEIGHT,
    backgroundColor: colors.inset,
    borderRadius: radius.chip,
    overflow: 'hidden',
    justifyContent: 'flex-end',
  },
  fill: {
    width: '100%',
    borderTopLeftRadius: 6,
    borderTopRightRadius: 6,
  },
  // Model uncertainty, drawn over the bar as a pale band with hairline caps.
  band: {
    position: 'absolute',
    left: 0,
    right: 0,
    backgroundColor: 'rgba(233, 239, 235, 0.13)',
    borderTopWidth: 1,
    borderBottomWidth: 1,
    borderColor: 'rgba(233, 239, 235, 0.34)',
  },
});
