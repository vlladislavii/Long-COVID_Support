import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { colors, space, tabular } from '../theme';

interface ShapChartProps {
  shapValues: Record<string, number>;
}

/**
 * Ranked signal influence.
 *
 * The backend computes these as perturbation importance — the ABSOLUTE change
 * in the model logit when a channel is zeroed (see inference.py `_compute_shap`)
 * — then normalises them so they sum to 100. They therefore carry magnitude
 * only, never direction, so this is a ranking rather than a diverging chart, and
 * the bars use a neutral mark so the risk colours stay reserved for risk.
 */
export function ShapChart({ shapValues }: ShapChartProps) {
  const sorted = Object.entries(shapValues).sort(
    ([, a], [, b]) => Math.abs(b) - Math.abs(a)
  );

  // Bars are scaled against the strongest signal, so the ranking stays readable
  // even when influence is spread evenly across a dozen channels.
  const max = Math.max(...sorted.map(([, value]) => Math.abs(value)), 0.01);

  return (
    <View style={styles.container}>
      {sorted.map(([key, value]) => {
        const magnitude = Math.abs(value);
        return (
          <View key={key} style={styles.row}>
            <Text style={styles.label} numberOfLines={1}>
              {key}
            </Text>
            <View style={styles.track}>
              <View style={[styles.bar, { flex: magnitude }]} />
              <View style={{ flex: Math.max(max - magnitude, 0) }} />
            </View>
            <Text style={styles.value}>{magnitude.toFixed(1)}%</Text>
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    gap: space.sm,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.sm,
    height: 22,
  },
  label: {
    width: 120,
    fontSize: 12,
    fontWeight: '500',
    color: colors.textMuted,
  },
  track: {
    flex: 1,
    flexDirection: 'row',
    height: 10,
    backgroundColor: colors.inset,
    borderRadius: 5,
    overflow: 'hidden',
  },
  bar: {
    height: '100%',
    backgroundColor: colors.chartMark,
    borderRadius: 5,
  },
  value: {
    width: 42,
    textAlign: 'right',
    fontSize: 11,
    fontWeight: '600',
    color: colors.textMuted,
    ...tabular,
  },
});
