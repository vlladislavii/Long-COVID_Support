import React from 'react';
import { View, Text, StyleSheet } from 'react-native';

interface ShapChartProps {
  shapValues: Record<string, number>;
}

export function ShapChart({ shapValues }: ShapChartProps) {
  // Sort features by absolute value, highest first
  const sortedFeatures = Object.entries(shapValues)
    .sort(([, a], [, b]) => Math.abs(b) - Math.abs(a));
    
  // Find max value to normalize bar widths
  const maxValue = Math.max(...sortedFeatures.map(([, val]) => Math.abs(val)), 1);

  const formatLabel = (key: string) => {
    return key
      .split('_')
      .map(word => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Feature Importance</Text>
      {sortedFeatures.map(([key, value]) => {
        // The value is already a percentage (0-100), so use it directly for the width
        const widthPercentage = `${Math.abs(value)}%`;
        const isPositive = value >= 0;
        return (
          <View key={key} style={styles.row}>
            <Text style={styles.label} numberOfLines={1}>
              {formatLabel(key)}
            </Text>
            <View style={styles.barTrack}>
              <View 
                style={[
                  styles.bar, 
                  { 
                    width: widthPercentage,
                    backgroundColor: isPositive ? '#2D8A4E' : '#C25050'
                  }
                ]} 
              />
            </View>
            <Text style={styles.valueText}>{value.toFixed(1)}%</Text>
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: '#FFFFFF',
    padding: 20,
    borderRadius: 16,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
    marginVertical: 10,
  },
  title: {
    color: '#1A3C2A',
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 16,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 12,
  },
  label: {
    flex: 2,
    color: '#4A6B5A',
    fontSize: 14,
    fontWeight: '500',
    paddingRight: 8,
  },
  barTrack: {
    flex: 3,
    height: 12,
    backgroundColor: '#F5F5F5',
    borderRadius: 6,
    overflow: 'hidden',
    justifyContent: 'center',
  },
  bar: {
    height: '100%',
    borderRadius: 6,
  },
  valueText: {
    flex: 1,
    textAlign: 'right',
    color: '#1A3C2A',
    fontSize: 12,
    fontWeight: '600',
    paddingLeft: 8,
  }
});
