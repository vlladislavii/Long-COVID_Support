import React from 'react';
import { View, Text, StyleSheet } from 'react-native';

interface ForecastChartProps {
  risk12h: number;
  risk24h: number;
  risk48h: number;
  uncertainty: number;
}

export function ForecastChart({ risk12h, risk24h, risk48h, uncertainty }: ForecastChartProps) {
  const renderBar = (value: number, label: string) => {
    const heightPercentage = `${value * 100}%`;
    
    // Ensure uncertainty band stays within 0-100% bounds relative to the full track
    // The uncertainty is added and subtracted from the value
    const topLimit = Math.min(value + uncertainty, 1);
    const bottomLimit = Math.max(value - uncertainty, 0);
    const bandHeight = `${(topLimit - bottomLimit) * 100}%`;
    const bandBottom = `${bottomLimit * 100}%`;
    
    return (
      <View style={styles.barContainer}>
        <Text style={styles.valueText}>{(value * 100).toFixed(1)}%</Text>
        <View style={styles.barTrack}>
          {/* Uncertainty band */}
          <View style={[
            styles.uncertaintyBand, 
            { 
              height: bandHeight,
              bottom: bandBottom 
            }
          ]} />
          {/* Main bar */}
          <View style={[styles.barFill, { height: heightPercentage }]} />
        </View>
        <Text style={styles.labelText}>{label}</Text>
      </View>
    );
  };

  return (
    <View style={styles.container}>
      {renderBar(risk12h, '12h')}
      {renderBar(risk24h, '24h')}
      {renderBar(risk48h, '48h')}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    justifyContent: 'space-around',
    alignItems: 'flex-end',
    height: 250,
    backgroundColor: '#F0F9F4',
    padding: 20,
    borderRadius: 16,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
    marginVertical: 10,
  },
  barContainer: {
    alignItems: 'center',
    height: '100%',
    justifyContent: 'flex-end',
    width: 60,
  },
  barTrack: {
    width: 40,
    height: 150,
    backgroundColor: '#A8D5BA',
    borderRadius: 8,
    marginVertical: 10,
    overflow: 'hidden',
    position: 'relative',
    justifyContent: 'flex-end',
  },
  barFill: {
    width: '100%',
    backgroundColor: '#2D8A4E',
    position: 'absolute',
    bottom: 0,
    borderTopLeftRadius: 8,
    borderTopRightRadius: 8,
  },
  uncertaintyBand: {
    width: '100%',
    backgroundColor: 'rgba(212, 160, 23, 0.5)',
    position: 'absolute',
    zIndex: 10,
  },
  valueText: {
    color: '#1A3C2A',
    fontWeight: 'bold',
    fontSize: 14,
  },
  labelText: {
    color: '#4A6B5A',
    fontSize: 14,
    fontWeight: '500',
  }
});
