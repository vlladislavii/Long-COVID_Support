import React, { useRef } from 'react';
import { View, Text, StyleSheet, PanResponder, DimensionValue } from 'react-native';

interface SymptomSliderProps {
  label: string;
  value: number; // 0 to 10
  onValueChange: (val: number) => void;
  minLabel: string;
  maxLabel: string;
}

export function SymptomSlider({ label, value, onValueChange, minLabel, maxLabel }: SymptomSliderProps) {
  const trackWidth = useRef(0);

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderGrant: (evt) => {
        handleTouch(evt.nativeEvent.locationX);
      },
      onPanResponderMove: (evt) => {
        handleTouch(evt.nativeEvent.locationX);
      },
    })
  ).current;

  const handleTouch = (x: number) => {
    if (trackWidth.current === 0) return;
    let newValue = (x / trackWidth.current) * 10;
    if (newValue < 0) newValue = 0;
    if (newValue > 10) newValue = 10;
    onValueChange(Math.round(newValue));
  };

  const fillWidth = `${(value / 10) * 100}%` as DimensionValue;

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.label}>{label}</Text>
        <Text style={styles.value}>{value}</Text>
      </View>
      
      <View 
        style={styles.track}
        onLayout={(e) => { trackWidth.current = e.nativeEvent.layout.width; }}
        {...panResponder.panHandlers}
      >
        <View style={[styles.fill, { width: fillWidth }]} />
        <View style={[styles.thumb, { left: fillWidth }]} />
      </View>
      
      <View style={styles.footer}>
        <Text style={styles.minMax}>{minLabel}</Text>
        <Text style={styles.minMax}>{maxLabel}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: '#F0F9F4',
    padding: 20,
    borderRadius: 16,
    marginVertical: 10,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 15,
  },
  label: {
    fontSize: 16,
    fontWeight: '600',
    color: '#1A3C2A',
  },
  value: {
    fontSize: 18,
    fontWeight: 'bold',
    color: '#2D8A4E',
  },
  track: {
    height: 12,
    backgroundColor: '#A8D5BA',
    borderRadius: 6,
    justifyContent: 'center',
    position: 'relative',
  },
  fill: {
    height: '100%',
    backgroundColor: '#2D8A4E',
    borderRadius: 6,
    position: 'absolute',
    left: 0,
  },
  thumb: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: '#FFFFFF',
    position: 'absolute',
    marginLeft: -12,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.2,
    shadowRadius: 4,
    elevation: 4,
    borderColor: '#2D8A4E',
    borderWidth: 2,
  },
  footer: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 15,
  },
  minMax: {
    fontSize: 12,
    color: '#4A6B5A',
  },
});
