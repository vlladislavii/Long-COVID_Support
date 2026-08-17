import React, { useState } from 'react';
import {
  View,
  Text,
  ScrollView,
  TextInput,
  TouchableOpacity,
  Switch,
  StyleSheet,
  Alert,
  KeyboardAvoidingView,
  Platform,
} from 'react-native';
import { SymptomSlider } from '../../components/SymptomSlider';
import { useSymptoms } from '../../hooks/useSymptoms';

// Hardcoded for now — in a real app this comes from auth/context
const PATIENT_ID = 'f0f65e96-ba24-477a-8f6e-a639499916a5';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
  alertRed: '#C25050',
};

export default function SymptomsScreen() {
  const [fatigue, setFatigue] = useState(0);
  const [pain, setPain] = useState(0);
  const [brainFog, setBrainFog] = useState(0);
  const [pemEvent, setPemEvent] = useState(false);
  const [notes, setNotes] = useState('');

  const { submitSymptoms, isSubmitting, success } = useSymptoms();

  const handleSubmit = async () => {
    await submitSymptoms({
      patient_id: PATIENT_ID,
      fatigue,
      pain,
      brain_fog: brainFog,
      pem_event: pemEvent,
      notes: notes.trim() || undefined,
    });

    // Reset form
    setFatigue(0);
    setPain(0);
    setBrainFog(0);
    setPemEvent(false);
    setNotes('');

    Alert.alert(
      'Logged Successfully',
      'Your symptoms have been recorded. Thank you for contributing to your health profile.',
      [{ text: 'OK' }]
    );
  };

  return (
    <KeyboardAvoidingView
      style={{ flex: 1 }}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <ScrollView
        style={styles.container}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        {/* Header */}
        <Text style={styles.headerText}>
          How are you feeling today?
        </Text>
        <Text style={styles.subText}>
          Your daily check-in helps the AI learn your personal patterns.
        </Text>

        {/* Sliders */}
        <View style={styles.slidersCard}>
          <SymptomSlider
            label="Fatigue"
            value={fatigue}
            onValueChange={setFatigue}
            minLabel="Energised"
            maxLabel="Exhausted"
          />
          <View style={styles.divider} />
          <SymptomSlider
            label="Pain"
            value={pain}
            onValueChange={setPain}
            minLabel="No pain"
            maxLabel="Severe"
          />
          <View style={styles.divider} />
          <SymptomSlider
            label="Brain Fog"
            value={brainFog}
            onValueChange={setBrainFog}
            minLabel="Clear headed"
            maxLabel="Cannot concentrate"
          />
        </View>

        {/* PEM Toggle */}
        <View style={styles.pemCard}>
          <View style={styles.pemContent}>
            <Text style={styles.pemLabel}>
              I am currently experiencing a PEM crash
            </Text>
            <Text style={styles.pemSubtext}>
              Post-Exertional Malaise — a significant worsening of symptoms
            </Text>
          </View>
          <Switch
            value={pemEvent}
            onValueChange={setPemEvent}
            trackColor={{ false: COLORS.muted + '60', true: COLORS.alertRed + '40' }}
            thumbColor={pemEvent ? COLORS.alertRed : COLORS.muted}
            ios_backgroundColor={COLORS.muted + '40'}
          />
        </View>

        {/* Notes */}
        <View style={styles.notesCard}>
          <Text style={styles.notesLabel}>Notes (optional)</Text>
          <TextInput
            style={styles.notesInput}
            value={notes}
            onChangeText={setNotes}
            placeholder="Any additional context about how you feel..."
            placeholderTextColor={COLORS.bodyText + '80'}
            multiline
            numberOfLines={3}
            textAlignVertical="top"
          />
        </View>

        {/* Submit */}
        <TouchableOpacity
          style={[styles.submitButton, isSubmitting && styles.submitDisabled]}
          onPress={handleSubmit}
          disabled={isSubmitting}
          activeOpacity={0.8}
        >
          <Text style={styles.submitText}>
            {isSubmitting ? 'Saving...' : 'Log Symptoms'}
          </Text>
        </TouchableOpacity>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: COLORS.background,
  },
  content: {
    padding: 20,
    paddingBottom: 40,
  },
  headerText: {
    fontSize: 22,
    fontWeight: '700',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  subText: {
    fontSize: 14,
    color: COLORS.bodyText,
    marginTop: 6,
    marginBottom: 24,
    lineHeight: 20,
    letterSpacing: 0.2,
  },
  slidersCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 24,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  divider: {
    height: 1,
    backgroundColor: COLORS.muted + '30',
    marginVertical: 20,
  },
  pemCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginTop: 16,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
    borderWidth: 1,
    borderColor: COLORS.muted + '30',
  },
  pemContent: {
    flex: 1,
    marginRight: 16,
  },
  pemLabel: {
    fontSize: 15,
    fontWeight: '600',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  pemSubtext: {
    fontSize: 12,
    color: COLORS.bodyText,
    marginTop: 4,
    lineHeight: 16,
  },
  notesCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginTop: 16,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  notesLabel: {
    fontSize: 14,
    fontWeight: '600',
    color: COLORS.darkText,
    marginBottom: 10,
    letterSpacing: 0.2,
  },
  notesInput: {
    backgroundColor: COLORS.lightGreenBg,
    borderRadius: 12,
    padding: 14,
    fontSize: 14,
    color: COLORS.darkText,
    minHeight: 80,
    borderWidth: 1,
    borderColor: COLORS.muted + '40',
    lineHeight: 20,
  },
  submitButton: {
    backgroundColor: COLORS.primary,
    paddingVertical: 16,
    borderRadius: 14,
    alignItems: 'center',
    marginTop: 24,
    shadowColor: COLORS.primary,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.25,
    shadowRadius: 8,
    elevation: 4,
  },
  submitDisabled: {
    opacity: 0.6,
  },
  submitText: {
    color: COLORS.white,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
});
