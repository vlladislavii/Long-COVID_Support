import React, { useState } from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  ScrollView,
  KeyboardAvoidingView,
  Platform,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useAuth } from '../hooks/useAuth';
import { colors, radius, space } from '../theme';

export default function LoginScreen() {
  const { login, register } = useAuth();
  const [isLoginMode, setIsLoginMode] = useState(true);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [age, setAge] = useState('');
  const [sex, setSex] = useState('female');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const handleSubmit = async () => {
    setErrorMsg('');

    if (username.length < 3) {
      setErrorMsg('Username must be at least 3 characters.');
      return;
    }
    if (password.length < 6) {
      setErrorMsg('Password must be at least 6 characters.');
      return;
    }

    if (!isLoginMode) {
      const parsedAge = parseInt(age);
      if (isNaN(parsedAge) || parsedAge < 1 || parsedAge > 120) {
        setErrorMsg('Please enter a valid age between 1 and 120.');
        return;
      }
    }

    setLoading(true);
    try {
      if (isLoginMode) {
        await login(username, password);
      } else {
        await register(username, password, parseInt(age), sex);
      }
    } catch (e: any) {
      if (!e.response) {
        setErrorMsg('Cannot reach the server. Is the backend running?');
      } else if (e.response.status === 422) {
        setErrorMsg('Invalid input format. Please check your details.');
      } else {
        setErrorMsg(
          e.response.data?.detail ||
            'Error during authentication. Please check your credentials.'
        );
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <SafeAreaView style={styles.safe}>
      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      >
        <ScrollView
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
          showsVerticalScrollIndicator={false}
        >
          <Text style={styles.brandName}>Long-COVID Support</Text>

          <View style={styles.intro}>
            <Text style={styles.title}>
              {isLoginMode ? 'Welcome back' : 'Create your profile'}
            </Text>
            <Text style={styles.subtitle}>
              {isLoginMode
                ? "Sign in to see today's forecast and log how you feel."
                : 'Age and sex let the model calibrate your personal baseline.'}
            </Text>
          </View>

          {errorMsg ? (
            <View style={styles.notice}>
              <Text style={styles.noticeText}>{errorMsg}</Text>
            </View>
          ) : null}

          <View style={styles.form}>
            <View style={styles.field}>
              <Text style={styles.fieldLabel}>USERNAME</Text>
              <TextInput
                style={styles.input}
                placeholder="your username"
                placeholderTextColor={colors.textDim}
                value={username}
                onChangeText={setUsername}
                autoCapitalize="none"
                autoCorrect={false}
              />
            </View>

            <View style={styles.field}>
              <Text style={styles.fieldLabel}>PASSWORD</Text>
              <View style={styles.inputRow}>
                <TextInput
                  style={styles.inputRowField}
                  placeholder="at least 6 characters"
                  placeholderTextColor={colors.textDim}
                  value={password}
                  onChangeText={setPassword}
                  secureTextEntry={!showPassword}
                  autoCapitalize="none"
                />
                <TouchableOpacity
                  onPress={() => setShowPassword((value) => !value)}
                  activeOpacity={0.7}
                  hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                >
                  <Text style={styles.inputAction}>{showPassword ? 'Hide' : 'Show'}</Text>
                </TouchableOpacity>
              </View>
            </View>

            {!isLoginMode && (
              <>
                <View style={styles.field}>
                  <Text style={styles.fieldLabel}>AGE</Text>
                  <TextInput
                    style={styles.input}
                    placeholder="34"
                    placeholderTextColor={colors.textDim}
                    keyboardType="number-pad"
                    value={age}
                    onChangeText={setAge}
                  />
                </View>

                <View style={styles.field}>
                  <Text style={styles.fieldLabel}>SEX</Text>
                  <View style={styles.segmented}>
                    {['female', 'male'].map((option) => {
                      const selected = sex === option;
                      return (
                        <TouchableOpacity
                          key={option}
                          style={[styles.segment, selected && styles.segmentSelected]}
                          onPress={() => setSex(option)}
                          activeOpacity={0.7}
                          accessibilityRole="button"
                          accessibilityState={{ selected }}
                        >
                          <Text
                            style={[
                              styles.segmentText,
                              selected && styles.segmentTextSelected,
                            ]}
                          >
                            {option === 'female' ? 'Female' : 'Male'}
                          </Text>
                        </TouchableOpacity>
                      );
                    })}
                  </View>
                </View>
              </>
            )}

            <TouchableOpacity
              style={[styles.button, loading && styles.buttonDisabled]}
              onPress={handleSubmit}
              disabled={loading}
              activeOpacity={0.8}
            >
              {loading ? (
                <ActivityIndicator color={colors.onAccent} />
              ) : (
                <Text style={styles.buttonText}>
                  {isLoginMode ? 'Sign in' : 'Create account'}
                </Text>
              )}
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.toggle}
              onPress={() => {
                setIsLoginMode(!isLoginMode);
                setErrorMsg('');
              }}
              activeOpacity={0.7}
            >
              <Text style={styles.toggleText}>
                {isLoginMode ? 'No account yet?' : 'Already registered?'}
              </Text>
              <Text style={styles.toggleAction}>
                {isLoginMode ? 'Create one' : 'Sign in'}
              </Text>
            </TouchableOpacity>
          </View>

          <View style={styles.footer}>
            <Text style={styles.footerText}>Research tool — not a medical device</Text>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: colors.background,
  },
  flex: {
    flex: 1,
  },
  content: {
    flexGrow: 1,
    paddingHorizontal: space.xxl,
    paddingTop: 56,
    paddingBottom: space.xxxl,
  },
  brandName: {
    fontSize: 15,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: colors.text,
  },
  intro: {
    gap: space.sm,
    marginTop: 40,
  },
  title: {
    fontSize: 30,
    fontWeight: '700',
    letterSpacing: -0.8,
    lineHeight: 34,
    color: colors.text,
  },
  subtitle: {
    fontSize: 15,
    lineHeight: 22,
    color: colors.textMuted,
  },
  notice: {
    backgroundColor: colors.noticeSurface,
    borderWidth: 1,
    borderColor: colors.noticeBorder,
    borderRadius: radius.input,
    paddingVertical: 13,
    paddingHorizontal: 14,
    marginTop: space.xxl,
  },
  noticeText: {
    fontSize: 13,
    lineHeight: 19,
    color: colors.noticeText,
  },
  form: {
    gap: space.lg,
    marginTop: space.xxl + 8,
  },
  field: {
    gap: space.sm,
  },
  fieldLabel: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.9,
    color: colors.textFaint,
  },
  input: {
    height: 52,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.input,
    paddingHorizontal: space.lg,
    fontSize: 15,
    color: colors.text,
  },
  inputRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.md,
    height: 52,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.input,
    paddingHorizontal: space.lg,
  },
  inputRowField: {
    flex: 1,
    height: '100%',
    fontSize: 15,
    color: colors.text,
  },
  inputAction: {
    fontSize: 13,
    fontWeight: '600',
    color: colors.textMuted,
  },
  segmented: {
    flexDirection: 'row',
    gap: space.xs,
    backgroundColor: colors.inset,
    borderRadius: radius.input,
    padding: space.xs,
  },
  segment: {
    flex: 1,
    height: 44,
    borderRadius: 9,
    alignItems: 'center',
    justifyContent: 'center',
  },
  segmentSelected: {
    backgroundColor: colors.low,
  },
  segmentText: {
    fontSize: 15,
    fontWeight: '500',
    color: colors.textMuted,
  },
  segmentTextSelected: {
    fontWeight: '700',
    color: colors.onAccent,
  },
  button: {
    height: 52,
    borderRadius: radius.input,
    backgroundColor: colors.low,
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 6,
  },
  buttonDisabled: {
    opacity: 0.7,
  },
  buttonText: {
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: 0.1,
    color: colors.onAccent,
  },
  toggle: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    paddingVertical: 4,
  },
  toggleText: {
    fontSize: 14,
    color: colors.textMuted,
  },
  toggleAction: {
    fontSize: 14,
    fontWeight: '600',
    color: colors.low,
  },
  footer: {
    alignItems: 'center',
    marginTop: 'auto',
    paddingTop: space.xxxl,
  },
  footerText: {
    fontSize: 12,
    color: colors.textDim,
  },
});
