import React, { useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, StyleSheet, ActivityIndicator } from 'react-native';
import { useAuth } from '../hooks/useAuth';
import { SafeAreaView } from 'react-native-safe-area-context';

export default function LoginScreen() {
  const { login, register } = useAuth();
  const [isLoginMode, setIsLoginMode] = useState(true);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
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
        setErrorMsg('Network Error: Cannot connect to the server. Is the backend running?');
      } else if (e.response.status === 422) {
        setErrorMsg('Invalid input format. Please check your details.');
      } else {
        setErrorMsg(e.response.data?.detail || 'Error during authentication. Please check your credentials.');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <Text style={styles.title}>{isLoginMode ? 'Welcome Back' : 'Register'}</Text>
      <Text style={styles.subtitle}>
        {isLoginMode ? 'Enter your credentials to continue' : 'Enter your details to register'}
      </Text>

      {errorMsg ? (
        <Text style={styles.errorText}>{errorMsg}</Text>
      ) : null}

      <View style={styles.form}>
        <TextInput
          style={styles.input}
          placeholder="Username"
          value={username}
          onChangeText={setUsername}
          autoCapitalize="none"
        />
        <TextInput
          style={styles.input}
          placeholder="Password"
          value={password}
          onChangeText={setPassword}
          secureTextEntry
        />

        {!isLoginMode && (
          <>
            <TextInput
              style={styles.input}
              placeholder="Age"
              keyboardType="number-pad"
              value={age}
              onChangeText={setAge}
            />
            
            <View style={styles.segmentedControl}>
              <TouchableOpacity
                style={[styles.segmentButton, sex === 'female' && styles.segmentActive]}
                onPress={() => setSex('female')}
              >
                <Text style={[styles.segmentText, sex === 'female' && styles.segmentTextActive]}>Female</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.segmentButton, sex === 'male' && styles.segmentActive]}
                onPress={() => setSex('male')}
              >
                <Text style={[styles.segmentText, sex === 'male' && styles.segmentTextActive]}>Male</Text>
              </TouchableOpacity>
            </View>
          </>
        )}

        <TouchableOpacity style={styles.button} onPress={handleSubmit} disabled={loading}>
          {loading ? (
            <ActivityIndicator color="#fff" />
          ) : (
            <Text style={styles.buttonText}>{isLoginMode ? 'Login' : 'Register'}</Text>
          )}
        </TouchableOpacity>

        <TouchableOpacity onPress={() => setIsLoginMode(!isLoginMode)}>
          <Text style={styles.toggleText}>
            {isLoginMode ? 'Need a new ID? Register here.' : 'Already have an ID? Login here.'}
          </Text>
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    padding: 24,
    justifyContent: 'center',
    backgroundColor: '#F5F5F5',
  },
  title: {
    fontSize: 28,
    fontWeight: '700',
    color: '#1A3C2A',
    marginBottom: 8,
  },
  subtitle: {
    fontSize: 16,
    color: '#4A6B5A',
    marginBottom: 32,
  },
  form: {
    gap: 16,
  },
  input: {
    backgroundColor: '#fff',
    padding: 16,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#E0E0E0',
    fontSize: 16,
  },
  button: {
    backgroundColor: '#2D8A4E',
    padding: 16,
    borderRadius: 8,
    alignItems: 'center',
    marginTop: 8,
  },
  buttonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
  toggleText: {
    color: '#2D8A4E',
    textAlign: 'center',
    marginTop: 16,
    fontSize: 14,
  },
  errorText: {
    color: '#C25050',
    backgroundColor: '#FDECEC',
    padding: 12,
    borderRadius: 8,
    marginBottom: 16,
    overflow: 'hidden',
    textAlign: 'center',
  },
  segmentedControl: {
    flexDirection: 'row',
    backgroundColor: '#E0E0E0',
    borderRadius: 8,
    padding: 4,
  },
  segmentButton: {
    flex: 1,
    paddingVertical: 12,
    alignItems: 'center',
    borderRadius: 6,
  },
  segmentActive: {
    backgroundColor: '#fff',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.1,
    shadowRadius: 2,
    elevation: 2,
  },
  segmentText: {
    color: '#4A6B5A',
    fontWeight: '500',
  },
  segmentTextActive: {
    color: '#1A3C2A',
    fontWeight: '600',
  }
});
