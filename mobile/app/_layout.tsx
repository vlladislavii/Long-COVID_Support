import { Stack, useRouter, useSegments } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { AuthProvider, useAuth } from '../hooks/useAuth';
import { useEffect } from 'react';
import { View, ActivityIndicator } from 'react-native';
import { colors } from '../theme';

function RootLayoutNav() {
  const { patientId, isLoading } = useAuth();
  const segments = useSegments();
  const router = useRouter();

  useEffect(() => {
    if (isLoading) return;

    const inAuthGroup = segments[0] === '(tabs)';

    if (!patientId && inAuthGroup) {
      // Redirect to login if not authenticated and trying to access tabs
      router.replace('/login');
    } else if (patientId && !inAuthGroup) {
      // Redirect to tabs if authenticated and on login screen
      router.replace('/(tabs)');
    }
  }, [patientId, isLoading, segments]);

  if (isLoading) {
    return (
      <View
        style={{
          flex: 1,
          justifyContent: 'center',
          alignItems: 'center',
          backgroundColor: colors.background,
        }}
      >
        <ActivityIndicator size="large" color={colors.low} />
      </View>
    );
  }

  return (
    <Stack
      screenOptions={{
        headerShown: false,
        contentStyle: { backgroundColor: colors.background },
      }}
    >
      <Stack.Screen name="login" />
      <Stack.Screen name="(tabs)" />
    </Stack>
  );
}

export default function RootLayout() {
  return (
    <AuthProvider>
      {/* Light status-bar content, because every screen sits on a dark surface. */}
      <StatusBar style="light" />
      <RootLayoutNav />
    </AuthProvider>
  );
}
