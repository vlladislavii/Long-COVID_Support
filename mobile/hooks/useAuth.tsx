import React, { createContext, useContext, useState, useEffect } from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { api } from '../services/api'; // assuming this exists, if not we will fix it.

interface AuthContextData {
  patientId: string | null;
  login: (username: string, password: string) => Promise<void>;
  register: (username: string, password: string, age: number, sex: string) => Promise<void>;
  logout: () => Promise<void>;
  isLoading: boolean;
}

const AuthContext = createContext<AuthContextData>({} as AuthContextData);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [patientId, setPatientId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    async function loadStorageData() {
      const storedId = await AsyncStorage.getItem('@patient_id');
      if (storedId) {
        setPatientId(storedId);
      }
      setIsLoading(false);
    }
    loadStorageData();
  }, []);

  const login = async (username: string, password: string) => {
    try {
      const response = await api.post('/auth/login', {
        username,
        password,
      });
      const id = response.data.patient_id;
      if (!id) throw new Error("No patient ID returned");
      await AsyncStorage.setItem('@patient_id', id);
      setPatientId(id);
    } catch (e) {
      console.error(e);
      throw e;
    }
  };

  const register = async (username: string, password: string, age: number, sex: string) => {
    try {
      const response = await api.post('/auth/register', {
        username,
        password,
        age,
        sex,
      });
      const id = response.data.patient_id;
      if (!id) throw new Error("No patient ID returned");
      await AsyncStorage.setItem('@patient_id', id);
      setPatientId(id);
    } catch (e) {
      console.error(e);
      throw e;
    }
  };

  const logout = async () => {
    await AsyncStorage.removeItem('@patient_id');
    setPatientId(null);
  };

  return (
    <AuthContext.Provider value={{ patientId, login, register, logout, isLoading }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  return context;
}
