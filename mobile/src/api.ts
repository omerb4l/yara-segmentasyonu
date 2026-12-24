import AsyncStorage from '@react-native-async-storage/async-storage';
import Constants from 'expo-constants';
import { File } from 'expo-file-system';

export type TissueId = 'granulation' | 'slough' | 'necrosis';

export type Analysis = {
  overlay: string;
  width: number;
  height: number;
  found: boolean;
  area_px: number;
  area_percent: number;
  /** Büyükten küçüğe sıralı; yara yoksa boş. */
  tissues: { id: TissueId; percent: number }[];
};

const STORAGE_KEY = 'server-url';

/** Expo geliştirme sunucusu da aynı Mac'te çalıştığı için adresi oradan alınır. */
function defaultServer(): string {
  const host = Constants.expoConfig?.hostUri?.split(':')[0];
  return `http://${host || 'localhost'}:8000`;
}

let server = defaultServer();

export const getServer = () => server;

export async function loadServer() {
  const saved = await AsyncStorage.getItem(STORAGE_KEY).catch(() => null);
  if (saved) server = saved;
}

/** Boş değer, otomatik adrese döner. */
export async function setServer(value: string) {
  const clean = value.trim().replace(/\/+$/, '');
  if (!clean) {
    server = defaultServer();
    await AsyncStorage.removeItem(STORAGE_KEY);
    return;
  }
  server = /^https?:\/\//.test(clean) ? clean : `http://${clean}`;
  await AsyncStorage.setItem(STORAGE_KEY, server);
}

async function request<T>(path: string, body?: FormData, timeoutMs = 60000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  let payload: any;
  try {
    response = await fetch(server + path, {
      method: body ? 'POST' : 'GET',
      body,
      signal: controller.signal,
    });
    payload = await response.json().catch(() => null);
  } catch {
    throw new Error(
      controller.signal.aborted
        ? 'Sunucu zamanında yanıt vermedi. Yeniden dene.'
        : 'Sunucuya bağlanılamadı. Mac’te sunucunun çalıştığını ve aynı Wi-Fi ağında olduğunu kontrol et.',
    );
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok || payload === null) {
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Sunucu hatası (${response.status}).`);
  }
  return payload as T;
}

export function analyze(uri: string) {
  const data = new FormData();
  data.append('photo', new File(uri) as any);
  return request<Analysis>('/segment', data);
}
