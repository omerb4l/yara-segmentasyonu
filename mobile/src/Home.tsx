import * as ImagePicker from 'expo-image-picker';
import { useState } from 'react';
import { ScrollView, StyleSheet, Text, TextInput } from 'react-native';
import { getServer, setServer } from './api';
import { Button, color, ErrorNote, ui } from './ui';

export function Home({ onPick }: { onPick: (uri: string) => void }) {
  const [notice, setNotice] = useState('');
  const [address, setAddress] = useState(getServer());

  async function pick(camera: boolean) {
    setNotice('');
    try {
      if (camera) {
        const permission = await ImagePicker.requestCameraPermissionsAsync();
        if (!permission.granted) {
          setNotice('Kamera izni kapalı. Ayarlardan izin ver veya galeriden fotoğraf seç.');
          return;
        }
      }
      const options: ImagePicker.ImagePickerOptions = { mediaTypes: ['images'], quality: 0.9 };
      const result = camera
        ? await ImagePicker.launchCameraAsync(options)
        : await ImagePicker.launchImageLibraryAsync(options);
      if (!result.canceled) onPick(result.assets[0].uri);
    } catch {
      setNotice(camera ? 'Kamera açılamadı. Galeriden fotoğraf seçebilirsin.' : 'Fotoğraf açılamadı. Başka bir fotoğraf dene.');
    }
  }

  async function saveAddress() {
    await setServer(address);
    setAddress(getServer());
  }

  return (
    <ScrollView contentContainerStyle={ui.content} keyboardShouldPersistTaps="handled">
      <Text accessibilityRole="header" style={ui.title}>Yara Analizi</Text>
      <Text style={ui.body}>Ayak yarasını bulur ve içindeki dokunun granülasyon, slough veya nekroz olduğunu gösterir.</Text>
      <Button title="Fotoğraf çek" onPress={() => pick(true)} />
      <Button quiet title="Galeriden seç" onPress={() => pick(false)} />
      {!!notice && <ErrorNote message={notice} />}

      <Text style={ui.section}>Sunucu adresi</Text>
      <TextInput accessibilityLabel="Sunucu adresi" value={address} onChangeText={setAddress} onSubmitEditing={saveAddress}
        autoCapitalize="none" autoCorrect={false} keyboardType="url" returnKeyType="done" style={s.input} />
      <Button quiet title="Adresi kaydet" onPress={saveAddress} />
      <Text style={ui.muted}>Ders projesidir, teşhis amaçlı değildir.</Text>
    </ScrollView>
  );
}

const s = StyleSheet.create({
  input: { borderWidth: 1, borderColor: color.line, borderRadius: 10, minHeight: 48, paddingHorizontal: 14, fontSize: 16, color: color.ink },
});
