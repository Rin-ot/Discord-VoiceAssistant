import discord
from discord.ext import commands, voice_recv
from faster_whisper import WhisperModel
from gtts import gTTS
import numpy as np
import audioop
import asyncio
import time
import os
from datetime import datetime
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.WARNING)
# ==========================================
# 設定エリア
# ==========================================
load_dotenv()
WAKE_WORD = "もしもし"

# Whisperモデル設定
MODEL_SIZE = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

# ==========================================
# Bot初期化
# ==========================================
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

print(f"モデル({MODEL_SIZE})ロード中...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print("モデルロード完了。")

class PatchedVoiceRecvClient(voice_recv.VoiceRecvClient):
    def __init__(self, client, channel):
        self._sink = None
        super().__init__(client, channel)

    @property
    def sink(self):
        return self._sink

    @sink.setter
    def sink(self, value):
        if value is None:
            self._sink = None
            return
        if not isinstance(value, voice_recv.AudioSink):
            raise TypeError(f'expected AudioSink not {value.__class__.__name__}.')
        self._sink = value

# ==========================================
# 音声処理クラス
# ==========================================

class UserAudioBuffer:
    def __init__(self, user, callback, loop):
        self.user = user
        self.callback = callback
        self.loop = loop
        self.buffer = bytearray()
        self.last_packet_time = 0
        self.processing = False
        self.task = None

    def add_data(self, data):
        current_time = time.time()
        try:
            if not isinstance(data, (bytes, bytearray)):
                if hasattr(data, 'pcm'):
                    data = data.pcm
                else:
                    return

            mono_data = audioop.tomono(data, 2, 0.5, 0.5)
            resampled_data, _ = audioop.ratecv(mono_data, 2, 1, 48000, 16000, None)
            
            self.buffer.extend(resampled_data)
            self.last_packet_time = current_time

            if self.task is None or self.task.done():
                self.task = self.loop.create_task(self.check_silence())
                
        except Exception as e:
            print(f"Audio processing error: {e}")

    async def check_silence(self):
        self.processing = True
        while True:
            await asyncio.sleep(0.5)
            if time.time() - self.last_packet_time > 0.8:
                break
        
        if len(self.buffer) > 0:
            data_to_process = self.buffer[:]
            self.buffer.clear()
            await self.callback(self.user, data_to_process)
            
        self.processing = False


class AssistantSink(voice_recv.AudioSink):
    def __init__(self, text_channel, loop):
        super().__init__()
        self.text_channel = text_channel
        self.loop = loop
        self.user_buffers = {}

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data):
        if user is None: return
        
        if user.id not in self.user_buffers:
            self.user_buffers[user.id] = UserAudioBuffer(user, self.process_audio, self.loop)
        
        if hasattr(data, 'pcm'):
            self.user_buffers[user.id].add_data(data.pcm)
        else:
            self.user_buffers[user.id].add_data(data)

    def cleanup(self):
        self.user_buffers.clear()

    async def process_audio(self, user, audio_data):
        if len(audio_data) < 10000: return
        print(f"Processing voice from {user.name} (Length: {len(audio_data)})")

        try:
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            text = await asyncio.to_thread(self.transcribe_sync, audio_np)

            if text:
                print(f"認識結果({user.name}): {text}")
                await self.handle_command(user, text)

        except Exception as e:
            print(f"Recognition Error: {e}")

    def transcribe_sync(self, audio_np):
        segments, _ = model.transcribe(
            audio_np, language="ja", beam_size=5, vad_filter=True
        )
        return " ".join([segment.text for segment in segments]).strip()

    async def speak(self, text):
        """gTTSを使ってテキストを読み上げる"""
        vc = self.text_channel.guild.voice_client
        if not vc or not vc.is_connected():
            return

        print(f"Generating audio: {text}")
        
        filename = f"tts_{int(time.time())}_{os.getpid()}.mp3"

        try:
            await asyncio.to_thread(self._generate_tts, text, filename)

            if vc.is_playing():
                vc.stop()

            def after_playing(error):
                if error:
                    print(f"Player error: {error}")
                try:
                    if os.path.exists(filename):
                        os.remove(filename)
                except Exception as e:
                    print(f"File delete error: {e}")

            source = discord.FFmpegPCMAudio(filename)
            vc.play(source, after=after_playing)
            
        except Exception as e:
            print(f"TTS Error: {e}")
            if os.path.exists(filename):
                os.remove(filename)

    def _generate_tts(self, text, filename):
        tts = gTTS(text=text, lang='ja')
        tts.save(filename)

    async def handle_command(self, user, text):
        """認識されたテキストに基づいて音声で応答する"""
        if WAKE_WORD in text:
            print(f"Command triggered by {user.name}: {text}")

            if "時間" in text or "何時" in text:
                now = datetime.now().strftime("%H時%M分")
                await self.speak(f"現在は、{now}です。")

            elif "さようなら" in text or "終了" in text:
                await self.speak("さようなら。また呼んでくださいね。")
                await asyncio.sleep(3)
                if self.text_channel.guild.voice_client:
                    await self.text_channel.guild.voice_client.disconnect()

            else:
                await self.speak(f"はい、なんでしょうか？")

# ==========================================
# Botイベント
# ==========================================

@bot.event
async def on_ready():
    print(f'ログインしました: {bot.user}')

@bot.command()
async def join(ctx):
    if not ctx.author.voice:
        return await ctx.send("ボイスチャンネルに参加してください。")

    channel = ctx.author.voice.channel
    if ctx.voice_client:
        await ctx.voice_client.disconnect()

    try:
        vc = await channel.connect(cls=PatchedVoiceRecvClient)
        vc.listen(AssistantSink(ctx.channel, bot.loop))
        
        await ctx.send(f"✅ 接続しました。音声で「{WAKE_WORD}」と話しかけてください。")
        
    except Exception as e:
        await ctx.send(f"エラー: {e}")
        import traceback
        traceback.print_exc()

@bot.command()
async def stop(ctx):
    if ctx.voice_client:
        ctx.voice_client.stop_listening()
        await ctx.voice_client.disconnect()
        await ctx.send("切断しました。")

if __name__ == "__main__":
    bot.run(os.getenv('TOKEN'))