from pydub import AudioSegment
import whisper
import os
import ssl
import sys
import argparse
import subprocess

# Отключаем проверку SSL (осторожно!)
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    parser = argparse.ArgumentParser(description="Распознавание речи с помощью Whisper")
    parser.add_argument(
        "input_audio",
        help="Путь к входному аудио/видео файлу (MP3, WAV, MP4, MKV, MOV, AVI, WEBM)",
    )
    parser.add_argument("output_text", help="Путь к выходному текстовому файлу")

    args = parser.parse_args()

    input_path = args.input_audio
    output_path = args.output_text

    audio_exts = (".mp3", ".wav")
    video_exts = (".mp4", ".mkv", ".mov", ".avi", ".webm")
    if not input_path.lower().endswith(audio_exts + video_exts):
        print("Ошибка: Поддерживаются только файлы .mp3, .wav, .mp4, .mkv, .mov, .avi, .webm")
        sys.exit(1)

    if not os.path.exists(input_path):
        print(f"Ошибка: Файл {input_path} не найден.")
        sys.exit(1)

    wav_path = "temp.wav"
    if input_path.lower().endswith(video_exts):
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    input_path,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    wav_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            print("Ошибка: FFmpeg не найден. Установите FFmpeg и добавьте его в PATH.")
            sys.exit(1)
        except subprocess.CalledProcessError:
            print("Ошибка: Не удалось извлечь аудио из видео с помощью FFmpeg.")
            sys.exit(1)
    elif input_path.lower().endswith(".mp3"):
        audio = AudioSegment.from_mp3(input_path)
        audio.export(wav_path, format="wav")
    else:
        audio = AudioSegment.from_wav(input_path)
        audio.export(wav_path, format="wav")

    print("Загрузка модели Whisper...")
    model = whisper.load_model("base")

    print("Распознавание речи...")
    result = model.transcribe(wav_path, language="ru")
    text = result["text"]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    if os.path.exists(wav_path):
        os.remove(wav_path)

    print(f"Текст успешно сохранён в {output_path}")

if __name__ == "__main__":
    main()
