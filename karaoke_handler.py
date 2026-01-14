import json
import os
import subprocess

import librosa


def sec_to_ass_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    cs = int((t - int(t)) * 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def get_audio_duration(audio_path):
    return librosa.get_duration(path=audio_path)


def generate_ass(whisper_json, ass_path):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,Arial,48,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,1,0,1,2,0,2,50,50,50,1

[Events]
Format: Layer, Start, End, Style, Text
"""

    events = []

    for seg in whisper_json.get("segments", []):
        words = seg.get("words", [])
        if not words:
            continue

        start = sec_to_ass_time(words[0]["start"])
        end = sec_to_ass_time(words[-1]["end"])

        text = ""
        for w in words:
            word = w["word"].strip()   # remove leading space
            dur_cs = max(1, int((w["end"] - w["start"]) * 100))
            text += f"{{\\k{dur_cs}}}{word} "

        events.append(
            f"Dialogue: 0,{start},{end},Karaoke,{text.strip()}"
        )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events))


def create_background_video(duration, out_path):
    cmd = [
        "ffmpeg",
        "-f", "lavfi",
        "-i", f"color=c=black:s=1280x720:d={duration}",
        "-r", "30",
        out_path,
        "-y"
    ]
    subprocess.run(cmd, check=True)


def render_karaoke(output_path, output):
    instrumental = os.path.join(output_path, "no_vocals.wav")
    duration = get_audio_duration(instrumental)

    ass_file = os.path.join(output_path, "karaoke.ass")

    with open(os.path.join(output_path, "out_json"), "r", encoding="utf-8") as file:
        out_json = json.load(file)

    generate_ass(out_json, ass_file)

    background = os.path.join(output_path, "background.mp4")
    create_background_video(duration, background)

    # Escape backslashes for FFmpeg filter syntax
    escaped_ass_path = ass_file.replace("\\", "/").replace(":", "\\:")
    vf_arg = f"subtitles='{escaped_ass_path}'"

    cmd = [
        "ffmpeg",
        "-i", background,
        "-i", instrumental,
        "-vf", vf_arg,
        "-c:v", "libx264",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        os.path.join(output_path, output),
        "-y"
    ]

    subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True)


