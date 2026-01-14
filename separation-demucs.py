import json
import os
import subprocess
from typing import Dict
from karaoke_handler import render_karaoke
import whisper


def run_demucs(input_path, out_dir):
    cmd = [
        "demucs",
        "-n", "htdemucs",
        "--two-stems=vocals",
        "-o", out_dir,
        input_path
    ]
    subprocess.run(cmd, check=True)


def run_whisper(vocals_path, model_size="medium"):
    out_json = {}
    model = whisper.load_model(model_size)
    result = model.transcribe(
        vocals_path,
        word_timestamps=True,
        verbose=False
    )

    with open(os.path.join(os.path.dirname(vocals_path), 'out_json'), "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    path = r"D:\Downloads\Imagine Dragons - Natural.mp3"
    song_name = path.split("\\")[-1].split(".")[0]  # remove path and ".mp3"
    song_name = song_name.replace(" ", "")
    out_dir = os.path.join(os.curdir, "demucs")
    run_demucs(path, out_dir)
    output_path = os.path.join(os.curdir, "demucs", "htdemucs", song_name)
    run_whisper(os.path.join(output_path, "vocals.wav"))
    render_karaoke(
        output_path,
        f"{song_name}_karaoke.mp4"
    )