import json
import os
import subprocess
from typing import Dict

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

    with open('out_json', "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    path = r"D:\Downloads\Imagine Dragons - Natural.mp3"
    out_dir = os.path.join(os.curdir, "demucs")
    # run_demucs(path, out_dir)
    vocals_path = r"C:\Users\aviha\Projects\Music project\BIU-project-3\demucs\htdemucs\Imagine Dragons - Natural\vocals.wav"
    run_whisper(vocals_path)