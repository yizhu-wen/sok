import torch
import tqdm
from TTS.api import TTS

import argparse
import contextlib
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

parser = argparse.ArgumentParser()
parser.add_argument("--target", "-t", help="target wav path")
parser.add_argument("--output", "-o", help="output wav path")
parser.add_argument("--filelist", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ljs_audio_text_test_filelist.txt"))
parser.add_argument("--limit", type=int, help="limit number of utterances")
parser.add_argument("--skip-existing", action="store_true", help="skip utterances whose wav exists (resume)")
args = parser.parse_args()

with open(args.filelist, encoding="utf-8") as f:
    filelist = f.read().strip().splitlines()
if args.limit:
    filelist = filelist[: args.limit]

print(f"\nGenerating synthesized audios...")

OUT_DIR = os.path.join("generated", args.output)
os.makedirs(OUT_DIR, exist_ok=True)

with contextlib.redirect_stdout(None):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tts = TTS("tts_models/multilingual/multi-dataset/your_tts", progress_bar=False).to(device)

# Coqui >=0.2x: `.to(device)` moves the speaker encoder weights but leaves the speaker manager's
# `use_cuda` flag False, so reference audio stays on CPU and the encoder raises a device mismatch.
_speaker_manager = getattr(tts.synthesizer.tts_model, "speaker_manager", None)
if _speaker_manager is not None:
    _speaker_manager.use_cuda = device.type == "cuda"

print("TTS model loaded")

for i in tqdm.trange(len(filelist), unit=" files"):
    filename, text = filelist[i].split("|", 1)

    target_file = os.path.join(args.target, filename)
    output_file = os.path.join(OUT_DIR, f"{i + 1}.wav")
    if args.skip_existing and os.path.exists(output_file):
        continue

    with contextlib.redirect_stdout(None):
        tts.tts_to_file(text, speaker_wav=target_file, language="en", file_path=output_file)

print("\n")
