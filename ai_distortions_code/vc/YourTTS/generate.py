import tqdm

import argparse
import contextlib
import os
import sys
from pathlib import Path


VC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VC_DIR))

from common.experiment import add_common_vc_args, existing_pairs  # noqa: E402


parser = argparse.ArgumentParser()
add_common_vc_args(parser)
parser.add_argument("--model-name", default="tts_models/multilingual/multi-dataset/your_tts")
parser.add_argument("--language-idx", default="en")
parser.add_argument("--use-cuda", default="True", choices=["True", "False"])
parser.add_argument("--skip-existing", action="store_true", help="skip utterances whose converted wav exists (resume)")
args = parser.parse_args()

pairs = existing_pairs(args.source, args.target, args.filelist, args.limit)

print(f"\nPreparing to generate...")

OUT_DIR = os.path.join("converted", args.output)
os.makedirs(OUT_DIR, exist_ok=True)

# Same conversion as `tts --model_name your_tts --reference_wav <source> --speaker_wav <target>`
# (YourTTS/VITS voice conversion between speaker-encoder embeddings), but the model is loaded
# once in-process instead of once per utterance. Newer Coqui releases renamed the CLI flags to
# --source_wav/--target_wav; the Python API below is stable across both.
import torch  # noqa: E402
from TTS.api import TTS  # noqa: E402

device = torch.device("cuda:0" if args.use_cuda == "True" and torch.cuda.is_available() else "cpu")
with contextlib.redirect_stdout(None):
    tts = TTS(args.model_name, progress_bar=False).to(device)

# Coqui >=0.2x: `.to(device)` moves the speaker encoder weights but leaves the speaker manager's
# `use_cuda` flag False, so reference audio stays on CPU and the encoder raises a device mismatch.
_speaker_manager = getattr(tts.synthesizer.tts_model, "speaker_manager", None)
if _speaker_manager is not None:
    _speaker_manager.use_cuda = device.type == "cuda"
print("VC model loaded")

for i in tqdm.trange(len(pairs), unit="file"):
    filename, text, source_file, target_file = pairs[i]
    output_file = os.path.join(OUT_DIR, f"{i + 1}.wav")
    if args.skip_existing and os.path.exists(output_file):
        continue

    with contextlib.redirect_stdout(None):
        tts.voice_conversion_to_file(source_wav=str(source_file), target_wav=str(target_file), file_path=output_file)

print("\n")
