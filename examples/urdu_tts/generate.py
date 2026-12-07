"""Generate Urdu speech with the Dia-1.6B-Urdu fine-tune.

The model checkpoint is downloaded from Hugging Face on first use.
Run this on a CUDA GPU with sufficient VRAM; CPU-only use is not recommended.
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from dia.model import Dia


MODEL_REPO = "mahwizzzz/Dia-1.6B-Urdu"
BASE_MODEL = "nari-labs/Dia-1.6B"
SAMPLE_RATE = 44_100


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Urdu speech with Dia-1.6B-Urdu.")
    parser.add_argument(
        "--text",
        default="السلام علیکم! آج ہم ایک مختصر اردو آواز کا تجربہ کر رہے ہیں۔",
        help="Urdu text to speak.",
    )
    parser.add_argument("--output", default="output.wav", help="Output WAV file path.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--cfg-scale", type=float, default=3.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "A CUDA GPU is required for a practical run. "
            "Please use a hosted GPU notebook with sufficient VRAM."
        )

    device = torch.device("cuda")
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GB VRAM)")
    if total_vram_gb < 24:
        print(
            "Warning: the model card lists an RTX 3090 with 24 GB VRAM. "
            "This GPU may run out of memory."
        )

    print("Loading base Dia model...")
    model = Dia.from_pretrained(BASE_MODEL, device=device)

    print("Downloading/loading Urdu fine-tuned weights (about 3.22 GB)...")
    checkpoint_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="model.pth",
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.model.load_state_dict(checkpoint, strict=True)
    model.model.eval()
    model.model = model.model.float()

    text = args.text.strip()
    if not text.startswith("[ur]"):
        text = f"[ur] {text}"

    print("Generating speech...")
    with torch.no_grad():
        audio = model.generate(
            text,
            max_tokens=args.max_tokens,
            cfg_scale=args.cfg_scale,
        )

    output_path = Path(args.output)
    sf.write(str(output_path), audio, SAMPLE_RATE)
    print(f"Saved audio to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
