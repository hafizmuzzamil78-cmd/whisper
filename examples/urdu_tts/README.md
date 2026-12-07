# Urdu Text-to-Speech (Dia-1.6B-Urdu)

This is an **optional, separate example** inside the Whisper repository. It does not change Whisper's speech-to-text code.

## Model

- Fine-tune: [mahwizzzz/Dia-1.6B-Urdu](https://huggingface.co/mahwizzzz/Dia-1.6B-Urdu)
- Base architecture: [nari-labs/Dia-1.6B](https://github.com/nari-labs/dia)
- Urdu text must be prefixed with `[ur]`.
- The fine-tuned checkpoint is about 3.22 GB. It is downloaded from Hugging Face when the script first runs; it is **not** committed to this Git repository.

## Hardware note

The model card lists an NVIDIA RTX 3090 with 24 GB VRAM for its training setup. Inference may need a high-memory GPU. A normal laptop with integrated graphics is not suitable for running this model locally. A hosted GPU notebook may work if it provides enough GPU memory; availability is not guaranteed.

## Run in a GPU notebook

1. Open a fresh Google Colab notebook and select **Runtime → Change runtime type → GPU**.
2. Clone this repository:
   ```bash
   !git clone https://github.com/hafizmuzzamil78-cmd/whisper.git
   %cd whisper/examples/urdu_tts
   ```
3. Install dependencies:
   ```bash
   !pip install -r requirements.txt
   !pip install git+https://github.com/nari-labs/dia.git
   ```
4. Generate a short Urdu test voice:
   ```bash
   !python generate.py --text "السلام علیکم! آج ہم ایک مختصر اردو آواز کا تجربہ کر رہے ہیں۔"
   ```
5. The script writes `output.wav`. Play it in Colab:
   ```python
   from IPython.display import Audio, display
   display(Audio("output.wav"))
   ```

If the notebook does not provide enough GPU memory, generation may fail. Do not expect this large model to run smoothly on a CPU-only laptop.

## License and attribution

The Dia-1.6B-Urdu model card declares Apache-2.0. Check the model card and upstream Dia project for their current terms before redistribution or deployment. This example downloads the model from its original publisher and does not redistribute its weights.

Model: https://huggingface.co/mahwizzzz/Dia-1.6B-Urdu
