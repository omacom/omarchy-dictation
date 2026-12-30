"""The speech model: load it from the published name or from a file or folder of weights, and write down recordings with it"""
import os, torch
from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoProcessor
NAME = "CohereLabs/cohere-transcribe-2.0-nano"


def load(weights):
    P = AutoProcessor.from_pretrained(NAME)
    if not os.path.isdir(weights):
        d = os.path.splitext(weights)[0] + ".d"; os.makedirs(d, exist_ok=True); AutoConfig.from_pretrained(NAME).save_pretrained(d)
        if not os.path.exists(d + "/model.safetensors"): os.link(weights, d + "/model.safetensors")
        weights = d
    return P, AutoModelForSpeechSeq2Seq.from_pretrained(weights, dtype=torch.bfloat16).to("cuda").eval()


@torch.inference_mode()
def write(P, M, audio):
    p = P.apply_transcription_request(audio, language=None, transcript_mode="verbatim").to("cuda", dtype=torch.bfloat16)
    return P.decode(M.generate(**p, max_new_tokens=400), skip_special_tokens=True, audio_chunk_index=p["audio_chunk_index"])
