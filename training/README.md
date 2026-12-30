# Training

These are the scripts that made the released models, kept as they ran on one 24 GB+ NVIDIA GPU. Run them from the root of this repo with `torch`, `transformers`, `soundfile`, `librosa`, `pandas`, `pyarrow`, `kokoro`, `gguf` and `safetensors` installed. The data named in the main README goes under `data/`.

## Cleanup

First a teacher that knows only English:

1. `write.py 660` has a local model write dictation as it was said and as it was meant. It expects an OpenAI-compatible server on port 18300.
2. `label.py` transcribes the clean training speech with the original speech model.
3. `prep.py` turns it all into words marked keep or delete.
4. `train.py microsoft/deberta-v3-large runs/teacher 3 12 2e-5` trains the teacher, and `soft.py runs/teacher prep/soft.jsonl` collects its opinions.

Then the model for all fourteen languages, with the scripts in `languages/`, `sentencepiece` installed, and a folder of its own to work in:

1. Copy the English rows, `prep/{train,dev,soft}.jsonl`, to `english/`. We used 40,000 of the soft ones. Put the sentences from Common Voice (`server/data/<language>/`: `sentence-collector.txt`, also `frasi.txt` for Italian, `cn.txt` and `wiki.zh-cn.txt` for Chinese; 30,000 at most) in `sentences/<language>.txt`, and [XLM-RoBERTa base](https://huggingface.co/FacebookAI/xlm-roberta-base) in `xlmr/`.
2. `write.py 2100` has the local model write correct dictation in the other languages, with one phrase as `{wrong|right}`.
3. `rows.py` makes "um"s, repeats, false starts and corrections out of that by rule, so every mark is right. `languages.py` has each language's own words for it.
4. `base.py 57000` keeps the word pieces our languages use, which makes the model half as big.
5. `train.py runs/base runs/cleanup 3 32 5e-5 --teach english/soft.jsonl` trains it, and `judge.py runs/cleanup` tests it: on rows kept apart, on sentences written by hand (`spoken.txt`) and on clean speech, with transcripts in `fleurs/<language>/`.
6. `export.py runs/cleanup cleanup.bin` writes the file `dictation-clean` reads.

## Speech

1. `speak.py` makes speech with many numbers in it, so the tuned model keeps writing digits.
2. `noiseft.py 1500 runs/speech 4e-6` tunes the model for 25 minutes on speech mixed with other voices and noise.
3. `blend.py original.safetensors runs/speech/model.safetensors 0.6 blended.safetensors` averages it with the original.
4. The scripts in `voices/` teach it not to write down other people nearby, in all fourteen languages:
   1. `yodas.py en=4 fr=4 …` fetches everyday speech, about 40 hours of each language, and `store.py fleurs` and `store.py ls` do the same with FLEURS and LibriSpeech from `data/`.
   2. `label.py blended.safetensors` has the model write down all of it.
   3. `train.py blended.safetensors tuned 3000 6e-6` mixes one to seven other voices into most recordings, before and after the speaker too, and trains the model to write what it wrote without them.
   4. `blend.py` averages the result with `blended.safetensors`, half of each.
5. `swap.py` puts the weights into the BF16 GGUF from [handy-computer/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf). `transcribe-quantize` from transcribe.cpp then makes a Q4_K_M and a Q6_K version, and `mix.py` combines the two into one.
6. `npu.py original speech.safetensors speech-npu.xml` turns the encoder into the network Intel NPUs run. It also needs `openvino` and `nncf`.
