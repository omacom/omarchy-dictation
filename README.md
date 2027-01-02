# Omarchy Dictation

Dictation that runs entirely on your own computer. Press a key, talk, and clean text lands in the app you're using.

Everything it needs is here: one small program and two models. There is no account, cloud service, GPU or background service, and it never uses the network, so what you say stays on your machine.

1. `dictate` records your microphone.
2. The speech model, `speech.gguf` (348 MB), writes down what you said. It's Cohere Transcribe 2.0 Nano, tuned to keep to the speaker when other people are talking.
3. The cleanup model, `cleanup.bin` (130 MB), takes out "um"s, repeats and false starts. It can only remove words, never add or change them.
4. In English, numbers, times, money and addresses are written the way people type them, and the text goes to your app.

The models are attached to each [release](https://github.com/omacom/omarchy-dictation/releases).

## Dictating

```bash
dictate start wtype --   # records in the background
dictate stop             # runs: wtype -- "What you said."
```

`dictate toggle COMMAND...` does either, `dictate cancel` throws the recording away and `dictate status` says whether it is recording. The command gets the text as its last argument, so what happens to it is up to you.

The models load while you speak, and the program is gone once the text is delivered. Long dictations are transcribed at pauses along the way, so the wait at the end stays short. Silence types nothing.

| Variable | |
| --- | --- |
| `DICTATE_LIVE=1` | Type as you speak: run the command again and again with what came since the last time, instead of once at the end. |
| `DICTATE_WINDOW=command` | Get the names in the window you dictate into right. The command prints the window's text. |
| `DICTATE_MODELS=dir` | Where all the models are, instead of where the build put them. |
| `DICTATE_ENGINE=auto\|cohere\|tinyasr` | Choose the speech engine (`auto` uses Cohere for its 14 languages when installed, and TinyASR for other languages or when `speech.gguf` is absent). |
| `DICTATE_LANGUAGE=code` | Pin a language code for TinyASR (e.g. `ru`, `sv`, `hi`, `uz-Cyrl`) instead of auto-detecting with `tinylid`. |

### Typing as you speak

With `DICTATE_LIVE=1` the text appears while you speak, on average 1.6 seconds behind you. Every 0.8 seconds it hears the last part of the dictation again, and types the words it heard the same twice. A pause in the middle of a sentence doesn't end it, and its punctuation waits until you go on or stop.

It can't take back what it has typed. So it holds back what the next words may change: the last two words, a stumble, and for up to eight words a number, a name or a day, as those are what people correct. After two seconds of silence it types them too. It gets 7.2% of words wrong, against 6.0% when everything comes at the end. Most of the difference is in sentences where you correct yourself.

## Your own words

List names and terms it gets wrong in `~/.config/omarchy-dictation/words`, one to a line:

```
Siobhan
Kubernetes
Poughkeepsie
```

When something in the transcript looks like one of them, the speech model says whether your word fits the sound too. With such a list, 323 of 360 synthetic sentences with a rare name or term had it right; without it, 212 did. It costs 30 to 40 ms and hardly touches anything else: with 180 words listed, 19 of 941 other recordings changed, and the share of words wrong went from 6.0% to 5.9%. A common word that sounds like yours can still turn into it ("roof" became "Ruff"), so list only what you use. It works in languages written with spaces, so not in Chinese or Japanese.

### Names in the window

With `DICTATE_WINDOW` set to a command that prints the text of the window you dictate into, the names in it are treated like your own words for that dictation. Names are words with a capital that aren't everyday words, and they never replace an everyday word. The command runs while you speak, and isn't waited for if it hasn't finished by the time you stop. Of 540 synthetic sentences with a rare name or term, 464 had it right when it was in the window; without, 306 did. With 180 names in the window, 15 of 941 other recordings changed, 13 of them to the name that was said, and as many words were wrong as before.

## Languages

Speak English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese, Japanese, Korean, Vietnamese or Arabic. There is nothing to set: the speech model hears which one it is, as accurately as when it's told (within 0.4 points on 60 recordings of each). All of them are cleaned up.

## TinyASR (75 languages and lightweight/ARM64)

With `dictate-tinyasr.so` installed in the dynamic library search path (next to `transcribe.cpp`'s libraries, like `dictate-npu.so`) and one or more [TinyASR](https://github.com/dkaraush/tinyasr) `.tzf` language packs (~30–38 MiB each, plus `silero_vad.onnx` and optional `tinylid.bin`) installed in `MODELS`, `MODELS/tinyasr`, or `SPEECH`, `dictate` and `libomarchy-speech.so` automatically use TinyASR when the system language is outside Cohere's 14 languages or when `speech.gguf` is not installed (such as on ARM64 / mobile devices). Custom words (`~/.config/omarchy-dictation/words`) and `DICTATE_WINDOW` names are passed via TinyASR's context biasing, and `tinylid.bin` automatically detects the spoken language across installed packs.

## Intel NPUs

With `dictate-npu.so` and `speech-npu.xml`/`.bin` (360 MB) installed, the speech model's encoder runs on an Intel NPU. The first dictation prepares it, which takes about 20 seconds in the background while the processor does the work. The result stays in `~/.cache/omarchy-dictation`.

| From stop to text, Core Ultra X7 358H | Processor | NPU |
| --- | --- | --- |
| 4 seconds of speech | 0.14 s | 0.09 s |
| 15 seconds of speech | 0.38 s | 0.19 s |

It gets as many words right. AMD's NPU isn't used, because AMD's own numbers for this model there are slower than our processor times.

## Building

It needs PipeWire, PCRE2, a C compiler with OpenMP, and [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) 0.6.0 with [transcribe.patch](transcribe.patch) applied, built with `-DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_GGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF`, which picks the fastest code for the processor when it starts.

```bash
make
make test CLEANUP=cleanup.bin
make dictate-npu.so        # needs OpenVINO; goes next to transcribe.cpp's libraries
make dictate-tinyasr.so TINYASR=../tinyasr   # needs libtinyasr.a (cargo build --release --features c-api); goes next to transcribe.cpp's libraries
make dictate TRANSCRIBE=0  # TinyASR-only CLI build without libtranscribe
```

`MODELS` says where the models will be, `/usr/share/omarchy-dictation` by default, and `SPEECH` where `speech.gguf` is when that is somewhere else.

`make` also builds `libomarchy-speech.so`, which Omi, Omarchy's voice agent, hears with. It has the same speech model, your own words and [Silero](https://github.com/snakers4/silero-vad), which tells when someone speaks, behind the four `hear_` functions in `src/speech.c`.

## Only the cleanup

`dictation-clean` does steps 3 and 4 on any text, for use in scripts or after another speech recognizer. It treats numbers as English.

```bash
echo "Um, I think we should meet at four thirty p.m. on Tuesday." | ./dictation-clean cleanup.bin
# I think we should meet at 4:30 PM on Tuesday.
```

## Results

Share of words wrong after both steps, on English clips kept out of training:

| Clips | Words wrong |
| --- | --- |
| Real people talking (351) | 3.8% |
| Clean dictation (115) | 1.3% |
| Dictation with "um"s and corrections (103) | 4.4% |
| Other people talking in the background (50) | 8.2% |
| Noise (50) | 2.9% |

When someone nearby keeps talking for three seconds after you, 5.7% of the words are wrong or theirs, on 200 other clips.

Most of the dictation clips are read by a synthetic voice from the same family (Kokoro) as some of the training speech, though not by the same voices. We had seen about 25 of the test sentences before finishing.

In the other thirteen languages, the cleanup gets 166 of 169 short sentences written by hand exactly right, half of them with something to remove. Earlier versions' mistakes on them guided the training, so expect a little less. On 60 clean recordings of each it changes the share of words wrong by 0.2 points or less, in either direction.

On 40 recordings each of German, Spanish, French and Japanese, the tuned speech model was as accurate as the original to within 0.1 points, or better.

Speech models misspell "Omarchy", so `src/names.c` corrects what they write instead. Of 324 synthetic sentences saying it in 27 voices and three pronunciations, 316 came out right; without it, 4 did.

## How the models were made

The speech model is tuned twice, first for noise and then for other people talking nearby, and averaged with what it was before each time. It is quantized to 4 bits, with a few tensors at 6. The cleanup model is an 8-bit [XLM-RoBERTa base](https://huggingface.co/FacebookAI/xlm-roberta-base) (MIT) that marks each word keep or delete. It has only the 57,000 word pieces our languages use, instead of 250,000.

- Speech: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr) (CC BY 4.0), [DisfluencySpeech](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) (Apache 2.0) and speech made with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0). The second time LibriSpeech, [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) and [YODAS](https://huggingface.co/datasets/espnet/yodas1.1) (CC BY 4.0). The labels are what the model writes for the clean recording.
- Cleanup: DisfluencySpeech, [halo-dictation-cleanup-data](https://huggingface.co/datasets/hemlo231/halo-dictation-cleanup-data) (Apache 2.0), the rows of [dictation-disfluency-english](https://huggingface.co/datasets/addyo07/dictation-disfluency-english) marked Apache 2.0, CC0, public domain or synthetic, and sentences written by Qwen4. A larger DeBERTa-v3 model trained on the same data was its teacher in English. For the other languages, sentences written by Qwen4 and from [Common Voice](https://github.com/common-voice/common-voice) (CC0), with the hesitations and corrections added by rule. The scripts are in [training](training).

## License

The code is [MIT](LICENSE). The models are [Apache 2.0](LICENSE-models). The speech model was made from one that is Apache 2.0 too, the cleanup model from XLM-RoBERTa, which is MIT.
