// The speech model, as dictate opens it. And libomarchy-speech.so, which Omi hears with: the same model, and one that tells when
// someone speaks, behind a few functions that stay the same when transcribe.cpp or the speech engine changes. The sound is 16 kHz mono 16-bit.
#include <ctype.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef NO_TRANSCRIBE
#include <transcribe.h>
#include <transcribe/vad.h>
#endif
#include <unistd.h>
#include "dictate.h"

#ifndef MODELS
#define MODELS "/usr/share/omarchy-dictation"
#endif

enum engine_kind { ENGINE_NONE, ENGINE_COHERE, ENGINE_TINYASR };

struct speech {
  enum engine_kind kind;
  int auto_mode;
  int tiny_open;
  char gguf[4096];
  char tiny_primary[4096];
  char tiny_fallback[4096];
  char tiny_dir[4096];
#ifndef NO_TRANSCRIBE
  struct transcribe_session *cohere;
#endif
};

typedef struct {
  void *handle;
  int tried;
  int (*available)(const char *dir, const char *lang);
  int (*open)(const char *dir, const char *lang);
  const char *(*run)(const float *pcm, int samples, const char *language, const char *context);
  void (*close)(void);
} TinyasrPlugin;

static TinyasrPlugin Tiny;
static struct speech *Speech;
#ifndef NO_TRANSCRIBE
static struct transcribe_vad_session *Detector;
#endif

static int ends_with(const char *s, const char *suffix) {
  size_t ls = strlen(s), lf = strlen(suffix);
  return ls >= lf && strcmp(s + ls - lf, suffix) == 0;
}

static const char *explicit_language(void) {
  const char *lang = getenv("DICTATE_LANGUAGE");
  return (lang && *lang) ? lang : NULL;
}

static const char *preferred_language(char out[32]) {
  out[0] = '\0';
  const char *env = explicit_language();
  if (!env) env = getenv("LC_ALL");
  if (!env || !*env) env = getenv("LC_MESSAGES");
  if (!env || !*env) env = getenv("LANG");
  if (!env || !*env) return NULL;
  const char *at = strchr(env, '@');
  size_t j = 0;
  for (const char *p = env; *p && *p != '.' && *p != '@' && j + 1 < 32; p++) {
    char c = *p;
    if (c == '_') c = '-';
    else if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
    out[j++] = c;
  }
  if (at && j + 1 < 32) {
    out[j++] = '@';
    for (const char *p = at + 1; *p && j + 1 < 32; p++) {
      char c = *p;
      if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
      out[j++] = c;
    }
  }
  out[j] = '\0';
  if (!out[0] || strcmp(out, "c") == 0 || strcmp(out, "posix") == 0) {
    out[0] = '\0';
    return NULL;
  }
  return out;
}

// Cohere Transcribe 2.0 Nano supports 14 languages; other languages route to TinyASR when installed.
static int cohere_supports_lang(const char *lang) {
  static const char *const langs[] = {"en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar"};
  if (!lang || !*lang) return 1;
  char base[16];
  size_t j = 0;
  for (const char *p = lang; *p && *p != '-' && *p != '_' && *p != '.' && j + 1 < sizeof base; p++) {
    base[j++] = (char)tolower((unsigned char)*p);
  }
  base[j] = '\0';
  for (size_t i = 0; i < sizeof langs / sizeof *langs; i++) {
    if (strcmp(base, langs[i]) == 0) return 1;
  }
  return 0;
}

static int load_tinyasr_plugin(int verbose) {
  if (Tiny.tried) return Tiny.handle != NULL;
  Tiny.tried = 1;
  Tiny.handle = dlopen("dictate-tinyasr.so", RTLD_NOW);
  if (!Tiny.handle) {
    if (verbose) fprintf(stderr, "dictate: %s\n", dlerror());
    return 0;
  }
  Tiny.available = dlsym(Tiny.handle, "tinyasr_available");
  Tiny.open = dlsym(Tiny.handle, "tinyasr_open");
  Tiny.run = dlsym(Tiny.handle, "tinyasr_run");
  Tiny.close = dlsym(Tiny.handle, "tinyasr_close");
  if (!Tiny.available || !Tiny.open || !Tiny.run || !Tiny.close) {
    if (verbose) fprintf(stderr, "dictate: dictate-tinyasr.so is missing required symbols\n");
    dlclose(Tiny.handle);
    Tiny.handle = NULL;
    return 0;
  }
  return 1;
}

static void resolve_paths(const char *path, char gguf[4096], char tiny_target[4096]) {
  gguf[0] = '\0';
  tiny_target[0] = '\0';
  if (!path || !*path) return;
  if (ends_with(path, ".tzf")) {
    snprintf(tiny_target, 4096, "%s", path);
    return;
  }
  if (ends_with(path, ".gguf")) {
    snprintf(gguf, 4096, "%s", path);
    snprintf(tiny_target, 4096, "%s", path);
    char *slash = strrchr(tiny_target, '/');
    if (slash) *slash = '\0';
    else strcpy(tiny_target, ".");
    return;
  }
  snprintf(gguf, 4096, "%s/speech.gguf", path);
  snprintf(tiny_target, 4096, "%s", path);
}

static int resolve_tinyasr_target(const char *primary, const char *fallback, const char *lang, char out[4096]) {
  if (primary && *primary && Tiny.available(primary, lang)) {
    snprintf(out, 4096, "%s", primary);
    return 1;
  }
  if (fallback && *fallback && (!primary || strcmp(fallback, primary) != 0) && Tiny.available(fallback, lang)) {
    snprintf(out, 4096, "%s", fallback);
    return 1;
  }
  return 0;
}

static enum engine_kind pick_engine(const char *path, const char *fallback_dir, char gguf[4096], char tiny_target[4096], int verbose) {
  char primary_tiny[4096];
  resolve_paths(path, gguf, primary_tiny);
  if (ends_with(path ? path : "", ".tzf")) {
    return load_tinyasr_plugin(verbose) && resolve_tinyasr_target(primary_tiny, NULL, explicit_language(), tiny_target)
               ? ENGINE_TINYASR
               : ENGINE_NONE;
  }

  const char *forced = getenv("DICTATE_ENGINE");
  if (forced && !*forced) forced = NULL;

#ifdef NO_TRANSCRIBE
  int cohere_ok = 0;
#else
  int cohere_ok = gguf[0] && access(gguf, R_OK) == 0;
#endif

  if (forced && strcmp(forced, "auto") != 0 && strcmp(forced, "cohere") != 0 && strcmp(forced, "tinyasr") != 0) {
    if (verbose) fprintf(stderr, "dictate: unknown DICTATE_ENGINE '%s' (expected auto, cohere, or tinyasr)\n", forced);
    return ENGINE_NONE;
  }

  if (forced && strcmp(forced, "cohere") == 0) {
    if (!cohere_ok && verbose) {
#ifdef NO_TRANSCRIBE
      fprintf(stderr, "dictate: built without Cohere backend\n");
#else
      fprintf(stderr, "dictate: %s is not readable\n", gguf);
#endif
    }
    return cohere_ok ? ENGINE_COHERE : ENGINE_NONE;
  }

  if (forced && strcmp(forced, "tinyasr") == 0) {
    if (!load_tinyasr_plugin(verbose)) return ENGINE_NONE;
    if (!resolve_tinyasr_target(primary_tiny, fallback_dir, explicit_language(), tiny_target)) {
      if (verbose) {
        if (fallback_dir && *fallback_dir && strcmp(fallback_dir, primary_tiny) != 0) {
          fprintf(stderr, "dictate: no TinyASR model pack and silero_vad.onnx found in %s or %s\n", primary_tiny, fallback_dir);
        } else {
          fprintf(stderr, "dictate: no TinyASR model pack and silero_vad.onnx found in %s\n", primary_tiny);
        }
      }
      return ENGINE_NONE;
    }
    return ENGINE_TINYASR;
  }

  // Auto mode: prefer TinyASR when the user's language is outside Cohere's 14 and a matching pack is installed;
  // otherwise use Cohere if speech.gguf is installed, falling back to TinyASR when speech.gguf is absent.
  char lang_buf[32];
  const char *lang = preferred_language(lang_buf);
  if (lang && !cohere_supports_lang(lang) && load_tinyasr_plugin(0) &&
      resolve_tinyasr_target(primary_tiny, fallback_dir, lang, tiny_target)) {
    return ENGINE_TINYASR;
  }
  if (cohere_ok) return ENGINE_COHERE;
  if (load_tinyasr_plugin(0) && resolve_tinyasr_target(primary_tiny, fallback_dir, explicit_language(), tiny_target)) {
    return ENGINE_TINYASR;
  }
  return ENGINE_NONE;
}

#ifndef NO_TRANSCRIBE
static int TranscribeReady;

static void quiet(transcribe_log_level level, const char *message, void *data) {
  (void)data;
  if (level == TRANSCRIBE_LOG_LEVEL_ERROR) fputs(message, stderr);
}

static void init_transcribe_backends(void) {
  if (TranscribeReady) return;
  transcribe_log_set(quiet, NULL);
  transcribe_init_backends_default();
  TranscribeReady = 1;
}

static int worked(int status, const char *what) {
  if (status) fprintf(stderr, "%s: %s\n", what, transcribe_status_string(status));
  return !status;
}

static struct transcribe_model_load_params on_processor(void) {
  struct transcribe_model_load_params p;
  transcribe_model_load_params_init(&p);
  p.backend = TRANSCRIBE_BACKEND_CPU;
  return p;
}

static struct transcribe_session *cohere_open(const char *path) {
  init_transcribe_backends();
  struct transcribe_model_load_params p = on_processor();
  struct transcribe_session_params session;
  transcribe_session_params_init(&session);
  int cores = sysconf(_SC_NPROCESSORS_ONLN);
  session.n_threads = cores > 9 ? 8 : cores > 2 ? cores - 2 : 1;         // on every core, any other work would hold it up
  struct transcribe_session *speech = NULL;
  return worked(transcribe_open(path, &p, &session, &speech), path) ? speech : NULL;
}
#endif

int speech_available(const char *path, const char *fallback_dir) {
  char gguf[4096], tiny_target[4096];
  return pick_engine(path, fallback_dir, gguf, tiny_target, 1) != ENGINE_NONE;
}

struct speech *speech_open(const char *path, const char *fallback_dir) {
  char gguf[4096], tiny_target[4096], primary_tiny[4096];
  resolve_paths(path, gguf, primary_tiny);
  enum engine_kind kind = pick_engine(path, fallback_dir, gguf, tiny_target, 1);
  if (kind == ENGINE_NONE) return NULL;

  struct speech *s = calloc(1, sizeof *s);
  if (!s) return NULL;
  s->kind = kind;
  const char *forced = getenv("DICTATE_ENGINE");
  s->auto_mode = (!forced || !*forced || strcmp(forced, "auto") == 0) && !ends_with(path ? path : "", ".tzf");
  snprintf(s->gguf, sizeof s->gguf, "%s", gguf);
  snprintf(s->tiny_primary, sizeof s->tiny_primary, "%s", primary_tiny);
  if (fallback_dir && *fallback_dir) snprintf(s->tiny_fallback, sizeof s->tiny_fallback, "%s", fallback_dir);

  if (kind == ENGINE_TINYASR) {
    // Pass only an explicit DICTATE_LANGUAGE so bilingual users in non-Cohere locales still get tinylid auto-detection.
    if (!Tiny.open(tiny_target, explicit_language())) {
      free(s);
      return NULL;
    }
    s->tiny_open = 1;
    snprintf(s->tiny_dir, sizeof s->tiny_dir, "%s", tiny_target);
    return s;
  }

#ifndef NO_TRANSCRIBE
  s->cohere = cohere_open(gguf);
  if (!s->cohere) {
    free(s);
    return NULL;
  }
  return s;
#else
  free(s);
  return NULL;
#endif
}

#ifndef NO_TRANSCRIBE
static const char *run_cohere(struct transcribe_session *session, const float *pcm, int samples, const char *language,
                              int allow_truncated) {
  struct transcribe_run_params p;
  transcribe_run_params_init(&p);
  p.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
  p.language = language;
  int status = transcribe_run(session, pcm, samples, &p);
  if (status && !(allow_truncated && status == TRANSCRIBE_ERR_OUTPUT_TRUNCATED)) {
    fprintf(stderr, "speech: %s\n", transcribe_status_string(status));
    return NULL;
  }
  return transcribe_full_text(session);
}
#endif

const char *speech_transcribe(struct speech *s, const float *pcm, int samples, const char *language, int allow_truncated) {
  if (!s || !pcm || samples <= 0) return NULL;
  if (s->auto_mode && language && *language) {
    char target[4096];
    const char *fb = s->tiny_fallback[0] ? s->tiny_fallback : NULL;
    if (s->kind == ENGINE_TINYASR) {
      if (resolve_tinyasr_target(s->tiny_primary, fb, language, target)) {
        if (strcmp(s->tiny_dir, target) != 0 && Tiny.open(target, NULL)) {
          snprintf(s->tiny_dir, sizeof s->tiny_dir, "%s", target);
        }
        return Tiny.run(pcm, samples, language, words_context());
      }
      if (cohere_supports_lang(language)) {
#ifndef NO_TRANSCRIBE
        if (!s->cohere && s->gguf[0] && access(s->gguf, R_OK) == 0) s->cohere = cohere_open(s->gguf);
        if (s->cohere) return run_cohere(s->cohere, pcm, samples, language, allow_truncated);
#endif
      }
    } else if (s->kind == ENGINE_COHERE && !cohere_supports_lang(language) && load_tinyasr_plugin(0)) {
      if (resolve_tinyasr_target(s->tiny_primary, fb, language, target)) {
        if ((!s->tiny_open || strcmp(s->tiny_dir, target) != 0) && Tiny.open(target, NULL)) {
          s->tiny_open = 1;
          snprintf(s->tiny_dir, sizeof s->tiny_dir, "%s", target);
        }
        if (s->tiny_open && strcmp(s->tiny_dir, target) == 0) {
          return Tiny.run(pcm, samples, language, words_context());
        }
      }
    }
  }
  if (s->kind == ENGINE_TINYASR) {
    return Tiny.run(pcm, samples, language, words_context());
  }
#ifndef NO_TRANSCRIBE
  return run_cohere(s->cohere, pcm, samples, language, allow_truncated);
#else
  (void)allow_truncated;
  return NULL;
#endif
}

int speech_is_cohere(const struct speech *s) {
  return s && s->kind == ENGINE_COHERE;
}

void speech_set_encoder(speech_encoder encoder) {
#ifndef NO_TRANSCRIBE
  transcribe_set_encoder(encoder);
#else
  (void)encoder;
#endif
}

void speech_set_reviser(speech_reviser reviser) {
#ifndef NO_TRANSCRIBE
  transcribe_set_reviser(reviser);
#else
  (void)reviser;
#endif
}

static float *floats(const int16_t *sound, int samples) {
  float *f = malloc(sizeof *f * (samples + 1));
  if (!f) return NULL;
  for (int i = 0; i < samples; i++) f[i] = sound[i] / 32768.f;
  return f;
}

// 0 when Omi can't hear. The functions below then mustn't be used.
int hear_load(const char *speech, const char *detector) {
#ifndef NO_TRANSCRIBE
  struct transcribe_model *model = NULL;
  if (Detector) return 1;
  const char *fallback = getenv("DICTATE_MODELS");
  if (!fallback || !*fallback) fallback = MODELS;
  struct speech *opened = speech_open(speech, fallback);
  if (!opened) return 0;
  init_transcribe_backends();
  struct transcribe_model_load_params p = on_processor();
  if (!worked(transcribe_model_load_file(detector, &p, &model), detector) ||
      !worked(transcribe_vad_session_init(model, NULL, &Detector), detector)) {
    if (opened->tiny_open) Tiny.close();
    free(opened);
    return 0;
  }
  Speech = opened;
  load_words();
  return 1;
#else
  (void)speech; (void)detector;
  fprintf(stderr, "speech: Omi voice detector requires libtranscribe (build with TRANSCRIBE=1)\n");
  return 0;
#endif
}

// How likely someone speaks in the next 512 samples, from 0 to 1, or below 0 when it failed.
float hear_voice(const int16_t *sound, int samples) {
#ifndef NO_TRANSCRIBE
  float *f = floats(sound, samples);
  if (!f) return -1;
  int ok = worked(transcribe_vad_stream_feed(Detector, f, samples), "detector");
  free(f);
  const float *likely = ok ? transcribe_vad_probs(Detector) : NULL;     // none for less than 512 samples
  return likely ? *likely : -1;
#else
  (void)sound; (void)samples;
  return -1;
#endif
}

void hear_afresh(void) {
#ifndef NO_TRANSCRIBE
  transcribe_vad_stream_reset(Detector);                                 // what comes next has nothing to do with what came before
#endif
}

// What was said, valid until the next call. NULL when it failed, also when only the start was heard: a "yes" may have had a "but" after it.
const char *hear_words(const int16_t *sound, int samples, const char *language) {
  float *f = floats(sound, samples);
  if (!f) return NULL;
  const char *t = speech_transcribe(Speech, f, samples, language, 0);
  free(f);
  static char *words;
  free(words);
  return words = t ? spell_names(t) : NULL;
}
