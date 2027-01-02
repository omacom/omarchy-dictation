// The speech model, as dictate opens it. And libomarchy-speech.so, which Omi hears with: the same model, and one that tells when
// someone speaks, behind a few functions that stay the same when transcribe.cpp changes. The sound is 16 kHz mono 16-bit.
// With DICTATE_ENGINE=tinyasr, transcription routes through the optional dictate-tinyasr.so plugin instead of Cohere.
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <transcribe.h>
#include <transcribe/vad.h>
#include <unistd.h>
#include "dictate.h"

struct speech {
  struct transcribe_session *cohere;
  void *tinyasr;
};

static speech *Speech;
static struct transcribe_vad_session *Detector;
static int BackendsReady;

static struct {
  int tried;
  int (*available)(const char *path, const char *fallback_dir);
  void *(*open)(const char *path, const char *fallback_dir);
  const char *(*run)(void *ctx, const float *sound, int samples, const char *language, const char *context);
  void (*reset)(void *ctx);
} Tiny;

static int want_tinyasr(void) {
  const char *e = getenv("DICTATE_ENGINE");
  if (!e || !*e || !strcmp(e, "cohere")) return 0;
  if (!strcmp(e, "tinyasr")) return 1;
  fprintf(stderr, "dictate: unknown DICTATE_ENGINE '%s' (expected cohere or tinyasr)\n", e);
  return -1;
}

static int load_tinyasr(void) {
  if (Tiny.tried) return Tiny.open != NULL;
  Tiny.tried = 1;
  void *lib = dlopen("dictate-tinyasr.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "dictate: dictate-tinyasr.so: %s\n", dlerror()); return 0; }
  Tiny.available = dlsym(lib, "tinyasr_plugin_available");
  Tiny.open = dlsym(lib, "tinyasr_plugin_open");
  Tiny.run = dlsym(lib, "tinyasr_plugin_run");
  Tiny.reset = dlsym(lib, "tinyasr_plugin_reset");
  if (!Tiny.available || !Tiny.open || !Tiny.run || !Tiny.reset) {
    fprintf(stderr, "dictate: dictate-tinyasr.so: missing plugin symbols\n");
    Tiny.open = NULL;
    return 0;
  }
  return 1;
}

static void quiet(transcribe_log_level level, const char *message, void *data) {
  (void)data;
  if (level == TRANSCRIBE_LOG_LEVEL_ERROR) fputs(message, stderr);
}

static void init_backends(void) {
  if (BackendsReady) return;
  transcribe_log_set(quiet, NULL);
  transcribe_init_backends_default();
  BackendsReady = 1;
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

static void parent_dir(const char *path, char out[4096]) {
  if (!path || !*path) { out[0] = 0; return; }
  size_t n = strlen(path);
  if (n > 5 && !strcmp(path + n - 5, ".gguf")) {
    const char *slash = strrchr(path, '/');
    if (slash) snprintf(out, 4096, "%.*s", (int)(slash - path), path);
    else strcpy(out, ".");
  } else {
    snprintf(out, 4096, "%s", path);
  }
}

static void tinyasr_dirs(const char *speech_path, const char *fallback_dir, char primary[4096], char fallback[4096]) {
  const char *env = getenv("DICTATE_MODELS");
  if (env && *env) {
    snprintf(primary, 4096, "%s", env);
    parent_dir(speech_path, fallback);
  } else {
    parent_dir(speech_path, primary);
    parent_dir(fallback_dir, fallback);
  }
}

int speech_available(const char *speech_path, const char *fallback_dir) {
  int mode = want_tinyasr();
  if (mode < 0) return 0;
  if (mode == 1) {
    char dir[4096], fb[4096];
    tinyasr_dirs(speech_path, fallback_dir, dir, fb);
    if (!load_tinyasr()) return 0;
    if (!Tiny.available(dir, fb[0] ? fb : NULL)) {
      fprintf(stderr, "dictate: no TinyASR .tzf pack and silero_vad.onnx in %s%s%s\n",
              dir, fb[0] && strcmp(dir, fb) ? " or " : "",
              fb[0] && strcmp(dir, fb) ? fb : "");
      return 0;
    }
    return 1;
  }
  if (access(speech_path, R_OK)) {
    fprintf(stderr, "dictate: %s: %s\n", speech_path, strerror(errno));
    return 0;
  }
  return 1;
}

speech *speech_open(const char *speech_path, const char *fallback_dir) {
  int mode = want_tinyasr();
  if (mode < 0) return NULL;
  speech *s = calloc(1, sizeof *s);
  if (!s) return NULL;
  if (mode == 1) {
    char dir[4096], fb[4096];
    tinyasr_dirs(speech_path, fallback_dir, dir, fb);
    if (!load_tinyasr() || !(s->tinyasr = Tiny.open(dir, fb[0] ? fb : NULL))) { free(s); return NULL; }
    return s;
  }
  init_backends();
  struct transcribe_model_load_params p = on_processor();
  struct transcribe_session_params session;
  transcribe_session_params_init(&session);
  int cores = sysconf(_SC_NPROCESSORS_ONLN);
  session.n_threads = cores > 9 ? 8 : cores > 2 ? cores - 2 : 1;         // on every core, any other work would hold it up
  if (!worked(transcribe_open(speech_path, &p, &session, &s->cohere), speech_path)) { free(s); return NULL; }
  return s;
}

int speech_is_tinyasr(const speech *s) { return s && s->tinyasr != NULL; }

const char *speech_run(speech *s, const float *sound, int samples, const char *language, const char *context, int allow_truncated) {
  if (!s) return NULL;
  if (s->tinyasr) return Tiny.run(s->tinyasr, sound, samples, language, context);
  struct transcribe_run_params p;
  transcribe_run_params_init(&p);
  p.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
  p.language = language;
  int status = transcribe_run(s->cohere, sound, samples, &p);
  if (status && (!allow_truncated || status != TRANSCRIBE_ERR_OUTPUT_TRUNCATED)) {
    fprintf(stderr, "speech: %s\n", transcribe_status_string(status));
    return NULL;
  }
  return transcribe_full_text(s->cohere);
}

void speech_reset(speech *s) {
  if (s && s->tinyasr) Tiny.reset(s->tinyasr);
}

void speech_set_encoder(speech *s, int (*encode)(const float *, int, int, float *, int)) {
  if (s && s->cohere) transcribe_set_encoder(encode);
}

static float *floats(const int16_t *sound, int samples) {
  float *f = malloc(sizeof *f * (samples + 1));
  for (int i = 0; i < samples; i++) f[i] = sound[i] / 32768.f;
  return f;
}

// 0 when Omi can't hear. The functions below then mustn't be used.
int hear_load(const char *speech_path, const char *detector) {
  struct transcribe_model *model = NULL;
  if (Detector) return 1;
  const char *fallback = NULL;
#ifdef MODELS
  fallback = MODELS;
#endif
  if (!(Speech = speech_open(speech_path, fallback))) return 0;
  init_backends();
  struct transcribe_model_load_params p = on_processor();
  if (!worked(transcribe_model_load_file(detector, &p, &model), detector) ||
      !worked(transcribe_vad_session_init(model, NULL, &Detector), detector)) return 0;
  load_words();
  return 1;
}

// How likely someone speaks in the next 512 samples, from 0 to 1, or below 0 when it failed.
float hear_voice(const int16_t *sound, int samples) {
  float *f = floats(sound, samples);
  int ok = worked(transcribe_vad_stream_feed(Detector, f, samples), "detector");
  free(f);
  const float *likely = ok ? transcribe_vad_probs(Detector) : NULL;     // none for less than 512 samples
  return likely ? *likely : -1;
}

void hear_afresh(void) {
  transcribe_vad_stream_reset(Detector);                                 // what comes next has nothing to do with what came before
  speech_reset(Speech);
}

// What was said, valid until the next call. NULL when it failed, also when only the start was heard: a "yes" may have had a "but" after it.
const char *hear_words(const int16_t *sound, int samples, const char *language) {
  float *f = floats(sound, samples);
  const char *text = speech_run(Speech, f, samples, language, words_context(), 0);
  free(f);
  static char *words;
  free(words);
  return words = text ? spell_names(text) : NULL;
}
