// dictate start COMMAND...   record the microphone in the background; COMMAND gets the text as its last argument
// dictate stop | cancel      finish the recording, or throw it away
// dictate toggle COMMAND...  stop when recording, start otherwise
// dictate status             "recording" or "idle"
// dictate file RECORDING...  print the text of raw 16 kHz mono 16-bit recordings
// With DICTATE_LIVE=1, COMMAND runs at every pause with what was said since the last one, instead of once at the end.
// There is no daemon: the models load while you speak, and the program is gone once the text is delivered.
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <transcribe.h>
#include <unistd.h>
#include "dictate.h"

enum { RATE = 16000, FRAME = RATE / 100 * 3, LONGEST = RATE * 60 * 30 };
static struct transcribe_session *Speech;
static volatile sig_atomic_t Signal;
static pid_t Recorder;
static char *Raw;                                        // heard, not yet delivered
static int Delivered;

static void quiet(transcribe_log_level level, const char *message, void *data) {
  (void)data;
  if (level == TRANSCRIBE_LOG_LEVEL_ERROR) fputs(message, stderr);
}

static const char *model(const char *name) {
  static char path[4096];
  const char *dir = getenv("DICTATE_MODELS");
  snprintf(path, sizeof path, "%s/%s", dir ? dir : MODELS, name);
  return path;
}

static pthread_t Npu;
static int HasNpu;

static void *load_npu(void *library) {
  int (*npu_load)(const char *, const char *) = dlsym(library, "npu_load");
  char cache[4096], network[4096];
  const char *dir = getenv("XDG_CACHE_HOME");
  snprintf(cache, sizeof cache, "%s%s/omarchy-dictation", dir ? dir : getenv("HOME"), dir ? "" : "/.cache");
  snprintf(network, sizeof network, "%s", model("speech-npu.xml"));
  if (npu_load(network, cache)) transcribe_set_encoder(dlsym(library, "npu_encode"));
  return NULL;
}

static int load(void) {
  Raw = calloc(1, 1);
  transcribe_log_set(quiet, NULL);
  transcribe_init_backends_default();
  struct transcribe_model_load_params p;
  transcribe_model_load_params_init(&p);
  p.backend = TRANSCRIBE_BACKEND_CPU;
  struct transcribe_session_params session;
  transcribe_session_params_init(&session);
  int cores = sysconf(_SC_NPROCESSORS_ONLN);
  session.n_threads = cores > 9 ? 8 : cores > 2 ? cores - 2 : 1;         // on every core, any other work would hold it up
  int status = transcribe_open(model("speech.gguf"), &p, &session, &Speech);
  if (status) { fprintf(stderr, "dictate: %s: %s\n", model("speech.gguf"), transcribe_status_string(status)); return 0; }
  clean_load(model("cleanup.bin"));
  load_words();
  void *library = access("/dev/accel/accel0", R_OK) ? NULL : dlopen("dictate-npu.so", RTLD_NOW);
  HasNpu = library && !pthread_create(&Npu, NULL, load_npu, library);    // the processor does the work until it's ready
  return 1;
}

static int runtime(const char *name) {
  char path[4096];
  const char *dir = getenv("XDG_RUNTIME_DIR");
  snprintf(path, sizeof path, "%s/%s", dir ? dir : "/tmp", name);
  return open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
}

static int Lock, Turn = -1;

static void wait_turn(void) {                            // text goes out in the order it was spoken
  if (Turn < 0) flock(Turn = runtime("dictate.turn"), LOCK_EX);
}

static void recorded(void) {                             // from here a new recording may start
  while (waitpid(Recorder, NULL, 0) < 0 && errno == EINTR);
  Recorder = 0;
  wait_turn();
  close(Lock);
}

// Adds what the model hears to Raw.
static void transcribe(const int16_t *sound, int n) {
  struct transcribe_run_params p;
  float *f = malloc(sizeof *f * n);
  for (int i = 0; i < n; i++) f[i] = sound[i] / 32768.f;
  transcribe_run_params_init(&p);
  p.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
  int status = transcribe_run(Speech, f, n, &p);
  free(f);
  if (status && status != TRANSCRIBE_ERR_OUTPUT_TRUNCATED) { fprintf(stderr, "dictate: %s\n", transcribe_status_string(status)); return; }
  const char *t = transcribe_full_text(Speech);
  while (*t == ' ') t++;
  size_t used = strlen(Raw);
  if (*t) Raw = realloc(Raw, used + strlen(t) + 2), sprintf(Raw + used, "%s%s", used ? " " : "", t);
}

// The speech model writes fourteen languages and doesn't say which it heard. Text is English when more words speak for it than against it.
static int is_english(const char *text) {
  static const char *yes = " the and is to of it that you we be are have for with this not at was will can they from what my your i uh so but if or "
      "by as he she his her our their has had do did does get got go let let there here when where who why how which all "
      "just like then than out up about into over one two three four five seven eight nine ten eleven twelve thirteen fourteen "
      "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
      "first third fourth fifth half dollars dollar gigabytes megabytes percent please thanks thank hello hey hi "
      "yes yeah okay good new open send call write make meet check use add need want would could should ",
    *no = " der das und ist nicht ich ein eine zu den mit auf wir sie le les des est et pas je vous nous une pour dans du que qui el "
      "los las es por para una con del se il che di non sono per della un os uma em com isso het een van dat niet ik je op zijn "
      "voor w z na nie jest się la de en ";
  int balance = 0;
  for (const char *c = text; *c;) {
    char word[34] = " ";
    int n = 1, foreign = 0;
    while (*c && !isalpha((uint8_t)*c) && (uint8_t)*c < 0xC3) c++;
    for (; isalpha((uint8_t)*c) || (uint8_t)*c >= 0x80; c++) {
      foreign |= (uint8_t)*c >= 0xC3 && (uint8_t)*c != 0xE2;             // a letter outside ASCII, not a dash or a quote
      if (n < 32) word[n++] = tolower((uint8_t)*c);
    }
    strcpy(word + n, " ");
    if (n > 1) balance += strstr(yes, word) ? 1 : foreign || strstr(no, word) ? -1 : 0;
  }
  return balance > 0;
}

// Writes Raw out the way people type and hands it to the command, or prints it.
static void deliver(char **command) {
  if (!*Raw) return;
  const char *t = spell_names(Raw);
  char *line;
  int english = is_english(t);                           // before cleaning, as an "uh" tells too
  t = clean(t);
  if (english) t = format_numbers(t);                    // which knows only English
  if (asprintf(&line, "%s%s", Delivered++ ? " " : "", t) < 0) exit(1);
  *Raw = 0;
  if (!command) { fputs(line, stdout); return; }
  int args = 0;
  while (command[args]) args++;
  char *run[args + 2];
  memcpy(run, command, sizeof *run * args);
  run[args] = line; run[args + 1] = NULL;
  wait_turn();
  pid_t pid = fork();
  if (!pid) { signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL); execvp(*run, run); perror(*run); _exit(127); }
  while (waitpid(pid, NULL, 0) < 0 && errno == EINTR);
}

static float loudness(const int16_t *s) {                 // of one frame, from 0 to 1
  float sum = 0;
  for (int i = 0; i < FRAME; i++) sum += (float)s[i] * s[i];
  return sqrtf(sum / FRAME) / 32768;
}

static int quieter(const void *a, const void *b) { return (*(float *)a > *(float *)b) - (*(float *)a < *(float *)b); }

static float Loud;                                       // how loud the loud parts of the speech before a pause were

// On silence or a click the model makes words up. Speech is six frames above -50 dB, or for a quiet microphone
// above -68 dB and three times the background, which is the quietest tenth. The last few seconds may be
// what was left after a pause, and are speech when they are at least a quarter as loud as what came before.
static int has_speech(const int16_t *s, int n, int last) {
  int frames = n / FRAME, spoken = 0;
  float *level = malloc(sizeof *level * (frames + 1));
  for (int i = 0; i < frames; i++) level[i] = loudness(s + i * FRAME);
  qsort(level, frames, sizeof *level, quieter);
  float least = fminf(.003f, fmaxf(.0004f, frames ? 3 * level[frames / 10] : 0));
  for (int i = 0; i < frames; i++) spoken += level[i] > least;
  int speech = spoken >= 6 && (!last || n > 5 * RATE || level[frames - 1] > Loud / 4);
  if (speech) Loud = level[frames * 9 / 10];
  free(level);
  return speech;
}

// Reads sound until it ends. Long dictations are transcribed at pauses along the way, so there is little left to do at the end.
static void listen_to(int fd, char **command) {
  const char *set = getenv("DICTATE_LIVE");
  int live = set && !strcmp(set, "1"), least = live ? RATE : 16 * RATE, pause = live ? RATE * 7 / 10 : RATE / 2;
  size_t size = 1 << 20, used = 0;                       // bytes
  int from = 0, at = 0, quiet = 0;                       // samples: the untranscribed part, how far we looked, the pause so far
  float loudest = 0;
  char *b = malloc(size);
  int16_t *s;
  Loud = 0;
  for (ssize_t got; (got = read(fd, b + used, size - used)) > 0 || (got < 0 && errno == EINTR);) {
    if (got < 0) continue;
    if ((used += got) == size) b = realloc(b, size *= 2);
    for (s = (int16_t *)b; at + FRAME <= (int)(used / 2); at += FRAME) {
      float level = loudness(s + at);
      if (level > loudest) loudest = level;
      quiet = level < loudest / 10 ? quiet + FRAME : 0;
      if (quiet < pause || at - from < least || Signal == SIGTERM || !has_speech(s + from, at - from, 0)) continue;
      transcribe(s + from, at - quiet / 2 - from);
      from = at - quiet / 2; quiet = 0; loudest = 0;
      if (live) deliver(command);
    }
    if (used >= 2ul * LONGEST && Recorder) kill(Recorder, SIGTERM);
  }
  s = (int16_t *)b;
  if (command) recorded();
  if (Signal != SIGTERM && has_speech(s + from, used / 2 - from, 1)) transcribe(s + from, used / 2 - from);
  if (Signal != SIGTERM) deliver(command);
  free(b);
}

static void finish(int signal) {                         // the recorder ends, and listen_to() with it
  Signal = signal;
  if (Recorder) kill(Recorder, SIGTERM);
}

static void record(char **command) {
  int pipe[2];
  if (pipe2(pipe, O_CLOEXEC)) exit(1);
  fcntl(pipe[1], F_SETPIPE_SZ, 1 << 20);                 // half a minute of sound, for a slow first load of the models
  if (!(Recorder = fork())) {
    sigset_t none;
    sigemptyset(&none);
    sigprocmask(SIG_SETMASK, &none, NULL);
    dup2(pipe[1], 1);
    execlp("pw-record", "pw-record", "--raw", "--rate=16000", "--channels=1", "--format=s16", "--latency=20ms", "--media-role=Communication",
           "--properties={ node.name = dictate, application.name = Dictation }", "-", NULL);
    _exit(127);
  }
  close(pipe[1]);
  struct sigaction act = {.sa_handler = finish};
  sigset_t none;
  sigaction(SIGINT, &act, NULL); sigaction(SIGTERM, &act, NULL);
  sigemptyset(&none);
  sigprocmask(SIG_SETMASK, &none, NULL);

  if (!load()) { kill(Recorder, SIGTERM); exit(1); }
  listen_to(pipe[0], command);
  close(Turn);
  if (HasNpu) pthread_join(Npu, NULL);                   // the first time, it is still being prepared for the next dictation
  exit(0);
}

int main(int argc, char **argv) {
  const char *verb = argc > 1 ? argv[1] : "";
  if (!strcmp(verb, "file")) {
    if (!load()) return 1;
    if (HasNpu) pthread_join(Npu, NULL);
    for (int i = 2; i < argc; i++) {
      int fd = open(argv[i], O_RDONLY);
      if (fd < 0) return perror(argv[i]), 1;
      listen_to(fd, NULL);
      putchar('\n');
      Delivered = 0;
      close(fd);
    }
    return 0;
  }
  int pid = 0;
  Lock = runtime("dictate.lock");
  int recording = flock(Lock, LOCK_EX | LOCK_NB) != 0;   // the recording holds the lock, so a crash can't leave one behind
  if (recording && pread(Lock, &pid, sizeof pid, 0) != sizeof pid) return 1;
  if (!strcmp(verb, "status")) return puts(recording ? "recording" : "idle"), 0;
  int start = !strcmp(verb, "start"), toggle = !strcmp(verb, "toggle"), cancel = !strcmp(verb, "cancel");
  if ((!start && !toggle && !cancel && strcmp(verb, "stop")) || ((start || toggle) && argc < 3)) {
    fputs("Usage: dictate start|toggle COMMAND... | stop | cancel | status | file RECORDING...\n", stderr);
    return 2;
  }
  if (recording && start) return 0;
  if (recording) return kill(pid, cancel ? SIGTERM : SIGINT) || flock(Lock, LOCK_EX);   // back once a new recording can start
  if (!start && !toggle) return 0;
  if (access(model("speech.gguf"), R_OK)) { fprintf(stderr, "dictate: %s: %s\n", model("speech.gguf"), strerror(errno)); return 1; }
  sigset_t both;
  sigemptyset(&both); sigaddset(&both, SIGINT); sigaddset(&both, SIGTERM);
  sigprocmask(SIG_BLOCK, &both, NULL);                   // a stop that comes at once waits until the recorder runs
  if ((pid = fork())) return pwrite(Lock, &pid, sizeof pid, 0) != sizeof pid;
  setsid();
  record(argv + 2);
}
