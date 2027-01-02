// Gets the user's own words right, listed one to a line in ~/.config/omarchy-dictation/words. Where the transcript has something
// that looks like one of them, the speech model says how well the sound fits the sentence with it.
#define _GNU_SOURCE
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dictate.h"

enum { LONGEST = 64, MOST = 1024, TRIES = 4 };           // a try takes the speech model about as long as three spoken words
static const float ALIKE = .35f;                         // the most a word may differ, as a share of its length
static char **Words;
static int Count, Listed;                                // the words the user listed come first
static int (*Common)(const char *, int, int *);

static int letter(char c) { return !isascii((uint8_t)c) || isalnum((uint8_t)c); }

static float swap(char a, char b) {                      // the cost of hearing one letter as another
  static const char *close[] = {"aeiouyhw", "ckgqx", "szcx", "dt", "bp", "vfw", "mn", "jgyi", "lr"};
  if (a == b) return 0;
  for (size_t i = 0; i < sizeof close / sizeof *close; i++) if (strchr(close[i], a) && strchr(close[i], b)) return .4f;
  return 1;
}

static int squash(const char *s, int n, char *out) {     // letters only, lower case, no doubles
  int k = 0;
  for (int i = 0; i < n && k < LONGEST; i++) if (letter(s[i])) { out[k] = tolower((uint8_t)s[i]); k += !k || out[k] != out[k - 1]; }
  return k;
}

static float distance(const char *a, int n, const char *b, int m) {
  float row[LONGEST + 1];
  for (int j = 0; j <= m; j++) row[j] = .8f * j;
  for (int i = 1; i <= n; i++) {
    float corner = row[0];
    row[0] = .8f * i;
    for (int j = 1; j <= m; j++) {
      float best = fminf(corner + swap(a[i - 1], b[j - 1]), .8f + fminf(row[j], row[j - 1]));
      corner = row[j]; row[j] = best;
    }
  }
  return row[m];
}

struct guess { int from, to, word; float off; };

static int closer(const void *a, const void *b) {
  float d = ((struct guess *)a)->off - ((struct guess *)b)->off;
  return (d > 0) - (d < 0);
}

static int listed(const char *text) {                    // whether one of the words is already here, as the user writes it
  for (int w = 0; w < Count; w++) {
    int size = strlen(Words[w]);
    if (!strncmp(text, Words[w], size) && !letter(text[size])) return size;
  }
  return 0;
}

// The places in the text that look like one of the words, the closest first.
static int look(const char *text, struct guess *found, int most) {
  int count = 0;
  for (int at = 0; text[at]; at++) {
    if (!letter(text[at]) || (at && letter(text[at - 1]))) continue;
    for (int end = at, words = 0; words < 3 && letter(text[end]) && !listed(text + end); words++, end++) {     // up to three words may be one
      while (letter(text[end])) end++;
      char heard[LONGEST], word[LONGEST];
      int n = squash(text + at, end - at, heard);
      struct guess best = {at, end, -1, ALIKE};
      int usable = !words && Common && Common(text + at, end - at, NULL) ? Listed : Count;       // only the user's own replace a common word
      for (int w = 0; w < usable; w++) {
        int m = squash(Words[w], strlen(Words[w]), word);
        if (abs(n - m) > ALIKE * (n > m ? n : m)) continue;
        float off = distance(heard, n, word, m) / (n > m ? n : m);
        if (off < best.off) best.off = off, best.word = w;
      }
      if (best.word >= 0 && count < most) found[count++] = best;
      if (!text[end] || !strchr(" -'", text[end])) break;
    }
    at += listed(text + at);
    if (!text[at]) break;
  }
  qsort(found, count, sizeof *found, closer);
  return count;
}

static const char *revise(const char *text, float (*score)(const char *, void *), void *context) {
  static char now[8192];
  char other[sizeof now];
  struct guess found[256];
  if (strlen(text) >= sizeof now - LONGEST) return NULL;
  strcpy(now, text);
  float likely = 0;                                      // of the text so far; a real one is below 0
  for (int tries = 0, i = 0, count = look(now, found, 256); tries < TRIES && i < count; tries++) {
    struct guess g = found[i++];
    snprintf(other, sizeof other, "%.*s%s%s", g.from, now, Words[g.word], now + g.to);
    if (!likely) likely = score(now, context);
    float p = score(other, context);
    if (p < -1e8f || likely - p > 26 - 40 * g.off || strlen(other) >= sizeof now - LONGEST) continue;      // not scored, or too unlikely
    strcpy(now, other);
    likely = p;
    count = look(now, found, 256);
    i = 0;
  }
  return strcmp(now, text) ? now : NULL;
}

static char *Context;
static int ContextCount;

static void add_word(const char *word, int n) {
  if (n < 2 || n >= LONGEST || Count == MOST) return;
  for (int i = 0; i < Count; i++) if (!strncmp(Words[i], word, n) && !Words[i][n]) return;
  Words = realloc(Words, sizeof *Words * (Count + 1));
  Words[Count++] = strndup(word, n);
  speech_set_reviser(revise);
}

const char *words_context(void) {
  if (!Count) return NULL;
  if (Context && ContextCount == Count) return Context;
  size_t total = 1;
  for (int i = 0; i < Count; i++) total += strlen(Words[i]) + 1;
  char *buf = realloc(Context, total);
  if (!buf) return NULL;
  Context = buf;
  size_t pos = 0;
  for (int i = 0; i < Count; i++) {
    if (i) Context[pos++] = ' ';
    size_t len = strlen(Words[i]);
    memcpy(Context + pos, Words[i], len);
    pos += len;
  }
  Context[pos] = '\0';
  ContextCount = Count;
  return Context;
}

void load_words(void) {
  const char *dir = getenv("XDG_CONFIG_HOME");
  char path[4096], *line = NULL;
  size_t room = 0;
  snprintf(path, sizeof path, "%s%s/omarchy-dictation/words", dir ? dir : getenv("HOME"), dir ? "" : "/.config");
  FILE *f = fopen(path, "r");
  if (!f) return;
  for (ssize_t n; (n = getline(&line, &room, f)) > 0;) {
    while (n && isspace((uint8_t)line[n - 1])) n--;
    if (*line != '#') add_word(line, n);
  }
  free(line);
  fclose(f);
  Listed = Count;
}

void add_name(const char *word, int n, int (*common)(const char *, int, int *)) {
  int name;
  Common = common;
  if (!common(word, n, &name) && name) add_word(word, n);
}
