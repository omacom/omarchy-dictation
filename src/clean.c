// Marks each spoken word keep or delete with a small BERT encoder, in any of the languages it learned, and prints the kept words. It can only remove
// words, so it never answers, rewrites or invents. Then numbers, times and addresses are written the way people type them.
// Any problem with the model leaves the words as they were.
#define _GNU_SOURCE
#include <ctype.h>
#include <fcntl.h>
#include <locale.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <wctype.h>

enum { MAXTOK = 256, MAXTEXT = 1 << 16, UNKNOWN = 100, OPEN, CLOSE };
typedef struct { int32_t magic, vocab, dim, layers, heads, ffn, positions, vocab_bytes; float threshold; } Header;
static const Header *H;
static const char **Piece;          // vocabulary, by id
static int *Hash, HashSize;
static const uint8_t *Next;         // next tensor in the file
static locale_t Unicode;

// Tensors are rows of int8 with one float scale per row, except vectors, which are plain floats.
typedef struct { const float *scale; const int8_t *q; int rows, cols; } Mat;
static const float *vec(int n) { const float *p = (const float *)Next; Next += 4 * (size_t)n; return p; }
static Mat mat(int r, int c) { Mat m = {vec(r), (const int8_t *)Next, r, c}; Next += ((size_t)r * c + 3) & ~3ul; return m; }

typedef struct { Mat w; const float *b; } Lin;
static Lin lin(int in, int out) { Lin l; l.w = mat(out, in); l.b = vec(out); return l; }
typedef struct { const float *g, *b; } Norm;
static Norm norm_(int d) { Norm n; n.g = vec(d); n.b = vec(d); return n; }

// Both sides are bytes, which processors multiply many times faster than floats.
#define DOT(name) static int name(const uint8_t *x, const int8_t *q, int n) { int s = 0; for (int i = 0; i < n; i++) s += x[i] * q[i]; return s; }
DOT(dot_any)
static int (*dot)(const uint8_t *, const int8_t *, int) = dot_any;
#ifdef __x86_64__
__attribute__((target("avx2"))) DOT(dot_avx2)
__attribute__((target("avxvnni"))) DOT(dot_avxvnni)
__attribute__((target("avx512vnni,avx512vl"))) DOT(dot_avx512vnni)
static void pick_dot(void) {
  if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl")) dot = dot_avx512vnni;
  else if (__builtin_cpu_supports("avxvnni")) dot = dot_avxvnni;
  else if (__builtin_cpu_supports("avx2")) dot = dot_avx2;
}
#else
static void pick_dot(void) {}
#endif
// y = Wx + b for n tokens. Each token's numbers become bytes around 128, with a scale of their own.
static void apply(const Lin *l, const float *x, float *y, int n) {
  int in = l->w.cols, out = l->w.rows;
  uint8_t *b = malloc((size_t)n * in);
  float scale[n];
#pragma omp parallel
  {
#pragma omp for
    for (int i = 0; i < n; i++) {
      float top = 1e-9f;
      for (int c = 0; c < in; c++) top = fmaxf(top, fabsf(x[i * in + c]));
      scale[i] = top / 127;
      for (int c = 0; c < in; c++) b[i * in + c] = (int)(x[i * in + c] / scale[i] + 128.5f);
    }
#pragma omp for
    for (int r = 0; r < out; r++) {
      const int8_t *q = l->w.q + (size_t)r * in;
      int sum = 0;
      for (int c = 0; c < in; c++) sum += q[c];
      for (int i = 0; i < n; i++) y[i * out + r] = (dot(b + i * in, q, in) - 128 * sum) * scale[i] * l->w.scale[r] + l->b[r];
    }
  }
  free(b);
}
static void normalize(const Norm *n, float *x, int d) {
  float m = 0, v = 0;
  for (int i = 0; i < d; i++) m += x[i];
  m /= d;
  for (int i = 0; i < d; i++) v += (x[i] - m) * (x[i] - m);
  v = 1 / sqrtf(v / d + 1e-12f);
  for (int i = 0; i < d; i++) x[i] = (x[i] - m) * v * n->g[i] + n->b[i];
}
static float gelu(float x) { return .5f * x * (1 + erff(x * .70710678f)); }

static uint32_t hash(const char *s, int n) { uint32_t h = 2166136261u; while (n--) h = (h ^ (uint8_t)*s++) * 16777619u; return h; }
static int find(const char *s, int n) {
  for (uint32_t i = hash(s, n) % HashSize; Hash[i] >= 0; i = (i + 1) % HashSize)
    if (!strncmp(Piece[Hash[i]], s, n) && !Piece[Hash[i]][n]) return Hash[i];
  return -1;
}
// The longest piece that fits, again and again; "##" marks one inside a word. -1 when there is no room.
static int pieces(const char *word, int n, int *id, int room) {
  char t[66] = "##";
  int k = 0;
  for (int i = 0, f; i < n; i = f) {
    int x = -1;
    for (f = i + 64 < n ? i + 64 : n; f > i; f--) {
      memcpy(t + 2, word + i, f - i);
      if (!i) x = find(t + 2, f - i);
      if (x < 0) x = find(t, f - i + 2);
      if (x >= 0) break;
    }
    if (x < 0) for (x = UNKNOWN, f = i + 1; f < n && (word[f] & 0xC0) == 0x80;) f++;
    if (k == room) return -1;
    id[k++] = x;
  }
  return k;
}

static void encode(const int *id, int n, float *x) {   // x: the last hidden states, dim for each token
  int D = H->dim, K = H->heads, S = D / K;
  Mat we = mat(H->vocab, D), pe = mat(H->positions, D);
  Norm en = norm_(D);
  float *q = calloc(n, 4 * D), *k = calloc(n, 4 * D), *v = calloc(n, 4 * D), *o = calloc(n, 4 * D), *f = calloc(n, 4 * H->ffn);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < D; j++) x[i * D + j] = we.q[(size_t)id[i] * D + j] * we.scale[id[i]] + pe.q[i * D + j] * pe.scale[i];
    normalize(&en, x + i * D, D);
  }
  for (int l = 0; l < H->layers; l++) {
    Lin lq = lin(D, D), lk = lin(D, D), lv = lin(D, D), lo = lin(D, D);
    Norm n1 = norm_(D);
    Lin up = lin(D, H->ffn), down = lin(H->ffn, D);
    Norm n2 = norm_(D);
    apply(&lq, x, q, n), apply(&lk, x, k, n), apply(&lv, x, v, n);
    memset(o, 0, 4ul * n * D);
#pragma omp parallel for collapse(2)
    for (int h = 0; h < K; h++)
      for (int i = 0; i < n; i++) {
        float a[MAXTOK], top = -1e30f, sum = 0;
        for (int j = 0; j < n; j++) {
          float s = 0;
          for (int c = 0; c < S; c++) s += q[i * D + h * S + c] * k[j * D + h * S + c];
          a[j] = s / sqrtf(S);
          if (a[j] > top) top = a[j];
        }
        for (int j = 0; j < n; j++) sum += a[j] = expf(a[j] - top);
        for (int j = 0; j < n; j++) for (int c = 0; c < S; c++) o[i * D + h * S + c] += a[j] / sum * v[j * D + h * S + c];
      }
    apply(&lo, o, q, n);
    for (int i = 0; i < n * D; i++) x[i] += q[i];
    for (int i = 0; i < n; i++) normalize(&n1, x + i * D, D);
    apply(&up, x, f, n);
#pragma omp parallel for
    for (int i = 0; i < n * H->ffn; i++) f[i] = gelu(f[i]);
    apply(&down, f, q, n);
    for (int i = 0; i < n * D; i++) x[i] += q[i];
    for (int i = 0; i < n; i++) normalize(&n2, x + i * D, D);
  }
  free(q), free(k), free(v), free(o), free(f);
}

typedef struct { const char *s; int n, gap; float keep; } Word;   // gap: a space comes before it
static int ends(char c) { return c == '.' || c == '?' || c == '!'; }
static int closes(const Word *w) {                     // ends a sentence in any script
  return ends(w->s[w->n - 1]) || (w->n > 1 && !memcmp(w->s + w->n - 2, "؟", 2)) || (w->n == 3 && (!memcmp(w->s, "。", 3) || !memcmp(w->s, "？", 3) || !memcmp(w->s, "！", 3)));
}
int alone(const char *s) {                             // Chinese and Japanese have no spaces: every character is a word
  uint8_t c = *s;
  return ((c >= 0xE3 && c <= 0xE9) || (c == 0xEF && (uint8_t)s[1] >= 0xBC)) && s[1] && s[2];
}
static int letter(const char *s, wint_t *c) {          // the first letter, and its length
  int n = (uint8_t)*s < 0xC0 ? 1 : (uint8_t)*s < 0xE0 ? 2 : (uint8_t)*s < 0xF0 ? 3 : 4;
  *c = n == 1 ? (uint8_t)*s : *s & (0x7F >> n);
  for (int i = 1; i < n; i++) if (!s[i]) return *c = 0, 1; else *c = *c << 6 | (s[i] & 0x3F);
  return n;
}
static int capital(const char *s) { wint_t c; letter(s, &c); return iswupper_l(c, Unicode); }
static int recase(char *s, wint_t (*to)(wint_t, locale_t)) {      // the first letter; returns its length
  wint_t c;
  int n = letter(s, &c);
  c = to(c, Unicode);
  if (n != (c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4)) return n;
  for (int i = n - 1; i > 0; i--, c >>= 6) s[i] = 0x80 | (c & 0x3F);
  *s = n == 1 ? c : (0xF00 >> n) | c;
  return n;
}
static void capitalize(char *s) { recase(s, towupper_l); }

// Whether a word is common enough to have a piece of its own, with or without its capitals. name: whether it has any.
int everyday(const char *word, int n, int *name) {
  char low[65];
  if (!H || n >= (int)sizeof low) return 1;
  memcpy(low, word, n); low[n] = 0;
  for (char *c = low; *c;) c += recase(c, towlower_l);
  if (name) *name = memcmp(low, word, n) != 0;
  return find(word, n) >= 0 || find(low, n) >= 0;
}

// The next word from *t on, up to its last letter or digit. Moves *t there; 0 when there is none.
int next_word(const char **t, const char **word) {
  static const char *marks = "….,;:!?\"'()-。、！？，；：؟،؛“”‘’«»";
  const char *end = NULL;
  for (const char *c = *t; *c;) {
    int n = 1, mark = isspace((uint8_t)*c);
    if (end && mark) break;
    while ((c[n] & 0xC0) == 0x80) n++;
    for (const char *m = marks; !mark && *m; m++) mark = !strncmp(m, c, n) && (*m & 0xC0) != 0x80;
    if (end && alone(c)) break;
    if (!mark && !end) *word = c;
    if (!mark) *t = end = c + n;
    if (!mark && alone(c)) break;
    c += n;
  }
  return end ? end - *word : 0;
}

static int word_core(const Word *w, const char **word) {
  const char *t = w->s, *found = NULL;
  int n = next_word(&t, &found);
  if (!n || found < w->s || found + n > w->s + w->n) return 0;
  *word = found;
  return n;
}

static int same(const Word *a, const Word *b) {
  const char *x, *y;
  int n = word_core(a, &x);
  return n && n == word_core(b, &y) && !strncasecmp(x, y, n);
}

static void score(Word *w, int from, int to) {         // fills w[from..to).keep; words must fit MAXTOK
  int id[MAXTOK], first[MAXTOK], n = 1;
  id[0] = OPEN;
  for (int i = from; i < to; i++) first[i - from] = n, n += pieces(w[i].s, w[i].n, id + n, MAXTOK - 1 - n);
  id[n++] = CLOSE;
  float *x = calloc(n, 4 * H->dim), y[n];
  const uint8_t *start = Next;
  encode(id, n, x);
  Lin head = lin(H->dim, 1);
  apply(&head, x, y, n);
  for (int i = from; i < to; i++) w[i].keep = 1 / (1 + expf(-y[first[i - from]]));
  Next = start;
  free(x);
}

static size_t MapSize;

static int finite_f32(float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof bits);
  return (bits & 0x7f800000u) != 0x7f800000u;
}

static size_t mat_bytes(size_t r, size_t c) { return 4 * r + ((r * c + 3) & ~3ul); }
static size_t lin_bytes(size_t in, size_t out) { return mat_bytes(out, in) + 4 * out; }
static size_t model_bytes(const Header *h) {
  size_t d = (size_t)h->dim, ffn = (size_t)h->ffn;
  size_t total = sizeof *h + (((size_t)h->vocab_bytes + 3) & ~3ul);
  total += mat_bytes((size_t)h->vocab, d) + mat_bytes((size_t)h->positions, d) + 8 * d;
  total += (size_t)h->layers * (4 * lin_bytes(d, d) + 8 * d + lin_bytes(d, ffn) + lin_bytes(ffn, d) + 8 * d);
  return total + lin_bytes(d, 1);
}

int clean_load(const char *path) {
  struct stat st;
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof *H) { close(fd); return 0; }
  size_t file_size = (size_t)st.st_size;
  const Header *h = mmap(0, file_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
  close(fd);
  if (h == MAP_FAILED) return 0;
  if (h->magic != 0x324c4344 || h->vocab <= CLOSE || h->vocab > (1 << 20) ||
      h->dim <= 0 || h->dim > 4096 || h->heads <= 0 || h->dim % h->heads != 0 ||
      h->layers < 0 || h->layers > 64 || h->ffn <= 0 || h->ffn > 16384 ||
      h->positions < MAXTOK || h->positions > 4096 || h->vocab_bytes <= 0 ||
      !finite_f32(h->threshold) || (size_t)h->vocab_bytes > file_size - sizeof *h ||
      model_bytes(h) > file_size) {
    munmap((void *)h, file_size);
    return 0;
  }
  locale_t loc = newlocale(LC_CTYPE_MASK, "C.UTF-8", 0);
  if (!loc) { munmap((void *)h, file_size); return 0; }
  int hash_size = 2 * h->vocab;
  const char **piece = malloc(sizeof *piece * (size_t)h->vocab);
  int *table = malloc(sizeof *table * (size_t)hash_size);
  if (!piece || !table) {
    free(piece); free(table); freelocale(loc); munmap((void *)h, file_size);
    return 0;
  }
  memset(table, -1, sizeof *table * (size_t)hash_size);
  const char *p = (const char *)(h + 1), *vocab_end = p + h->vocab_bytes;
  for (int i = 0; i < h->vocab; i++) {
    const char *nul = memchr(p, 0, (size_t)(vocab_end - p));
    if (!nul) {
      free(piece); free(table); freelocale(loc); munmap((void *)h, file_size);
      return 0;
    }
    int m = (int)(nul - p);
    uint32_t slot = hash(p, m) % (uint32_t)hash_size;
    while (table[slot] >= 0) slot = (slot + 1) % (uint32_t)hash_size;
    piece[i] = p;
    table[slot] = i;
    p = nul + 1;
  }
  if (!getenv("OMP_NUM_THREADS") && omp_get_num_procs() > 8) omp_set_num_threads(8);
  pick_dot();
  if (H) {
    free(Piece); free(Hash); freelocale(Unicode); munmap((void *)H, MapSize);
  }
  H = h; MapSize = file_size; Unicode = loc;
  Piece = piece; Hash = table; HashSize = hash_size;
  Next = (const uint8_t *)(H + 1) + (((size_t)H->vocab_bytes + 3) & ~3ul);
  return 1;
}

static const char *part(const char *in, int before, int to) {
  static char *out;
  free(out);
  return out = strndup(in + before, to > before ? to - before : 0);
}

static int often_corrected(const Word *w, int i) {     // a number, or a name or a day: a capital inside a sentence, but not "I" or "I'm"
  const char *s = w[i].s;
  for (int j = 0; j < w[i].n; j++) if (isdigit((uint8_t)s[j])) return 1;
  return i && !closes(&w[i - 1]) && capital(s) && !(*s == 'I' && !isalpha((uint8_t)s[1]));
}

// The speech model writes fourteen languages and doesn't say which it heard. Text is English when more words speak for it than against it.
int is_english(const char *text) {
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

static int aside(const Word *w) {                      // may take back the word before
  static const char *asides = " no nope nah wait sorry actually rather well okay yeah yes hmm uh uhm um umm er i like then but and ";
  const char *word;
  char spaced[40];
  int n = word_core(w, &word);
  if (!n || n >= (int)sizeof spaced - 2) return 0;
  snprintf(spaced, sizeof spaced, " %.*s ", n, word);
  return strcasestr(asides, spaced) != NULL;
}

// "Monday, Tuesday, Wednesday." and "one two three" are lists, which the model takes for corrections in English. "Monday, no, Tuesday." is one.
static int in_list(const Word *w, int last) {
  char all[128] = " ";
  int commas = 1;
  for (int i = 0; i < 3; i++) {
    const char *word;
    int n = word_core(&w[i], &word);
    if (n < 3 || n > 32 || word != w[i].s || aside(&w[i]) || same(&w[i], &w[(i + 1) % 3])) return 0;
    sprintf(all + strlen(all), "%.*s ", n, word);
    commas &= i < 2 ? word[n] == ',' : last || w[i].n > n;
  }
  return commas || strcasestr(" one two three four five six seven eight nine ten eleven twelve ", all);
}

// Leaves out the first bytes, which were typed before, and what comes after *until. Sets that to the end of the last word it kept.
// With hold, more is to come: the last eight words stop before one that the next words may still take back.
const char *clean(const char *in, int before, int *until, int hold) {
  static Word w[MAXTEXT / 2];
  static char out[2 * MAXTEXT];
  int n = 0, kept = 0;
  size_t len = strlen(in);
  if (before < 0) before = 0;
  if ((size_t)before > len) before = (int)len;
  if (*until < 0) *until = 0;
  if ((size_t)*until > len) *until = (int)len;
  if (!H || len > MAXTEXT) return part(in, before, *until);
  for (const char *c = in; *c;) {
    while (isspace((uint8_t)*c)) c++;
    if (!*c) break;
    w[n].s = c;
    w[n].gap = c > in && isspace((uint8_t)c[-1]);
    if (alone(c)) c += 3;
    else while (*c && !isspace((uint8_t)*c) && !alone(c)) c++;
    w[n].n = c - w[n].s; n++;
  }
  if (!n) return part(in, before, *until);
  // long dictations are scored in windows that break after a sentence when there is one
  for (int from = 0; from < n;) {
    int id[MAXTOK], t = 2, to = from, stop = 0;
    while (to < n) {
      int k = pieces(w[to].s, w[to].n, id, MAXTOK - 2);
      if (k < 0) return part(in, before, *until);
      if (t + k > MAXTOK) break;
      t += k; to++;
      if (closes(&w[to - 1])) stop = to;
    }
    if (to < n && stop > from) to = stop;
    if (to == from) return part(in, before, *until);
    score(w, from, to); from = to;
  }
  int english = is_english(in);
  for (int i = 0; english && i + 2 < n; i++) if (in_list(w + i, i + 3 == n)) {
    w[i].keep = w[i + 1].keep = 1;
    if (i + 3 == n || !aside(&w[i + 3])) w[i + 2].keep = 1;
  }
  int b = 0;                                           // the last word typed before
  while (b + 1 < n && w[b + 1].s < in + before) b++;
  if (before && w[b].keep < H->threshold) {            // should have gone: don't type the words that replace it when they are the same
    int next = b + 1, m = b + 1;
    while (next < n && w[next].keep < H->threshold) next++;
    for (int k; m; m--) {
      for (k = 0; k < m && next + k < n && same(&w[b + 1 - m + k], &w[next + k]); k++);
      if (k == m) break;
    }
    if (m) {
      const char *t = w[next + m - 1].s, *word;
      next_word(&t, &word);
      before = t - in;
    } else {
      while (b < next) w[b++].keep = 1;                // a correction reads better with its "no" left in
    }
  }
  for (int i = n > 8 ? n - 8 : 0; hold && i < n; i++)
    if (w[i].s >= in + before && w[i].s < in + *until && ((w[i].keep > .01f && w[i].keep < .99f) || often_corrected(w, i))) *until = w[i].s - in;
  if (hold && *until <= before) return *until = before, "";
  char *o = out, *new = out;
  int start = 1, cut = 0, gap = 0;                     // the next kept word opens a sentence, and follows removed ones
  int last_kept = before;
  for (int i = 0; i < n && w[i].s < in + *until; i++) {
    char last = w[i].s[w[i].n - 1];
    int old = in + before - w[i].s;                    // bytes of it that were typed before
    gap |= w[i].gap;
    if (old > 0) new = o;
    if (w[i].keep < H->threshold) {                    // a removed word leaves its full stop behind when a sentence follows
      if (ends(last) && kept && !ends(o[-1]) && (i + 1 == n || capital(w[i + 1].s))) {
        while (o > out && (o[-1] == ',' || o[-1] == ';')) o--;
        *o++ = last; start = 1;
      }
      cut = 1;
      continue;
    }
    if (kept && gap) *o++ = ' ';
    memcpy(o, w[i].s, w[i].n);
    o[w[i].n] = 0;
    if (start && cut && (kept || capital(w[0].s))) capitalize(o);
    if (old > 0) new = o + (old < w[i].n ? old : w[i].n);
    o += w[i].n; kept++; last_kept = w[i].s + w[i].n - in; start = ends(last); cut = gap = 0;
  }
  if (!kept && in[*until]) return *until = before, "";        // an "um" so far, with more to come
  if (!kept) return in;
  *o = 0; *until = last_kept;
  return new;
}
