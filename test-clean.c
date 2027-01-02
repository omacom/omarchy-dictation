// Unit tests for cleanup model validation and clean() edge cases.
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "src/dictate.h"

typedef struct {
  int32_t magic, vocab, dim, layers, heads, ffn, positions, vocab_bytes;
  float threshold;
} Header;

static int failed;

#define CHECK(cond, msg) do { \
  if (!(cond)) { fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); failed = 1; } \
} while (0)

static size_t mat_bytes(size_t r, size_t c) { return 4 * r + ((r * c + 3) & ~3ul); }
static size_t lin_bytes(size_t in, size_t out) { return mat_bytes(out, in) + 4 * out; }
static size_t model_bytes(const Header *h) {
  size_t d = (size_t)h->dim, ffn = (size_t)h->ffn;
  size_t total = sizeof *h + (((size_t)h->vocab_bytes + 3) & ~3ul);
  total += mat_bytes((size_t)h->vocab, d) + mat_bytes((size_t)h->positions, d) + 8 * d;
  total += (size_t)h->layers * (4 * lin_bytes(d, d) + 8 * d + lin_bytes(d, ffn) + lin_bytes(ffn, d) + 8 * d);
  return total + lin_bytes(d, 1);
}

static int write_file(const char *path, const void *data, size_t size) {
  FILE *f = fopen(path, "wb");
  if (!f) return 0;
  size_t wrote = size ? fwrite(data, 1, size, f) : 0;
  return fclose(f) == 0 && wrote == size;
}

// Builds a minimal valid cleanup.bin. When drop_id >= 0 and layers == 0,
// tokens mapped to drop_id score below threshold while all other tokens score above.
static uint8_t *build_model(const Header *base, const char *vocab_buf, int drop_id, size_t *out_size) {
  Header h = *base;
  size_t size = model_bytes(&h);
  uint8_t *buf = calloc(1, size);
  if (!buf) return NULL;
  memcpy(buf, &h, sizeof h);
  memcpy(buf + sizeof h, vocab_buf, (size_t)h.vocab_bytes);

  uint8_t *p = buf + sizeof h + (((size_t)h.vocab_bytes + 3) & ~3ul);
  size_t d = (size_t)h.dim, v = (size_t)h.vocab, pos = (size_t)h.positions;

  // word_embeddings: scale = 1.0, drop_id gets [-100, +100, ...], others get [+100, -100, ...]
  float *we_scale = (float *)p;
  for (size_t i = 0; i < v; i++) we_scale[i] = 1.0f;
  int8_t *we_q = (int8_t *)(p + 4 * v);
  for (size_t i = 0; i < v; i++) {
    int8_t sign = (int)i == drop_id ? -100 : 100;
    for (size_t j = 0; j < d; j++) we_q[i * d + j] = (j & 1) ? (int8_t)-sign : sign;
  }
  p += mat_bytes(v, d);

  // position_embeddings: zeros
  p += mat_bytes(pos, d);

  // embedding LayerNorm: gamma = 1, beta = 0
  float *en_g = (float *)p;
  for (size_t j = 0; j < d; j++) en_g[j] = 1.0f;
  p += 8 * d;

  // transformer layers (identity residual with zero weights + gamma = 1)
  for (int l = 0; l < h.layers; l++) {
    p += 4 * lin_bytes(d, d);
    float *n1_g = (float *)p;
    for (size_t j = 0; j < d; j++) n1_g[j] = 1.0f;
    p += 8 * d;
    p += lin_bytes(d, (size_t)h.ffn) + lin_bytes((size_t)h.ffn, d);
    float *n2_g = (float *)p;
    for (size_t j = 0; j < d; j++) n2_g[j] = 1.0f;
    p += 8 * d;
  }

  // classification head: w = [+127, -127, ...], scale = 0.1, bias = 0
  float *head_scale = (float *)p;
  head_scale[0] = 0.1f;
  int8_t *head_q = (int8_t *)(p + 4);
  for (size_t j = 0; j < d; j++) head_q[j] = (j & 1) ? -127 : 127;
  p += mat_bytes(1, d);
  float *head_bias = (float *)p;
  head_bias[0] = 0.0f;

  *out_size = size;
  return buf;
}

static void make_vocab(int vocab_count, char *buf, size_t cap, int *out_bytes) {
  static const char *custom[] = {"um", "no", "hello", "world", "one", "two", "three", "four"};
  size_t pos = 0;
  for (int i = 0; i < vocab_count; i++) {
    char tok[32];
    const char *s = tok;
    if (i >= 103 && i < 103 + (int)(sizeof custom / sizeof *custom)) s = custom[i - 103];
    else snprintf(tok, sizeof tok, "t%d", i);
    size_t n = strlen(s) + 1;
    if (pos + n > cap) abort();
    memcpy(buf + pos, s, n);
    pos += n;
  }
  *out_bytes = (int)pos;
}

static void test_clean_load_rejects_corrupt_files(const char *path) {
  char vocab[4096];
  int vocab_bytes = 0;
  make_vocab(128, vocab, sizeof vocab, &vocab_bytes);

  Header good = {0x324c4344, 128, 4, 1, 2, 4, 256, vocab_bytes, 0.5f};
  size_t good_size = 0;
  uint8_t *good_buf = build_model(&good, vocab, -1, &good_size);
  CHECK(good_buf != NULL, "build valid 1-layer model");

  // Too short for header
  CHECK(write_file(path, good_buf, sizeof(Header) - 1), "write short header");
  CHECK(!clean_load(path), "reject file shorter than Header");

  // Non-regular file (directory)
  CHECK(!clean_load("/tmp"), "reject directory path");

  // Bad magic
  uint8_t *bad = malloc(good_size);
  memcpy(bad, good_buf, good_size);
  ((Header *)bad)->magic = 0x12345678;
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject bad magic");

  // vocab <= CLOSE (102)
  memcpy(bad, good_buf, good_size);
  ((Header *)bad)->vocab = 102;
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject vocab <= CLOSE");

  // dim not divisible by heads
  memcpy(bad, good_buf, good_size);
  ((Header *)bad)->heads = 3;
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject dim % heads != 0");

  // positions < MAXTOK
  memcpy(bad, good_buf, good_size);
  ((Header *)bad)->positions = 128;
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject positions < MAXTOK");

  // NaN threshold (must fail even under -ffast-math)
  memcpy(bad, good_buf, good_size);
  uint32_t nan_bits = 0x7fc00000u;
  memcpy(&((Header *)bad)->threshold, &nan_bits, sizeof nan_bits);
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject NaN threshold");

  // +Inf threshold
  memcpy(bad, good_buf, good_size);
  uint32_t inf_bits = 0x7f800000u;
  memcpy(&((Header *)bad)->threshold, &inf_bits, sizeof inf_bits);
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject Inf threshold");

  // Truncated tensor payload by 1 byte
  CHECK(write_file(path, good_buf, good_size - 1) && !clean_load(path), "reject 1-byte truncated payload");

  // Unterminated vocab string (overwrite all NUL bytes in vocab section)
  memcpy(bad, good_buf, good_size);
  memset(bad + sizeof(Header), 'a', (size_t)good.vocab_bytes);
  CHECK(write_file(path, bad, good_size) && !clean_load(path), "reject unterminated vocab");

  // Valid 1-layer model loads cleanly and runs inference
  CHECK(write_file(path, good_buf, good_size) && clean_load(path), "load valid 1-layer model");
  int until = 11;
  const char *res = clean("hello world", 0, &until, 0);
  CHECK(strcmp(res, "hello world") == 0, "1-layer model keeps text");

  // Reload failure must preserve previously loaded model
  CHECK(write_file(path, good_buf, good_size - 4) && !clean_load(path), "failed reload returns 0");
  until = 11;
  res = clean("hello world", 0, &until, 0);
  CHECK(strcmp(res, "hello world") == 0, "model remains usable after failed reload");

  free(bad);
  free(good_buf);
}

static void test_clean_edge_cases(const char *path) {
  char vocab[4096];
  int vocab_bytes = 0;
  make_vocab(128, vocab, sizeof vocab, &vocab_bytes);

  // Token 103 is "um"; drop_id = 103 drops "um" and keeps all other words.
  Header h = {0x324c4344, 128, 4, 0, 2, 4, 256, vocab_bytes, 0.5f};
  size_t size = 0;
  uint8_t *buf = build_model(&h, vocab, 103, &size);
  CHECK(buf && write_file(path, buf, size) && clean_load(path), "load 0-layer drop model");
  free(buf);

  // 1. Whitespace-only input with before > 0 after prior heap buffer is freed (UAF regression).
  char *prev = strdup("um hello world");
  int until = (int)strlen(prev);
  const char *r1 = clean(prev, 0, &until, 0);
  CHECK(strcmp(r1, "hello world") == 0, "drop 'um' on normal sentence");
  free(prev);

  const char *spaces = "     ";
  until = 5;
  const char *r2 = clean(spaces, 2, &until, 0);
  CHECK(strcmp(r2, "   ") == 0, "whitespace-only input with before > 0 returns slice safely");

  // 2. Out-of-range before and *until are clamped safely.
  until = 999;
  const char *r3 = clean("hello", 999, &until, 0);
  CHECK(strcmp(r3, "") == 0, "before > len clamps cleanly");
  until = -5;
  const char *r4 = clean("hello", -3, &until, 0);
  CHECK(strcmp(r4, "") == 0 && until == 0, "negative before/until clamp safely");

  // 3. Punctuation-only tokens before 'no' or at end must not read into adjacent tokens or use uninitialized pointers.
  const char *punct_aside = "one, two, three - no four";
  until = (int)strlen(punct_aside);
  const char *r5 = clean(punct_aside, 0, &until, 0);
  CHECK(strcmp(r5, punct_aside) == 0, "punctuation token '-' before 'no' stays bounded");

  const char *punct_end = "hello ... ---";
  until = (int)strlen(punct_end);
  const char *r6 = clean(punct_end, 0, &until, 0);
  CHECK(strcmp(r6, punct_end) == 0, "trailing punctuation tokens stay bounded");

  // 4. Dropped word at `before` with no matching replacement (m == 0) must not index w[next - 1] out of logic.
  const char *corr = "um world";
  until = (int)strlen(corr);
  const char *r7 = clean(corr, 2, &until, 0);
  CHECK(strcmp(r7, " world") == 0, "dropped word at before with m == 0 keeps correction cleanly");

  // 5. Dropped word followed by matching kept word (m > 0) advances before past the duplicate.
  const char *rep = "um UM world";
  until = (int)strlen(rep);
  const char *r8 = clean(rep, 2, &until, 0);
  CHECK(strcmp(r8, " world") == 0, "matching kept word after dropped word skips duplicate");

  // 6. Dropped sentence-start word followed by truncated UTF-8 lead byte must not read past token in capitalize().
  char trunc_utf8[] = {'u', 'm', ' ', (char)0xC3, '\0'};
  until = 4;
  const char *r9 = clean(trunc_utf8, 0, &until, 0);
  CHECK((unsigned char)r9[0] == 0xC3 && r9[1] == '\0', "truncated UTF-8 after cut stays bounded");
}

int main(void) {
  const char *tmp = getenv("TMPDIR");
  char path[512];
  snprintf(path, sizeof path, "%s/test-clean-XXXXXX", (tmp && *tmp) ? tmp : "/tmp");
  int fd = mkstemp(path);
  if (fd < 0) { perror("mkstemp"); return 1; }
  close(fd);

  test_clean_load_rejects_corrupt_files(path);
  test_clean_edge_cases(path);
  unlink(path);

  if (!failed) puts("test-clean: all passed");
  return failed;
}
