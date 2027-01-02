// dictate-tinyasr.so: optional TinyASR speech backend loaded via dlopen when DICTATE_ENGINE=tinyasr.
// Uses only the public tinyasr.h / tinylid.h C API (no binary .tzf header parsing).
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include "tinyasr.h"
#include "tinylid.h"

enum { MAX_PACKS = 64, MAX_LANGS = 16 };

typedef struct {
  char path[4096];
  char langs[MAX_LANGS][32];
  int n_langs;
} Pack;

typedef struct {
  Pack packs[MAX_PACKS];
  int n_packs;
  int loaded;
  tinyasr_models *models;
  TinylidModel *lid;
  char vad[4096];
  char para[4096];
  char lid_list[1024];
  char latched_lang[32];
  int threads;
  char *out;
  size_t out_cap;
} TinyCtx;

static int ends_with(const char *s, const char *suf) {
  size_t a = strlen(s), b = strlen(suf);
  return a >= b && !strcmp(s + a - b, suf);
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  long sz = ftell(f);
  if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
  uint8_t *buf = malloc((size_t)sz);
  if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

// Fast core count: on heterogeneous Linux big.LITTLE SoCs count only cores within 90% of max cpu_capacity.
static int pick_threads(void) {
  int max = 0, big = 0, n = 0;
  int cap[256];
  for (; n < 256; n++) {
    char p[96];
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
    FILE *f = fopen(p, "r");
    if (!f) break;
    if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
    fclose(f);
    if (cap[n] > max) max = cap[n];
  }
  if (max > 0) {
    for (int i = 0; i < n; i++) if (cap[i] * 10 >= max * 9) big++;
    if (big > 0) return big > 8 ? 8 : big;
  }
  int cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
  return cores > 9 ? 8 : cores > 2 ? cores - 2 : 1;
}

// Scan one directory for .tzf packs, silero_vad.onnx, tinylid.bin, and optional tinypar.tpar.
static void scan_dir(const char *dir, char paths[MAX_PACKS][4096], int *n_packs,
                     char vad[4096], char lid[4096], char para[4096]) {
  DIR *d = opendir(dir);
  if (!d) return;
  for (struct dirent *e; (e = readdir(d));) {
    if (e->d_name[0] == '.') continue;
    char full[4096];
    int n = snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
    if (n <= 0 || (size_t)n >= sizeof full || access(full, R_OK)) continue;
    if (vad && !vad[0] && !strcmp(e->d_name, "silero_vad.onnx")) snprintf(vad, 4096, "%s", full);
    else if (lid && !lid[0] && !strcmp(e->d_name, "tinylid.bin")) snprintf(lid, 4096, "%s", full);
    else if (para && !para[0] && ends_with(e->d_name, ".tpar")) snprintf(para, 4096, "%s", full);
    else if (paths && n_packs && *n_packs < MAX_PACKS && ends_with(e->d_name, ".tzf"))
      snprintf(paths[(*n_packs)++], 4096, "%s", full);
  }
  closedir(d);
}

static int find_tree(const char *dir_or_file, char paths[MAX_PACKS][4096], int *n_packs,
                     char vad[4096], char lid[4096], char para[4096]) {
  *n_packs = 0;
  if (vad) vad[0] = 0;
  if (lid) lid[0] = 0;
  if (para) para[0] = 0;
  if (!dir_or_file || !*dir_or_file) return 0;
  if (ends_with(dir_or_file, ".tzf")) {
    if (access(dir_or_file, R_OK)) return 0;
    snprintf(paths[(*n_packs)++], 4096, "%s", dir_or_file);
    char base[4096];
    const char *slash = strrchr(dir_or_file, '/');
    if (slash) snprintf(base, sizeof base, "%.*s", (int)(slash - dir_or_file), dir_or_file);
    else strcpy(base, ".");
    scan_dir(base, NULL, NULL, vad, lid, para);
    return *n_packs > 0 && vad[0] != 0;
  }
  scan_dir(dir_or_file, paths, n_packs, vad, lid, para);
  char sub[4096];
  if (snprintf(sub, sizeof sub, "%s/tinyasr", dir_or_file) < (int)sizeof sub)
    scan_dir(sub, paths, n_packs, vad, lid, para);
  return *n_packs > 0 && vad[0] != 0;
}

static int locate_models(const char *primary, const char *fallback, char paths[MAX_PACKS][4096], int *n_packs,
                         char vad[4096], char lid[4096], char para[4096]) {
  if (find_tree(primary, paths, n_packs, vad, lid, para)) return 1;
  if (fallback && (!primary || strcmp(fallback, primary)))
    return find_tree(fallback, paths, n_packs, vad, lid, para);
  return 0;
}

// Normalize POSIX / BCP-47 language tag (e.g. nb_NO.UTF-8 -> no-Bokmål, zh_TW -> zh-Hant).
static void norm_lang(const char *in, char out[32]) {
  char tmp[32];
  size_t j = 0;
  for (size_t i = 0; in && in[i] && in[i] != '.' && in[i] != '@' && j + 1 < sizeof tmp; i++)
    tmp[j++] = in[i] == '_' ? '-' : (char)tolower((unsigned char)in[i]);
  tmp[j] = 0;
  if (!strcmp(tmp, "nb") || !strncmp(tmp, "nb-", 3) || !strcmp(tmp, "no")) snprintf(out, 32, "no-Bokmål");
  else if (!strcmp(tmp, "nn") || !strncmp(tmp, "nn-", 3)) snprintf(out, 32, "no-Nynorsk");
  else if (!strcmp(tmp, "zh-tw") || !strcmp(tmp, "zh-hk") || !strcmp(tmp, "zh-mo") || !strncmp(tmp, "zh-hant", 7)) snprintf(out, 32, "zh-Hant");
  else if (!strcmp(tmp, "zh") || !strcmp(tmp, "zh-cn") || !strcmp(tmp, "zh-sg") || !strncmp(tmp, "zh-hans", 7)) snprintf(out, 32, "zh-Hans");
  else if (!strcmp(tmp, "iw") || !strncmp(tmp, "iw-", 3)) snprintf(out, 32, "he");
  else if (!strcmp(tmp, "in") || !strncmp(tmp, "in-", 3)) snprintf(out, 32, "id");
  else snprintf(out, 32, "%s", tmp);
}

static int find_pack_lang(const TinyCtx *ctx, const char *raw, int *pack_idx, const char **canonical) {
  char want[32], base[32];
  norm_lang(raw, want);
  if (!want[0]) return 0;
  snprintf(base, sizeof base, "%s", want);
  char *dash = strchr(base, '-');
  if (dash) *dash = 0;
  // Exact match first, then base-language match.
  for (int pass = 0; pass < 2; pass++) {
    for (int i = 0; i < ctx->n_packs; i++) {
      for (int k = 0; k < ctx->packs[i].n_langs; k++) {
        const char *cand = ctx->packs[i].langs[k];
        if (pass == 0 && !strcasecmp(cand, want)) { *pack_idx = i; *canonical = cand; return 1; }
        if (pass == 1) {
          size_t bl = strlen(base);
          if (!strncasecmp(cand, base, bl) && (!cand[bl] || cand[bl] == '-')) {
            *pack_idx = i; *canonical = cand; return 1;
          }
        }
      }
    }
  }
  return 0;
}

static tinyasr_models *load_pack_models(const TinyCtx *ctx, int idx) {
  char err[512] = "";
  tinyasr_models *m = tinyasr_load_file(ctx->packs[idx].path, ctx->vad, err, sizeof err);
  if (!m) { fprintf(stderr, "dictate-tinyasr: %s: %s\n", ctx->packs[idx].path, err); return NULL; }
  tinyasr_set_threads(m, (uint32_t)ctx->threads);
  if (ctx->para[0] && !tinyasr_set_para_file(m, ctx->para, err, sizeof err))
    fprintf(stderr, "dictate-tinyasr: %s: %s\n", ctx->para, err);
  return m;
}

static int activate_pack(TinyCtx *ctx, int idx) {
  if (ctx->loaded == idx && ctx->models) return 1;
  tinyasr_models *m = load_pack_models(ctx, idx);
  if (!m) return 0;
  tinyasr_free(ctx->models);
  ctx->models = m;
  ctx->loaded = idx;
  return 1;
}

static int append_bytes(TinyCtx *ctx, size_t *used, const char *s, size_t n) {
  if (*used + n + 1 > ctx->out_cap) {
    size_t cap = ctx->out_cap ? ctx->out_cap * 2 : 1024;
    while (cap < *used + n + 1) cap *= 2;
    char *p = realloc(ctx->out, cap);
    if (!p) return 0;
    ctx->out = p;
    ctx->out_cap = cap;
  }
  memcpy(ctx->out + *used, s, n);
  *used += n;
  ctx->out[*used] = 0;
  return 1;
}

static int hex4(const char *s, uint32_t *out) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    int c = (unsigned char)s[i];
    if (c >= '0' && c <= '9') v = (v << 4) | (uint32_t)(c - '0');
    else if (c >= 'a' && c <= 'f') v = (v << 4) | (uint32_t)(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v = (v << 4) | (uint32_t)(c - 'A' + 10);
    else return 0;
  }
  *out = v;
  return 1;
}

static int append_utf8(TinyCtx *ctx, size_t *used, uint32_t cp) {
  char u[4];
  size_t n = 0;
  if (cp < 0x80) u[n++] = (char)cp;
  else if (cp < 0x800) { u[n++] = (char)(0xC0 | (cp >> 6)); u[n++] = (char)(0x80 | (cp & 0x3F)); }
  else if (cp < 0x10000) { u[n++] = (char)(0xE0 | (cp >> 12)); u[n++] = (char)(0x80 | ((cp >> 6) & 0x3F)); u[n++] = (char)(0x80 | (cp & 0x3F)); }
  else { u[n++] = (char)(0xF0 | (cp >> 18)); u[n++] = (char)(0x80 | ((cp >> 12) & 0x3F)); u[n++] = (char)(0x80 | ((cp >> 6) & 0x3F)); u[n++] = (char)(0x80 | (cp & 0x3F)); }
  return append_bytes(ctx, used, u, n);
}

// tinyasr_file_next() only returns JSON arrays of {"text":"...","start":...,"end":...};
// extract the decoded "text" values into ctx->out.
static void extract_json_text(TinyCtx *ctx, size_t *used, const char *json) {
  for (const char *p = json; p && *p; p++) {
    if (*p != '"') continue;
    if (!strncmp(p, "\"text\"", 6)) {
      const char *q = p + 6;
      while (*q && isspace((unsigned char)*q)) q++;
      if (*q != ':') continue;
      q++;
      while (*q && isspace((unsigned char)*q)) q++;
      if (*q != '"') continue;
      q++;
      int piece_start = 1;
      for (; *q && *q != '"'; q++) {
        if (*q == '\\' && q[1]) {
          q++;
          char ch = *q;
          if (ch == 'n') ch = '\n';
          else if (ch == 'r') ch = '\r';
          else if (ch == 't') ch = '\t';
          else if (ch == 'u' && q[1] && q[2] && q[3] && q[4]) {
            uint32_t cp = 0;
            if (hex4(q + 1, &cp)) {
              q += 4;
              if (cp >= 0xD800 && cp <= 0xDBFF && q[1] == '\\' && q[2] == 'u' && q[3] && q[4] && q[5] && q[6]) {
                uint32_t lo = 0;
                if (hex4(q + 3, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                  q += 6;
                }
              }
              if (piece_start && *used && ctx->out[*used - 1] != ' ' && ctx->out[*used - 1] != '\n' && cp < 0x3000)
                append_bytes(ctx, used, " ", 1);
              piece_start = 0;
              append_utf8(ctx, used, cp);
              continue;
            }
          }
          if (piece_start && *used && ctx->out[*used - 1] != ' ' && ctx->out[*used - 1] != '\n' && ch != '\n' && ch != ' ')
            append_bytes(ctx, used, " ", 1);
          piece_start = 0;
          append_bytes(ctx, used, &ch, 1);
        } else {
          if (piece_start && *used && ctx->out[*used - 1] != ' ' && ctx->out[*used - 1] != '\n' &&
              *q != ' ' && *q != '\n' && ((unsigned char)*q < 0xE0 || (unsigned char)ctx->out[*used - 1] < 0xE0))
            append_bytes(ctx, used, " ", 1);
          piece_start = 0;
          append_bytes(ctx, used, q, 1);
        }
      }
      p = *q ? q : q - 1;
    } else {
      for (p++; *p && *p != '"'; p++) if (*p == '\\' && p[1]) p++;
      if (!*p) break;
    }
  }
}

int tinyasr_plugin_available(const char *path, const char *fallback_dir) {
  char paths[MAX_PACKS][4096], vad[4096], lid[4096], para[4096];
  int n = 0;
  return locate_models(path, fallback_dir, paths, &n, vad, lid, para);
}

void *tinyasr_plugin_open(const char *path, const char *fallback_dir) {
  char paths[MAX_PACKS][4096], lid_path[4096];
  int n_paths = 0;
  TinyCtx *ctx = calloc(1, sizeof *ctx);
  if (!ctx) return NULL;
  ctx->loaded = -1;
  ctx->threads = pick_threads();
  if (!locate_models(path, fallback_dir, paths, &n_paths, ctx->vad, lid_path, ctx->para)) {
    free(ctx);
    return NULL;
  }
  const char *ptrs[MAX_PACKS];
  for (int i = 0; i < n_paths; i++) ptrs[i] = paths[i];
  qsort(ptrs, (size_t)n_paths, sizeof *ptrs, cmp_str);

  const char *env_lang = getenv("DICTATE_LANGUAGE");
  if (env_lang && !*env_lang) env_lang = NULL;

  // Query each pack's languages through the public C API (tinyasr_lang_count / tinyasr_lang).
  // Keep at most one loaded tinyasr_models* in memory (preferring DICTATE_LANGUAGE if set).
  int env_matched = -1;
  for (int i = 0; i < n_paths; i++) {
    snprintf(ctx->packs[ctx->n_packs].path, sizeof ctx->packs[0].path, "%s", ptrs[i]);
    tinyasr_models *m = load_pack_models(ctx, ctx->n_packs);
    if (!m) continue;
    uint32_t lc = tinyasr_lang_count(m);
    if (!lc) { tinyasr_free(m); continue; }
    Pack *pk = &ctx->packs[ctx->n_packs];
    for (uint32_t k = 0; k < lc && pk->n_langs < MAX_LANGS; k++) {
      const char *code = tinyasr_lang(m, k);
      if (code && *code) snprintf(pk->langs[pk->n_langs++], 32, "%s", code);
    }
    int idx = ctx->n_packs++;
    if (env_lang && env_matched < 0) {
      int matched = -1;
      const char *canon = NULL;
      if (find_pack_lang(ctx, env_lang, &matched, &canon) && matched == idx) {
        env_matched = idx;
        tinyasr_free(ctx->models);
        ctx->models = m;
        ctx->loaded = idx;
        continue;
      }
    }
    if (env_matched >= 0) {
      tinyasr_free(m);
    } else {
      tinyasr_free(ctx->models);
      ctx->models = m;
      ctx->loaded = idx;
    }
  }
  if (!ctx->n_packs || !ctx->models) { free(ctx); return NULL; }

  if (env_lang) {
    int matched = -1;
    const char *canon = NULL;
    if (!find_pack_lang(ctx, env_lang, &matched, &canon)) {
      fprintf(stderr, "dictate-tinyasr: language '%s' is not in any installed .tzf pack\n", env_lang);
      tinyasr_free(ctx->models);
      free(ctx);
      return NULL;
    }
  }

  // Build deduplicated comma-separated candidate list for tinylid across all installed packs.
  size_t off = 0;
  int total_langs = 0;
  for (int i = 0; i < ctx->n_packs; i++) {
    for (int k = 0; k < ctx->packs[i].n_langs; k++) {
      const char *code = ctx->packs[i].langs[k];
      int dup = 0;
      for (int pi = 0; pi <= i && !dup; pi++) {
        int lim = pi == i ? k : ctx->packs[pi].n_langs;
        for (int pk = 0; pk < lim; pk++) if (!strcasecmp(ctx->packs[pi].langs[pk], code)) { dup = 1; break; }
      }
      if (dup) continue;
      total_langs++;
      if (off + strlen(code) + 2 < sizeof ctx->lid_list)
        off += (size_t)snprintf(ctx->lid_list + off, sizeof ctx->lid_list - off, "%s%s", off ? "," : "", code);
    }
  }
  if (lid_path[0] && total_langs > 1) {
    size_t lid_len = 0;
    uint8_t *lid_buf = read_file_bytes(lid_path, &lid_len);
    if (lid_buf) {
      ctx->lid = tinylid_load(lid_buf, lid_len);
      free(lid_buf);
    }
    if (!ctx->lid) {
      fprintf(stderr, "dictate-tinyasr: failed to load %s\n", lid_path);
    } else {
      tinylid_set_threads(ctx->lid, (uint32_t)ctx->threads);
      size_t vad_len = 0;
      uint8_t *vad_buf = read_file_bytes(ctx->vad, &vad_len);
      if (vad_buf) { tinylid_set_vad(ctx->lid, vad_buf, vad_len); free(vad_buf); }
    }
  }
  return ctx;
}

void tinyasr_plugin_reset(void *vctx) {
  TinyCtx *ctx = vctx;
  if (ctx) ctx->latched_lang[0] = 0;
}

const char *tinyasr_plugin_run(void *vctx, const float *sound, int samples, const char *language, const char *context) {
  TinyCtx *ctx = vctx;
  if (!ctx || !ctx->n_packs) return NULL;
  if (!sound || samples <= 0) return "";

  const char *explicit_lang = (language && *language) ? language : getenv("DICTATE_LANGUAGE");
  if (explicit_lang && !*explicit_lang) explicit_lang = NULL;

  int pack_idx = ctx->loaded >= 0 ? ctx->loaded : 0;
  const char *lang = ctx->packs[pack_idx].langs[0];

  if (explicit_lang) {
    if (!find_pack_lang(ctx, explicit_lang, &pack_idx, &lang)) {
      fprintf(stderr, "dictate-tinyasr: language '%s' is not in any installed .tzf pack\n", explicit_lang);
      return NULL;
    }
  } else if (ctx->latched_lang[0]) {
    find_pack_lang(ctx, ctx->latched_lang, &pack_idx, &lang);
  } else {
    if (ctx->lid && ctx->lid_list[0]) {
      char detected[32] = "";
      float prob = 0;
      if (tinylid_detect(ctx->lid, sound, (size_t)samples, ctx->lid_list, detected, sizeof detected, &prob) == 1 &&
          find_pack_lang(ctx, detected, &pack_idx, &lang)) {
        snprintf(ctx->latched_lang, sizeof ctx->latched_lang, "%s", lang);
      }
    } else {
      snprintf(ctx->latched_lang, sizeof ctx->latched_lang, "%s", lang);
    }
  }

  if (!activate_pack(ctx, pack_idx)) return NULL;

  char err[512] = "";
  tinyasr_file *f = tinyasr_file_new(ctx->models, lang, 0, err, sizeof err);
  if (!f) { fprintf(stderr, "dictate-tinyasr: %s\n", err); return NULL; }
  if (context && *context) tinyasr_file_set_context(f, context, NULL, NULL, 0.f);
  tinyasr_file_push(f, sound, (size_t)samples);
  tinyasr_file_finish(f);

  size_t used = 0;
  if (ctx->out) ctx->out[0] = 0;
  for (const char *chunk; (chunk = tinyasr_file_next(f));) extract_json_text(ctx, &used, chunk);
  tinyasr_file_free(f);
  return ctx->out ? ctx->out : "";
}
