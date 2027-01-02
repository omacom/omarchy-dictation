// dictate-tinyasr.so: optional speech backend powered by Telegram's TinyASR (libtinyasr.a).
// dictate and libomarchy-speech.so load it with dlopen() when installed, covering 75 languages at ~35 MiB per pack
// and providing a lightweight CPU/ARM64 speech engine when speech.gguf is absent or the language is outside Cohere's 14.
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <tinyasr.h>
#include <tinylid.h>

enum { MAX_PACKS = 64, MAX_PACK_LANGS = 32, MAX_LANG_LEN = 32 };

typedef struct {
  char path[4096];
  char langs[MAX_PACK_LANGS][MAX_LANG_LEN];
  int n_langs;
} Pack;

static Pack Packs[MAX_PACKS];
static int NumPacks;
static int ActivePack = -1;
static tinyasr_models *ActiveModels;
static TinylidModel *Lid;
static char VadPath[4096], LidPath[4096], ParaPath[4096];
static char DefaultLang[MAX_LANG_LEN], LocaleLang[MAX_LANG_LEN], LastLang[MAX_LANG_LEN];
static char *Candidates;
static int TotalLangs;
static char *Out;
static size_t OutLen, OutCap;

static int read_u16_le(FILE *f, uint16_t *out) {
  uint8_t b[2];
  if (fread(b, 1, 2, f) != 2) return 0;
  *out = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
  return 1;
}

static int read_u32_le(FILE *f, uint32_t *out) {
  uint8_t b[4];
  if (fread(b, 1, 4, f) != 4) return 0;
  *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
  return 1;
}

static int read_str(FILE *f, char *buf, size_t cap) {
  uint16_t len = 0;
  if (!read_u16_le(f, &len)) return 0;
  size_t keep = len < cap - 1 ? len : cap - 1;
  if (keep && fread(buf, 1, keep, f) != keep) return 0;
  buf[keep] = '\0';
  if (len > keep && fseek(f, (long)(len - keep), SEEK_CUR) != 0) return 0;
  return 1;
}

// Peeks the language codes from a TZF3..TZF7 header without loading any model weights.
static int peek_tzf_langs(const char *path, char langs[MAX_PACK_LANGS][MAX_LANG_LEN]) {
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  char magic[4];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TZF", 3) != 0 || magic[3] < '3' || magic[3] > '7') {
    fclose(f);
    return 0;
  }
  uint32_t n_cfg = 0, n_text = 0;
  if (!read_u32_le(f, &n_cfg) || n_cfg > 1024) { fclose(f); return 0; }
  char key[128], val[128];
  for (uint32_t i = 0; i < n_cfg; i++) {
    uint32_t dummy = 0;
    if (!read_str(f, key, sizeof key) || !read_u32_le(f, &dummy)) { fclose(f); return 0; }
  }
  if (!read_u32_le(f, &n_text) || n_text > 4096) { fclose(f); return 0; }

  char slots[MAX_PACK_LANGS][MAX_LANG_LEN];
  memset(slots, 0, sizeof slots);
  int max_idx = -1;
  for (uint32_t i = 0; i < n_text; i++) {
    if (!read_str(f, key, sizeof key) || !read_str(f, val, sizeof val)) { fclose(f); return 0; }
    if (strncmp(key, "lang.", 5) != 0 || !key[5]) continue;
    int all_digits = 1;
    for (const char *p = key + 5; *p; p++) if (!isdigit((unsigned char)*p)) { all_digits = 0; break; }
    if (!all_digits || !val[0]) continue;
    unsigned long idx = strtoul(key + 5, NULL, 10);
    if (idx >= MAX_PACK_LANGS) continue;
    snprintf(slots[idx], MAX_LANG_LEN, "%s", val);
    if ((int)idx > max_idx) max_idx = (int)idx;
  }
  fclose(f);

  int count = 0;
  for (int i = 0; i <= max_idx && count < MAX_PACK_LANGS; i++) {
    if (slots[i][0]) snprintf(langs[count++], MAX_LANG_LEN, "%s", slots[i]);
  }
  return count;
}

static int file_readable(const char *path) {
  struct stat st;
  return path && *path && stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, R_OK) == 0;
}

static int ends_with(const char *s, const char *suffix) {
  size_t ls = strlen(s), lf = strlen(suffix);
  return ls >= lf && strcmp(s + ls - lf, suffix) == 0;
}

static char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

// Normalizes a locale or language tag (e.g. "ru_RU.UTF-8" -> "ru-ru") without locale-dependent tolower().
static void normalize_lang(const char *in, char *out, size_t cap) {
  size_t j = 0;
  if (!in) { if (cap) out[0] = '\0'; return; }
  for (const char *p = in; *p && *p != '.' && *p != '@' && j + 1 < cap; p++) {
    out[j++] = *p == '_' ? '-' : ascii_lower(*p);
  }
  out[j] = '\0';
}

// Maps common POSIX locale tags and BCP-47 aliases onto TinyASR's pack codes
// (e.g. nb_NO -> no-Bokmål, nn_NO -> no-Nynorsk, zh_TW -> zh-Hant, sr_RS@latin -> sr-Latn).
static void canonicalize_lang_alias(const char *in, char out[MAX_LANG_LEN]) {
  out[0] = '\0';
  if (!in || !*in) return;
  const char *at = strchr(in, '@');
  char norm[MAX_LANG_LEN];
  normalize_lang(in, norm, sizeof norm);
  if (!norm[0]) return;

  if (at) {
    char mod[MAX_LANG_LEN];
    normalize_lang(at + 1, mod, sizeof mod);
    if ((strcmp(norm, "sr") == 0 || strncmp(norm, "sr-", 3) == 0) && strcmp(mod, "latin") == 0) {
      snprintf(out, MAX_LANG_LEN, "sr-Latn");
      return;
    }
    if ((strcmp(norm, "uz") == 0 || strncmp(norm, "uz-", 3) == 0) && strcmp(mod, "cyrillic") == 0) {
      snprintf(out, MAX_LANG_LEN, "uz-Cyrl");
      return;
    }
    if ((strcmp(norm, "uz") == 0 || strncmp(norm, "uz-", 3) == 0) && strcmp(mod, "latin") == 0) {
      snprintf(out, MAX_LANG_LEN, "uz-Latn");
      return;
    }
  }

  if (strcmp(norm, "nb") == 0 || strncmp(norm, "nb-", 3) == 0 || strcmp(norm, "no-bokmal") == 0) {
    snprintf(out, MAX_LANG_LEN, "no-Bokm\xc3\xa5l");
  } else if (strcmp(norm, "nn") == 0 || strncmp(norm, "nn-", 3) == 0) {
    snprintf(out, MAX_LANG_LEN, "no-Nynorsk");
  } else if (strcmp(norm, "zh-tw") == 0 || strcmp(norm, "zh-hk") == 0 || strcmp(norm, "zh-mo") == 0 ||
             strcmp(norm, "zh-hant") == 0 || strncmp(norm, "zh-hant-", 8) == 0) {
    snprintf(out, MAX_LANG_LEN, "zh-Hant");
  } else if (strcmp(norm, "zh-cn") == 0 || strcmp(norm, "zh-sg") == 0 ||
             strcmp(norm, "zh-hans") == 0 || strncmp(norm, "zh-hans-", 8) == 0) {
    snprintf(out, MAX_LANG_LEN, "zh-Hans");
  } else if (strcmp(norm, "iw") == 0 || strncmp(norm, "iw-", 3) == 0) {
    snprintf(out, MAX_LANG_LEN, "he");
  } else if (strcmp(norm, "in") == 0 || strncmp(norm, "in-", 3) == 0) {
    snprintf(out, MAX_LANG_LEN, "id");
  } else {
    snprintf(out, MAX_LANG_LEN, "%s", norm);
  }
}

static int lang_eq(const char *a, const char *b) {
  char na[MAX_LANG_LEN], nb[MAX_LANG_LEN];
  normalize_lang(a, na, sizeof na);
  normalize_lang(b, nb, sizeof nb);
  return na[0] && strcmp(na, nb) == 0;
}

static void base_lang(const char *in, char *out, size_t cap) {
  normalize_lang(in, out, cap);
  char *dash = strchr(out, '-');
  if (dash) *dash = '\0';
}

static int compare_packs(const void *a, const void *b) {
  return strcmp(((const Pack *)a)->path, ((const Pack *)b)->path);
}

static int pack_exists(const Pack *packs, int count, const char *path) {
  for (int i = 0; i < count; i++) if (strcmp(packs[i].path, path) == 0) return 1;
  return 0;
}

static void scan_one_dir(const char *dir, Pack *packs, int *n_packs, char *vad, size_t vad_cap,
                         char *lid, size_t lid_cap, char *para, size_t para_cap) {
  DIR *d = opendir(dir);
  if (!d) return;
  struct dirent *ent;
  char full[4096];
  while ((ent = readdir(d)) != NULL) {
    if (ent->d_name[0] == '.') continue;
    int n = snprintf(full, sizeof full, "%s/%s", dir, ent->d_name);
    if (n <= 0 || (size_t)n >= sizeof full || !file_readable(full)) continue;
    if (vad && !vad[0] && strcmp(ent->d_name, "silero_vad.onnx") == 0) {
      snprintf(vad, vad_cap, "%s", full);
    } else if (lid && !lid[0] && strcmp(ent->d_name, "tinylid.bin") == 0) {
      snprintf(lid, lid_cap, "%s", full);
    } else if (para && !para[0] && strcmp(ent->d_name, "tinypar.tpar") == 0) {
      snprintf(para, para_cap, "%s", full);
    } else if (packs && ends_with(ent->d_name, ".tzf") && *n_packs < MAX_PACKS && !pack_exists(packs, *n_packs, full)) {
      int k = peek_tzf_langs(full, packs[*n_packs].langs);
      if (k > 0) {
        snprintf(packs[*n_packs].path, sizeof packs[*n_packs].path, "%s", full);
        packs[*n_packs].n_langs = k;
        (*n_packs)++;
      }
    }
  }
  closedir(d);
}

static int discover_models(const char *dir_or_file, Pack *packs, int *n_packs, char *vad, size_t vad_cap,
                           char *lid, size_t lid_cap, char *para, size_t para_cap) {
  *n_packs = 0;
  if (vad && vad_cap) vad[0] = '\0';
  if (lid && lid_cap) lid[0] = '\0';
  if (para && para_cap) para[0] = '\0';
  if (!dir_or_file || !*dir_or_file) return 0;

  char base[4096];
  if (ends_with(dir_or_file, ".tzf") && file_readable(dir_or_file)) {
    int k = peek_tzf_langs(dir_or_file, packs[0].langs);
    if (k <= 0) return 0;
    snprintf(packs[0].path, sizeof packs[0].path, "%s", dir_or_file);
    packs[0].n_langs = k;
    *n_packs = 1;
    snprintf(base, sizeof base, "%s", dir_or_file);
    char *slash = strrchr(base, '/');
    if (slash) *slash = '\0';
    else strcpy(base, ".");
    // Only need helper files from the parent directory; keep the explicitly requested pack alone.
    scan_one_dir(base, NULL, NULL, vad, vad_cap, lid, lid_cap, para, para_cap);
  } else {
    snprintf(base, sizeof base, "%s", dir_or_file);
    scan_one_dir(base, packs, n_packs, vad, vad_cap, lid, lid_cap, para, para_cap);
    char sub[4096];
    int n = snprintf(sub, sizeof sub, "%s/tinyasr", base);
    if (n > 0 && (size_t)n < sizeof sub) {
      scan_one_dir(sub, packs, n_packs, vad, vad_cap, lid, lid_cap, para, para_cap);
    }
    if (*n_packs > 1) qsort(packs, (size_t)*n_packs, sizeof *packs, compare_packs);
  }
  return *n_packs > 0 && vad && vad[0] != '\0';
}

// Finds a pack and its exact canonical language code for `lang` (exact/alias match first, then base-language match).
static int find_pack_lang(const Pack *packs, int n_packs, const char *lang, int *pack_idx, char out_lang[MAX_LANG_LEN]) {
  if (!lang || !*lang) return 0;
  char mapped[MAX_LANG_LEN];
  canonicalize_lang_alias(lang, mapped);
  if (!mapped[0]) return 0;
  for (int i = 0; i < n_packs; i++) {
    for (int j = 0; j < packs[i].n_langs; j++) {
      if (lang_eq(packs[i].langs[j], mapped)) {
        if (pack_idx) *pack_idx = i;
        if (out_lang) snprintf(out_lang, MAX_LANG_LEN, "%s", packs[i].langs[j]);
        return 1;
      }
    }
  }
  char want_base[MAX_LANG_LEN], have_base[MAX_LANG_LEN];
  base_lang(mapped, want_base, sizeof want_base);
  if (!want_base[0]) return 0;
  for (int i = 0; i < n_packs; i++) {
    for (int j = 0; j < packs[i].n_langs; j++) {
      base_lang(packs[i].langs[j], have_base, sizeof have_base);
      if (strcmp(want_base, have_base) == 0) {
        if (pack_idx) *pack_idx = i;
        if (out_lang) snprintf(out_lang, MAX_LANG_LEN, "%s", packs[i].langs[j]);
        return 1;
      }
    }
  }
  return 0;
}

static void detect_locale_lang(char out[MAX_LANG_LEN]) {
  out[0] = '\0';
  const char *env = getenv("LC_ALL");
  if (!env || !*env) env = getenv("LC_MESSAGES");
  if (!env || !*env) env = getenv("LANG");
  if (!env || !*env) return;
  char norm[MAX_LANG_LEN];
  canonicalize_lang_alias(env, norm);
  if (strcmp(norm, "c") == 0 || strcmp(norm, "posix") == 0) return;
  snprintf(out, MAX_LANG_LEN, "%s", norm);
}

static uint32_t pick_threads(void) {
  const char *env = getenv("TINYASR_THREADS");
  if (env && *env) {
    long v = strtol(env, NULL, 10);
    if (v >= 1 && v <= 32) return (uint32_t)v;
  }
#ifdef __linux__
  int cap[256], n = 0, max_cap = 0, min_cap = 0;
  for (; n < 256; n++) {
    char p[64];
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
    FILE *f = fopen(p, "r");
    if (!f) break;
    if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
    fclose(f);
    if (n == 0 || cap[n] < min_cap) min_cap = cap[n];
    if (cap[n] > max_cap) max_cap = cap[n];
  }
  if (n > 0 && max_cap > 0 && min_cap < max_cap) {
    int big = 0;
    for (int i = 0; i < n; i++) if (cap[i] * 10 >= max_cap * 9) big++;
    if (big > 0) return (uint32_t)(big > 8 ? 8 : big);
  }
#endif
  long cores = sysconf(_SC_NPROCESSORS_ONLN);
  if (cores > 9) return 8;
  if (cores > 2) return (uint32_t)(cores - 2);
  return 1;
}

static uint8_t *read_whole_file(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  long sz = ftell(f);
  if (sz <= 0 || sz > 128L * 1024 * 1024 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
  uint8_t *buf = malloc((size_t)sz);
  if (!buf) { fclose(f); return NULL; }
  if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

static int load_pack(int idx) {
  if (idx < 0 || idx >= NumPacks) return 0;
  if (ActivePack == idx && ActiveModels) return 1;
  tinyasr_free(ActiveModels);
  ActiveModels = NULL;
  ActivePack = -1;
  char err[512] = "";
  ActiveModels = tinyasr_load_file(Packs[idx].path, VadPath, err, sizeof err);
  if (!ActiveModels) {
    fprintf(stderr, "dictate-tinyasr: %s: %s\n", Packs[idx].path, err);
    return 0;
  }
  if (ParaPath[0]) tinyasr_set_para_file(ActiveModels, ParaPath, err, sizeof err);
  tinyasr_set_threads(ActiveModels, pick_threads());
  ActivePack = idx;
  return 1;
}

static void build_candidates(void) {
  free(Candidates);
  Candidates = NULL;
  TotalLangs = 0;
  size_t cap = 256, len = 0;
  Candidates = malloc(cap);
  if (!Candidates) return;
  Candidates[0] = '\0';
  char seen[MAX_PACKS * MAX_PACK_LANGS][MAX_LANG_LEN];
  int n_seen = 0;
  for (int i = 0; i < NumPacks; i++) {
    for (int j = 0; j < Packs[i].n_langs; j++) {
      const char *code = Packs[i].langs[j];
      int dup = 0;
      for (int s = 0; s < n_seen; s++) if (lang_eq(seen[s], code)) { dup = 1; break; }
      if (dup) continue;
      if (n_seen < MAX_PACKS * MAX_PACK_LANGS) snprintf(seen[n_seen++], MAX_LANG_LEN, "%s", code);
      size_t clen = strlen(code);
      if (len + clen + 2 > cap) {
        cap = (len + clen + 2) * 2;
        char *next = realloc(Candidates, cap);
        if (!next) return;
        Candidates = next;
      }
      if (len > 0) Candidates[len++] = ',';
      memcpy(Candidates + len, code, clen);
      len += clen;
      Candidates[len] = '\0';
      TotalLangs++;
    }
  }
}

static void load_lid(void) {
  if (!LidPath[0] || TotalLangs <= 1) return;
  size_t lid_len = 0, vad_len = 0;
  uint8_t *lid_buf = read_whole_file(LidPath, &lid_len);
  if (!lid_buf) return;
  Lid = tinylid_load(lid_buf, lid_len);
  free(lid_buf);
  if (!Lid) return;
  tinylid_set_threads(Lid, pick_threads());
  uint8_t *vad_buf = read_whole_file(VadPath, &vad_len);
  if (vad_buf) {
    tinylid_set_vad(Lid, vad_buf, vad_len);
    free(vad_buf);
  }
}

static int out_reserve(size_t extra) {
  if (OutLen + extra + 1 <= OutCap) return 1;
  size_t next_cap = OutCap ? OutCap * 2 : 1024;
  while (next_cap < OutLen + extra + 1) next_cap *= 2;
  char *next = realloc(Out, next_cap);
  if (!next) return 0;
  Out = next;
  OutCap = next_cap;
  return 1;
}

static int out_push_byte(char c) {
  if (!out_reserve(1)) return 0;
  Out[OutLen++] = c;
  Out[OutLen] = '\0';
  return 1;
}

static int out_push_utf8(uint32_t cp) {
  if (cp <= 0x7F) return out_push_byte((char)cp);
  if (cp <= 0x7FF) {
    return out_push_byte((char)(0xC0 | (cp >> 6))) && out_push_byte((char)(0x80 | (cp & 0x3F)));
  }
  if (cp <= 0xFFFF) {
    return out_push_byte((char)(0xE0 | (cp >> 12))) &&
           out_push_byte((char)(0x80 | ((cp >> 6) & 0x3F))) &&
           out_push_byte((char)(0x80 | (cp & 0x3F)));
  }
  if (cp <= 0x10FFFF) {
    return out_push_byte((char)(0xF0 | (cp >> 18))) &&
           out_push_byte((char)(0x80 | ((cp >> 12) & 0x3F))) &&
           out_push_byte((char)(0x80 | ((cp >> 6) & 0x3F))) &&
           out_push_byte((char)(0x80 | (cp & 0x3F)));
  }
  return 1;
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static int parse_hex4(const char *p, uint32_t *out) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    int h = hex_val(p[i]);
    if (h < 0) return 0;
    v = (v << 4) | (uint32_t)h;
  }
  *out = v;
  return 1;
}

// Parses a tinyasr_file_next() JSON word array: [{"text":"...","start":...,"end":...,"join":true?}, ...]
static void append_words_json(const char *json) {
  if (!json) return;
  const char *p = json;
  while (*p) {
    while (*p && *p != '{') p++;
    if (!*p) break;
    p++;
    const char *text_start = NULL, *text_end = NULL;
    int join = 0;
    while (*p && *p != '}') {
      while (*p && *p != '"' && *p != '}') p++;
      if (*p != '"') break;
      p++;
      const char *k_start = p;
      while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
      size_t k_len = (size_t)(p - k_start);
      if (*p == '"') p++;
      while (*p && (*p == ' ' || *p == '\t' || *p == ':')) p++;
      if (*p == '"') {
        p++;
        const char *v_start = p;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p += 2; else p++; }
        const char *v_end = p;
        if (*p == '"') p++;
        if (k_len == 4 && memcmp(k_start, "text", 4) == 0) {
          text_start = v_start;
          text_end = v_end;
        }
      } else {
        const char *v_start = p;
        while (*p && *p != ',' && *p != '}' && !isspace((unsigned char)*p)) p++;
        if (k_len == 4 && memcmp(k_start, "join", 4) == 0 && (size_t)(p - v_start) == 4 && memcmp(v_start, "true", 4) == 0) {
          join = 1;
        }
      }
      while (*p && (*p == ' ' || *p == '\t')) p++;
      if (*p == ',') p++;
    }
    if (*p == '}') p++;
    if (!text_start || text_start == text_end) continue;

    // Decode into Out; insert a space before non-joined words unless at start/after whitespace/newline.
    int starts_newline = (text_end - text_start >= 2 && text_start[0] == '\\' && text_start[1] == 'n') ||
                         text_start[0] == '\n';
    if (OutLen > 0 && !join && !starts_newline && Out[OutLen - 1] != ' ' && Out[OutLen - 1] != '\n') {
      if (!out_push_byte(' ')) return;
    }
    for (const char *q = text_start; q < text_end; q++) {
      if (*q == '\\' && q + 1 < text_end) {
        q++;
        switch (*q) {
          case '"': case '\\': case '/': if (!out_push_byte(*q)) return; break;
          case 'n': if (!out_push_byte('\n')) return; break;
          case 'r': if (!out_push_byte('\r')) return; break;
          case 't': if (!out_push_byte('\t')) return; break;
          case 'b': if (!out_push_byte('\b')) return; break;
          case 'f': if (!out_push_byte('\f')) return; break;
          case 'u':
            if (q + 4 < text_end) {
              uint32_t cp = 0;
              if (parse_hex4(q + 1, &cp)) {
                q += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && q + 6 < text_end && q[1] == '\\' && q[2] == 'u') {
                  uint32_t low = 0;
                  if (parse_hex4(q + 3, &low) && low >= 0xDC00 && low <= 0xDFFF) {
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    q += 6;
                  }
                }
                if (!out_push_utf8(cp)) return;
              }
            }
            break;
          default: if (!out_push_byte(*q)) return; break;
        }
      } else {
        if (!out_push_byte(*q)) return;
      }
    }
  }
}

void tinyasr_close(void) {
  tinyasr_free(ActiveModels);
  ActiveModels = NULL;
  ActivePack = -1;
  tinylid_free(Lid);
  Lid = NULL;
  free(Candidates);
  Candidates = NULL;
  free(Out);
  Out = NULL;
  OutLen = OutCap = 0;
  NumPacks = TotalLangs = 0;
  VadPath[0] = LidPath[0] = ParaPath[0] = '\0';
  DefaultLang[0] = LocaleLang[0] = LastLang[0] = '\0';
}

// Fast availability check without loading weights.
int tinyasr_available(const char *dir, const char *lang) {
  Pack *packs = calloc(MAX_PACKS, sizeof *packs);
  if (!packs) return 0;
  int n_packs = 0, ok = 0;
  char vad[4096];
  if (discover_models(dir, packs, &n_packs, vad, sizeof vad, NULL, 0, NULL, 0)) {
    ok = (lang && *lang) ? find_pack_lang(packs, n_packs, lang, NULL, NULL) : 1;
  }
  free(packs);
  return ok;
}

int tinyasr_open(const char *dir, const char *lang) {
  tinyasr_close();
  if (!discover_models(dir, Packs, &NumPacks, VadPath, sizeof VadPath, LidPath, sizeof LidPath, ParaPath, sizeof ParaPath)) {
    return 0;
  }
  build_candidates();
  load_lid();
  detect_locale_lang(LocaleLang);

  int initial_pack = 0;
  if (lang && *lang) {
    if (!find_pack_lang(Packs, NumPacks, lang, &initial_pack, DefaultLang)) {
      fprintf(stderr, "dictate-tinyasr: no installed model pack supports language '%s'\n", lang);
      tinyasr_close();
      return 0;
    }
  } else if (LocaleLang[0]) {
    find_pack_lang(Packs, NumPacks, LocaleLang, &initial_pack, NULL);
  }
  if (!load_pack(initial_pack)) {
    tinyasr_close();
    return 0;
  }
  return 1;
}

const char *tinyasr_run(const float *pcm, int samples, const char *language, const char *context) {
  if (!NumPacks || !pcm || samples <= 0) return NULL;
  int pack_idx = ActivePack >= 0 ? ActivePack : 0;
  char lang[MAX_LANG_LEN] = "";

  if (language && *language) {
    if (!find_pack_lang(Packs, NumPacks, language, &pack_idx, lang)) {
      fprintf(stderr, "dictate-tinyasr: no installed model pack supports language '%s'\n", language);
      return NULL;
    }
  } else if (DefaultLang[0]) {
    find_pack_lang(Packs, NumPacks, DefaultLang, &pack_idx, lang);
  } else if (Lid && Candidates && Candidates[0] && TotalLangs > 1) {
    char detected[MAX_LANG_LEN] = "";
    float prob = 0.f;
    int det = tinylid_detect(Lid, pcm, (size_t)samples, Candidates, detected, sizeof detected, &prob);
    if (det == 1 && prob >= 0.4f && find_pack_lang(Packs, NumPacks, detected, &pack_idx, lang)) {
      if (prob >= 0.6f) snprintf(LastLang, sizeof LastLang, "%s", lang);
    }
  }

  if (!lang[0] && LastLang[0]) find_pack_lang(Packs, NumPacks, LastLang, &pack_idx, lang);
  if (!lang[0] && LocaleLang[0]) find_pack_lang(Packs, NumPacks, LocaleLang, &pack_idx, lang);
  if (!lang[0]) {
    pack_idx = ActivePack >= 0 ? ActivePack : 0;
    snprintf(lang, sizeof lang, "%s", Packs[pack_idx].langs[0]);
  }

  if (!load_pack(pack_idx)) return NULL;

  char err[512] = "";
  tinyasr_file *f = tinyasr_file_new(ActiveModels, lang, 0, err, sizeof err);
  if (!f) {
    fprintf(stderr, "dictate-tinyasr: %s\n", err);
    return NULL;
  }
  if (context && *context) tinyasr_file_set_context(f, context, NULL, NULL, 0.f);

  OutLen = 0;
  if (Out) Out[0] = '\0';
  tinyasr_file_push(f, pcm, (size_t)samples);
  const char *chunk;
  while ((chunk = tinyasr_file_next(f)) != NULL) append_words_json(chunk);
  tinyasr_file_finish(f);
  while ((chunk = tinyasr_file_next(f)) != NULL) append_words_json(chunk);
  tinyasr_file_free(f);
  return Out ? Out : "";
}
