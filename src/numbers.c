// Writes spoken numbers, times, money, emails and links the way people type them. Leaves lone numbers under ten as words.
#define PCRE2_CODE_UNIT_WIDTH 8
#include <ctype.h>
#include <pcre2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEENS "seventeen|thirteen|fourteen|eighteen|nineteen|fifteen|sixteen|eleven|twelve"
#define UNITS "one|two|three|four|five|six|seven|eight|nine"
#define TENS "seventy|twenty|thirty|eighty|ninety|forty|fifty|sixty"
#define WORD TEENS "|" TENS "|ten|zero|" UNITS
#define SCALE "hundred|thousand|million|billion"
#define NUMBER "(?:(?:" WORD ")(?:[ -](?:" WORD "|" SCALE "|and(?= (?:" WORD "))))*)"
// the number before "point", where "and" follows only a hundred or more: not "five and two point three"
#define WHOLE "(?:(?:" WORD ")(?:[ -](?:" WORD "|(?:" SCALE ")(?: and(?= (?:" WORD ")))?))*)"
#define ORDINAL "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth"
// "may first" and "march second" are dates only with a capital
#define MONTH "January|February|(?-i:March)|April|(?-i:May)|June|July|August|September|October|November|December"
#define HOUR UNITS "|ten|eleven|twelve|1[0-2]|[1-9]"
#define MINUTE "[0-5]\\d|oh[ -](?:" UNITS ")|(?:twenty|thirty|forty|fifty)(?:[ -](?:" UNITS "))?|ten|" TEENS
#define AMPM "([ap])\\.?\\s?m\\b\\.?"
#define USER "[A-Za-z0-9]+(?:(?: dot | underscore | dash |[._-])[A-Za-z0-9]+)*"
#define NOT_USER "look|looks|looked|looking|it|me|us|them|him|her|you|is|are|was|were|be|up|out|here|there|live|available|site|page"
#define TLD "com|org|net|io|dev|co|ai|app|edu|gov|uk|de"
#define DOMAIN "[A-Za-z0-9-]+(?:(?: dot |\\.)[A-Za-z0-9-]+)*(?: dot |\\.)(?:" TLD "|me|us)"

static const char *Names[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
  "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
static const char *Ordinals[] = {"", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
  "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth", "thirtieth"};

typedef struct { const char *s; int n; } Span;
typedef struct { const char *text; const size_t *at; int groups; } Match;
typedef int Rule(const Match *, FILE *);               // writes the replacement, or returns 0 to leave the match alone

static Span group(const Match *m, int i) {
  if (i >= m->groups || m->at[2 * i] == PCRE2_UNSET) return (Span){"", 0};
  return (Span){m->text + m->at[2 * i], m->at[2 * i + 1] - m->at[2 * i]};
}
static int is(Span s, const char *w) { return (int)strlen(w) == s.n && !strncasecmp(s.s, w, s.n); }
static int name(Span s) { for (int i = 0; i < 28; i++) if (is(s, Names[i])) return i < 20 ? i : (i - 18) * 10; return -1; }
static Span word(Span *s) {                            // takes the next word off the front
  while (s->n && (*s->s == ' ' || *s->s == '-')) s->s++, s->n--;
  Span w = {s->s, 0};
  while (w.n < s->n && s->s[w.n] != ' ' && s->s[w.n] != '-') w.n++;
  s->s += w.n; s->n -= w.n;
  return w;
}
// "two thousand five hundred and ten" is 2510; -1 when it is not one number ("five six", "one hundred and two hundred")
static long value(Span s) {
  long total = 0, now = 0, least = 0;                  // least: the smallest of thousand and up so far
  enum { START, UNIT, TEN, SCALED } last = START;
  if (s.n && isdigit((uint8_t)*s.s)) return s.n > 15 ? -1 : atol(s.s);
  for (Span w; (w = word(&s)).n;) {
    long scale = is(w, "hundred") ? 100 : is(w, "thousand") ? 1000 : is(w, "million") ? 1000000 : is(w, "billion") ? 1000000000 : 0;
    if (is(w, "and")) {
      if (last != SCALED) return -1;
      continue;
    }
    if (scale) {
      if (scale == 100 ? now > 99 : least && scale >= least) return -1;
      if (scale == 100) now = (now ? now : 1) * 100;
      else total += (now ? now : 1) * scale, now = 0, least = scale;
      last = SCALED;
      continue;
    }
    int v = name(w);
    if (v < 0 || last == UNIT || (last == TEN && (v < 1 || v > 9)) || (last == SCALED && !v)) return -1;
    now += v; last = v >= 20 ? TEN : UNIT;
  }
  return total + now;
}

static char *replace(char *text, const char *pattern, int flags, Rule *rule) {
  int error; size_t offset, size, len = strlen(text), done = 0, from = 0;
  pcre2_code *re = pcre2_compile((PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED, flags | PCRE2_UTF | PCRE2_UCP, &error, &offset, 0);
  if (!re) return text;
  pcre2_match_data *data = pcre2_match_data_create_from_pattern(re, 0);
  char *result;
  FILE *out = open_memstream(&result, &size);
  int groups;
  while ((groups = pcre2_match(re, (PCRE2_SPTR)text, len, from, 0, data, 0)) > 0) {
    Match m = {text, pcre2_get_ovector_pointer(data), groups};
    fwrite(text + done, 1, m.at[0] - done, out);
    if (!rule(&m, out)) fwrite(text + m.at[0], 1, m.at[1] - m.at[0], out);
    done = from = m.at[1];
  }
  fwrite(text + done, 1, len - done, out);
  fclose(out); pcre2_match_data_free(data); pcre2_code_free(re); free(text);
  return result;
}
#define PUT(span) (span).n, (span).s

static int decimal(const Match *m, FILE *o) {          // "four point three", "one point two point three"
  Span rest = group(m, 2);
  long whole = value(group(m, 1));
  char digits[256]; int n = 0, tens = 0, space = rest.s[rest.n - 1] == ' ';
  for (Span w; (w = word(&rest)).n;) {
    if (isdigit((uint8_t)*w.s)) n += snprintf(digits + n, sizeof digits - n, "%.*s", PUT(w));
    else if (is(w, "point")) n += snprintf(digits + n, sizeof digits - n, ".");
    else if (name(w) < 0) return 0;
    else {
      if (tens && name(w) > 0 && name(w) < 10) n--;      // "twenty five" is 25
      n += snprintf(digits + n, sizeof digits - n, "%d", name(w));
    }
    tens = name(w) >= 20;
    if (n >= (int)sizeof digits) return 0;
  }
  if (whole < 0) return 0;
  return fprintf(o, "%ld.%s%s", whole, digits, space ? " " : "");
}
// The dot of "p.m." may end the sentence too: it does before a capital, unless that is a day, a month or a time zone,
// or only words about time come before it ("Tomorrow at five p.m. John called").
static int ends_sentence(const Match *m) {
  static const char *part[] = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April",
    "May", "June", "July", "August", "September", "October", "November", "December", "Eastern", "Central", "Mountain", "Pacific", "I"},
    *time[] = {"at", "on", "by", "from", "until", "till", "since", "before", "after", "around", "about", "starting", "every", "this", "next", "last",
    "today", "tonight", "tomorrow", "yesterday", "morning", "afternoon", "evening", "night", "day", "week", "and", "so", "then"};
  const char *after = m->text + m->at[1], *from = m->text + m->at[0];
  if (after[-1] != '.' || *after != ' ' || !isupper((uint8_t)after[1]) || isupper((uint8_t)after[2])) return 0;
  Span rest = {after, strlen(after)}, next = word(&rest);
  while (next.n && !isalpha((uint8_t)next.s[next.n - 1])) next.n--;
  for (size_t i = 0; i < sizeof part / sizeof *part; i++) if (is(next, part[i])) return 0;
  while (from > m->text && !strchr(".?!", from[-1])) from--;
  for (rest = (Span){from, m->text + m->at[0] - from}; (next = word(&rest)).n;) {
    int known = 0;
    while (next.n && !isalpha((uint8_t)next.s[next.n - 1])) next.n--;
    while (next.n && !isalpha((uint8_t)*next.s)) next.s++, next.n--;
    for (size_t i = 0; i < 7; i++) known |= is(next, part[i]);
    for (size_t i = 0; i < sizeof time / sizeof *time; i++) known |= is(next, time[i]);
    if (next.n && !known) return 1;
  }
  return 0;
}
static int clock_(const Match *m, FILE *o) {           // "four thirty p.m.", "nine oh five a.m."
  Span minute = group(m, 2);
  if (minute.n && tolower(*minute.s) == 'o') word(&minute);
  long h = value(group(m, 1)), min = minute.n ? value(minute) : 0;
  if (h < 1 || h > 12 || min < 0 || min > 59) return 0;
  fprintf(o, "%ld", h);
  if (min) fprintf(o, ":%02ld", min);
  return fprintf(o, " %cM%s", toupper(*group(m, 3).s), ends_sentence(m) ? "." : "");
}
static int day(const Match *m, FILE *o) {              // "January twenty third"
  int v = 1;
  while (!is(group(m, 3), Ordinals[v])) v++;
  if (v == 21) v = 30;
  if (group(m, 2).n) {
    if (v > 9) return 0;
    v += name(group(m, 2));
  }
  return v <= 31 && fprintf(o, "%.*s %d", PUT(group(m, 1)), v);
}
static int month(const Match *m, FILE *o) {
  long v = value(group(m, 2));
  return v >= 1 && v <= 31 && fprintf(o, "%.*s %ld", PUT(group(m, 1)), v);
}
static int number(const Match *m, FILE *o) {
  Span s = group(m, 0), rest = {s.s + s.n, strlen(s.s + s.n)}, next = word(&rest);
  while (next.n && !isalpha((uint8_t)next.s[next.n - 1])) next.n--;
  for (int i = 1; i < 22 && (s.s[s.n] == ' ' || s.s[s.n] == '-'); i++) if (is(next, Ordinals[i])) return 0;   // "sixty-second"
  long v = value(s);
  if (v < 0 || (v < 10 && !memchr(s.s, ' ', s.n) && !memchr(s.s, '-', s.n))) return 0;
  if (v < 10000) return fprintf(o, "%ld", v);
  char d[32]; int n = sprintf(d, "%ld", v);
  for (int i = 0; i < n; i++) { if (i && (n - i) % 3 == 0) fputc(',', o); fputc(d[i], o); }
  return 1;
}
static int measured(const Match *m, FILE *o) { return fprintf(o, "%ld%.*s", value(group(m, 1)), PUT(group(m, 2))); }
static int percent(const Match *m, FILE *o) { return fprintf(o, "%.*s%%", PUT(group(m, 1))); }
static int dollars(const Match *m, FILE *o) {
  fprintf(o, "$%.*s", PUT(group(m, 1)));
  if (group(m, 3).n) fprintf(o, ".%02ld", value(group(m, 3)));
  return fprintf(o, "%.*s", PUT(group(m, 2))) >= 0;
}
static int euros(const Match *m, FILE *o) { return fprintf(o, "€%.*s", PUT(group(m, 1))); }
static int bytes(const Match *m, FILE *o) { return fprintf(o, "%.*s %cB", PUT(group(m, 1)), toupper(*group(m, 2).s)); }
static void address(Span s, FILE *o) {                 // "priya dot raman" is priya.raman
  static const struct { const char *said, *typed; } As[] = {{" dot ", "."}, {" underscore ", "_"}, {" dash ", "-"}, {" slash ", "/"}, {" ", ""}};
  while (s.n) {
    int i = 0, k = 0;
    while (i < 5 && ((k = strlen(As[i].said)) > s.n || strncasecmp(s.s, As[i].said, k))) i++;
    if (i < 5) fputs(As[i].typed, o); else fputc(tolower(*s.s), o), k = 1;
    s.s += k; s.n -= k;
  }
}
static int email(const Match *m, FILE *o) {
  Span all = group(m, 0), user = group(m, 1);
  int spoken = memchr(user.s, '.', user.n) != 0;
  for (int i = 0; i + 5 <= all.n && !spoken; i++) spoken = !strncasecmp(all.s + i, " dot ", 5);
  if (!spoken) return 0;
  address(user, o); fputc('@', o); address(group(m, 2), o);
  return 1;
}
static int web(const Match *m, FILE *o) { address(group(m, 1), o); return 1; }
static int found;
static int seen(const Match *m, FILE *o) { (void)m; (void)o; found = 1; return 0; }
static int has(const char *text, const char *pattern) { found = 0; free(replace(strdup(text), pattern, PCRE2_CASELESS, seen)); return found; }

char *format_numbers(const char *text) {               // the caller frees the result
  enum { I = PCRE2_CASELESS };
  char *t = strdup(text);
  int stop = has(t, AMPM "\\s*$") && has(t, "[.?!]\\s*$");   // the dot of "p.m." also ended the sentence
  t = replace(t, "\\b(" WHOLE "|\\d+) point ((?:(?:(?:" TENS ")-(?:" UNITS ")|" WORD "|\\d+|point(?= (?:" WORD "|\\d)))[ ]?)+)(?=\\W|$)", I, decimal);
  t = replace(t, "\\b(" HOUR ")(?:[ :.](" MINUTE "))? ?" AMPM, I, clock_);
  if (stop && !has(t, "[.?!]\\s*$")) {
    size_t n = strlen(t);
    while (n && isspace((uint8_t)t[n - 1])) n--;
    t = realloc(t, n + 2); strcpy(t + n, ".");
  }
  t = replace(t, "\\b(" MONTH ") (?:the )?(?:(twenty|thirty)[ -])?(" ORDINAL ")\\b", I, day);
  t = replace(t, "\\b(" MONTH ") (\\d\\d?)(?:st|nd|rd|th)\\b", 0, month);
  t = replace(t, "\\b(" MONTH ") (" WORD ")\\b(?!(?:-| (?:" WORD "|" SCALE "|" ORDINAL "|people|of|or|and)\\b))", 0, month);
  t = replace(t, "\\b" NUMBER "(?=\\W|$)", I, number);
  t = replace(t, "\\b(" WORD ")( (?:percent|per cent|dollars?|cents?|euros?|pounds?|[kMGT]B|gigabytes?|megabytes?|terabytes?|gigs?|milliseconds?)\\b)", I, measured);
  t = replace(t, "(\\d) (?:percent|per cent)\\b", I, percent);
  t = replace(t, "\\$?(\\d[\\d,.]*\\d|\\d)( million| billion)? dollars?(?: and (\\d+) cents?)?\\b", I, dollars);
  t = replace(t, "(\\d[\\d,.]*) euros?\\b", I, euros);
  t = replace(t, "(\\d) ([gm])(?:iga|ega)bytes?\\b", I, bytes);
  t = replace(t, "\\b(?!(?:" NOT_USER ") at )(" USER ") at (" DOMAIN ")\\b", I, email);
  return replace(t, "\\b(?:(?<=//)|(?!(?:the|a|an|this|that|every|each|another) dot ))((?:[A-Za-z0-9-]+ dot )+(?:" TLD ")(?: slash [A-Za-z0-9-]+)*)\\b", I, web);
}
