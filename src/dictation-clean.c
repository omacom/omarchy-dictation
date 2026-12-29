// dictation-clean MODEL < transcript > text
#include <stdio.h>
#include <string.h>
#include "dictate.h"

int main(int argc, char **argv) {
  static char in[1 << 16 | 1];
  if (!fread(in, 1, sizeof in - 1, stdin)) return 0;
  if (argc > 1) clean_load(argv[1]);
  const char *text = spell_names(in);
  int to = strlen(text);
  fputs(format_numbers(clean(text, 0, &to, 0)), stdout);
  return 0;
}
