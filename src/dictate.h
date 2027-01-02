int clean_load(const char *path);          // 0 when the model can't be used; clean() then returns its text as it is
const char *clean(const char *text, int before, int *until, int hold);
int alone(const char *text);               // a Chinese or Japanese character
int next_word(const char **text, const char **word);
int is_english(const char *text);
char *format_numbers(const char *text);
char *spell_names(const char *text);
int everyday(const char *word, int n, int *name);      // a common word in one of our languages; name: has a capital
int has_capital(const char *word, int n);              // whether a UTF-8 word contains an uppercase letter
void load_words(void);                     // from then on the speech model gets the words the user listed right
void add_name(const char *word, int n, int (*common)(const char *, int, int *));       // the same, but it never replaces a common word
const char *words_context(void);           // listed and window words, space-separated, for context biasing
typedef struct speech speech;
int speech_available(const char *speech_path, const char *fallback_dir);  // cheap pre-fork check
speech *speech_open(const char *speech_path, const char *fallback_dir);   // NULL when it can't be used
int speech_is_tinyasr(const speech *s);
const char *speech_run(speech *s, const float *sound, int samples, const char *language, const char *context, int allow_truncated);
void speech_reset(speech *s);              // clear any per-utterance language latch
void speech_set_encoder(speech *s, int (*encode)(const float *, int, int, float *, int));
