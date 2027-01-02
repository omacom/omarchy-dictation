int clean_load(const char *path);          // 0 when the model can't be used; clean() then returns its text as it is
const char *clean(const char *text, int before, int *until, int hold);
int alone(const char *text);               // a Chinese or Japanese character
int next_word(const char **text, const char **word);
int is_english(const char *text);
char *format_numbers(const char *text);
char *spell_names(const char *text);
int everyday(const char *word, int n, int *name);      // a common word in one of our languages; name: has a capital
void load_words(void);                     // from then on the speech model gets the words the user listed right
void add_name(const char *word, int n, int (*common)(const char *, int, int *));       // the same, but it never replaces a common word
const char *words_context(void);           // space-separated user words and window names, for context-biasing backends

struct speech;
typedef int (*speech_encoder)(const float *mel, int frames, int valid, float *out, int n);
typedef const char *(*speech_reviser)(const char *text, float (*score)(const char *text, void *context), void *context);

int speech_available(const char *path, const char *fallback_dir);                      // 1 when a usable speech backend/model is present
struct speech *speech_open(const char *path, const char *fallback_dir);                // NULL when no speech backend can be used
const char *speech_transcribe(struct speech *s, const float *pcm, int samples, const char *language, int allow_truncated);
int speech_is_cohere(const struct speech *s);
void speech_set_encoder(speech_encoder encoder);
void speech_set_reviser(speech_reviser reviser);
