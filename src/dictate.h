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
struct transcribe_session *speech_open(const char *path);  // NULL when it can't be used
