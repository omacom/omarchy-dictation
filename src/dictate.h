int clean_load(const char *path);          // 0 when the model can't be used; clean() then returns its text as it is
const char *clean(const char *text, int before, int *until, int hold);
int alone(const char *text);               // a Chinese or Japanese character
int next_word(const char **text, const char **word);
int is_english(const char *text);
char *format_numbers(const char *text);
char *spell_names(const char *text);
int everyday(const char *word, int n);     // a common word in one of our languages
void add_word(const char *word, int n);    // from then on the speech model gets it right
void load_words(void);                     // the same for the words the user listed
struct transcribe_session *speech_open(const char *path);  // NULL when it can't be used
