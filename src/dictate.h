int clean_load(const char *path);          // 0 when the model can't be used; clean() then returns its text as it is
const char *clean(const char *text, int before, int *until, int hold);
int next_word(const char **text, const char **word);
char *format_numbers(const char *text);
char *spell_names(const char *text);
void load_words(void);                     // from then on the speech model gets the words the user listed right
struct transcribe_session *speech_open(const char *path);  // NULL when it can't be used
