CFLAGS ?= -march=native
MODELS ?= /usr/share/omarchy-dictation
SPEECH ?= $(MODELS)
TINYASR ?= ../tinyasr
TINYASR_LIB ?= $(TINYASR)/target/release/libtinyasr.a
TRANSCRIBE ?= 1
ifeq ($(TRANSCRIBE),0)
  SPEECH_CPPFLAGS := -DNO_TRANSCRIBE
  SPEECH_LIBS :=
else
  SPEECH_CPPFLAGS :=
  SPEECH_LIBS := -ltranscribe
endif
override CFLAGS += -Wall -Wextra -O3 -ffast-math -fopenmp
CLEAN = src/clean.c src/names.c src/numbers.c

all: dictate dictation-clean libomarchy-speech.so

.build-config: .force
	@cfg="TRANSCRIBE=$(TRANSCRIBE) MODELS=$(MODELS) SPEECH=$(SPEECH)"; \
	  [ -f $@ ] && [ "$$(cat $@)" = "$$cfg" ] || printf '%s\n' "$$cfg" > $@

dictate: src/dictate.c src/speech.c src/words.c $(CLEAN) src/dictate.h .build-config
	$(CC) $(CPPFLAGS) $(SPEECH_CPPFLAGS) $(CFLAGS) -DMODELS='"$(MODELS)"' -DSPEECH='"$(SPEECH)"' $(LDFLAGS) -o $@ src/dictate.c src/speech.c src/words.c $(CLEAN) $(SPEECH_LIBS) -lm -lpcre2-8

dictation-clean: src/dictation-clean.c $(CLEAN) src/dictate.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ src/dictation-clean.c $(CLEAN) -lm -lpcre2-8

libomarchy-speech.so: src/speech.c src/words.c src/names.c src/dictate.h .build-config
	$(CC) $(CPPFLAGS) $(SPEECH_CPPFLAGS) $(CFLAGS) -DMODELS='"$(MODELS)"' -shared -fPIC -Wl,-rpath,'$$ORIGIN' $(LDFLAGS) -o $@ src/speech.c src/words.c src/names.c $(SPEECH_LIBS) -lm -lpcre2-8

test: dictation-clean
	./test.sh $(CLEANUP)

dictate-npu.so: src/npu.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -shared -fPIC $(LDFLAGS) -o $@ src/npu.c -lopenvino_c

dictate-tinyasr.so: src/tinyasr.c $(TINYASR_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -shared -fPIC -I$(TINYASR)/include $(LDFLAGS) -o $@ src/tinyasr.c $(TINYASR_LIB) -lm -lpthread

.PHONY: all test .force
