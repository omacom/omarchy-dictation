CFLAGS ?= -march=native
MODELS ?= /usr/share/omarchy-dictation
override CFLAGS += -Wall -Wextra -O3 -ffast-math -fopenmp
CLEAN = src/clean.c src/names.c src/numbers.c

all: dictate dictation-clean

dictate: src/dictate.c src/words.c $(CLEAN) src/dictate.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMODELS='"$(MODELS)"' $(LDFLAGS) -o $@ src/dictate.c src/words.c $(CLEAN) -ltranscribe -lm -lpcre2-8

dictation-clean: src/dictation-clean.c $(CLEAN) src/dictate.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ src/dictation-clean.c $(CLEAN) -lm -lpcre2-8

test: dictation-clean
	./test.sh $(CLEANUP)

dictate-npu.so: src/npu.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -shared -fPIC $(LDFLAGS) -o $@ src/npu.c -lopenvino_c

.PHONY: all test
