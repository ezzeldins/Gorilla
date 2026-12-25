CC = gcc
CFLAGS = $(shell cat .buildflags)
TEST_FLAGS = -DMOTHER_MATRIX_FAULTS -Iinclude -Itraining -Itests
SRCS = $(wildcard src/*.c training/*.c tests/*.c)
HEADERS = $(wildcard include/*.h training/*.h tests/*.h)
PYTHON = $(if $(wildcard .venv/bin/python3),.venv/bin/python3,python3)

guerrilla: $(SRCS) $(HEADERS) .buildflags
	$(CC) $(CFLAGS) $(TEST_FLAGS) $(SRCS) -o $@ -lm

# the same tests with the address and undefined behavior sanitizers
sanitize:
	$(CC) -std=c99 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -pthread \
	    $(TEST_FLAGS) $(SRCS) -o guerrilla-sanitized -lm
	./guerrilla-sanitized

# these need PyTorch (requirements.txt), ARGS=--scalar turns NEON off
validate:
	$(PYTHON) scripts/validate_against_pytorch.py $(ARGS)

validate-drift:
	$(PYTHON) scripts/validate_adam_drift.py $(ARGS)

bench:
	$(PYTHON) scripts/benchmark_vs_pytorch.py $(ARGS)

clean:
	rm -rf guerrilla guerrilla-sanitized *.dSYM scripts/__pycache__

.PHONY: sanitize validate validate-drift bench clean
