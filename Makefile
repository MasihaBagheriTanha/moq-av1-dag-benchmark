DEFAULT_PREFIX := /home/stud/masiha/.conda/envs/moq-killtest
ifneq ($(wildcard $(CONDA_PREFIX)/include/aom/aomcx.h),)
  AOM_PREFIX := $(CONDA_PREFIX)
else
  AOM_PREFIX := $(DEFAULT_PREFIX)
endif
CC ?= /usr/bin/gcc

CFLAGS = -O3 -Wall -Wextra -std=c11 -I$(AOM_PREFIX)/include
LDFLAGS = -L$(AOM_PREFIX)/lib -Wl,-rpath,$(AOM_PREFIX)/lib -laom -lm

TARGET = build/aom_dag_enc
SRC = src/aom_dag_enc.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p build
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -rf build
