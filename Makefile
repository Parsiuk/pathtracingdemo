CC      ?= gcc
CFLAGS  ?= -O2 -g
CFLAGS  += -std=c11 -Wall -Wextra $(shell pkg-config --cflags vulkan glfw3)
LDLIBS  += $(shell pkg-config --libs vulkan glfw3) -lm

SHADERS := trace.rgen trace.rint trace.rchit trace.rmiss shadow.rmiss \
           temporal.comp atrous.comp taa.comp compose.comp \
           bloom.comp post.comp
SPV     := $(SHADERS:%=build/%.spv)

all: build/raytracer $(SPV)

build/raytracer: src/main.c | build
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

build/%.spv: shaders/% shaders/common.glsl shaders/frame.glsl shaders/shapes.glsl | build
	glslc --target-env=vulkan1.2 -O $< -o $@

build:
	mkdir -p build

run: all
	./build/raytracer

debug: all
	./build/raytracer --validate

clean:
	rm -rf build

.PHONY: all run debug clean
