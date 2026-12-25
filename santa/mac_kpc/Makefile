# Exact processor counts around one call, on a Mac. AI-assisted (Claude), human review required. MIT.
#
#   make build                 as yourself: compiles, needs no root
#   sudo make run              counts all events for known_kernel.c, whose counts are known, and writes build/known_kernel.json
#   sudo make run KERNEL=/path/to/kernel.dylib EVENTS=INST_BRANCH,L1D_CACHE_MISS_LD REPS=101
#
# Root runs one program, build/kpc_region, and only to switch the counters on and off again. The code that is measured runs as you: the
# program gives root up before it loads it. Nothing is installed, nothing stays changed. Close Instruments first: it uses the same counters.
# (macOS keeps a background tracer, tailspind, on them as well: that one makes room by itself and comes back.)
KERNEL ?= $(CURDIR)/build/known_kernel.dylib
EVENTS ?= all
REPS   ?= 21
OUT    ?= $(CURDIR)/build/$(basename $(notdir $(KERNEL))).json

.PHONY: build run
build: build/kpc_region build/known_kernel.dylib

build/kpc_region: kpc_region.c
	mkdir -p build && cc -O2 -Wall -Wextra -o $@ $<
build/known_kernel.dylib: known_kernel.c
	mkdir -p build && cc -O2 -Wall -dynamiclib -o $@ $<

# no compiling as root: the files would belong to root afterwards
run:
	@[ "$$(id -u)" = 0 ] || { echo "The counters need root: sudo make run"; exit 1; }
	@[ -x build/kpc_region ] && [ -f "$(KERNEL)" ] || { echo "Not built yet: run 'make build' first, without sudo"; exit 1; }
	@build/kpc_region $(if $(KEEP_ROOT),--keep-root) "$(KERNEL)" "$(EVENTS)" "$(OUT)" "$(REPS)"
