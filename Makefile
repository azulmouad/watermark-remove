PY = ~/.venvs/remove-watermark/bin/python

# HeyGen watermark (default):
#   make check VIDEO="my video.mp4"
#   make test  VIDEO="my video.mp4"
#   make video VIDEO="my video.mp4"
#
# Other watermark (old company logo):
#   make check VIDEO="clip.mp4" SCRIPT=old
#   make video VIDEO="clip.mp4" SCRIPT=old ENGINE=lama
#
# First time:
#   make setup

SCRIPT ?= heygen
ENGINE ?=

ifeq ($(SCRIPT),old)
  CMD = $(PY) remove_watermark.py
  ifneq ($(ENGINE),)
    CMD += --engine $(ENGINE)
  endif
else
  CMD = $(PY) remove_heygen.py
endif

EXTRA ?=

.PHONY: setup check test video

setup:
	python3 -m venv ~/.venvs/remove-watermark
	~/.venvs/remove-watermark/bin/pip install --no-cache-dir -r requirements.txt
	~/.venvs/remove-watermark/bin/pip install torch
	@echo ""
	@echo "✅ Ready. Put your video in input/ and a logo screenshot in watermark/"

check:
	$(CMD) "input/$(VIDEO)" --check $(EXTRA)

test:
	$(CMD) "input/$(VIDEO)" --seconds 5 $(EXTRA)

video:
	$(CMD) "input/$(VIDEO)" $(EXTRA)
