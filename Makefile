PY = ~/.venvs/remove-watermark/bin/python
CMD = $(PY) remove_heygen.py
EXTRA ?=

# First time:
#   make setup
#
# Then:
#   make check VIDEO="my video.mp4"
#   make test  VIDEO="my video.mp4"
#   make video VIDEO="my video.mp4"

.PHONY: setup check test video

setup:
	python3 -m venv ~/.venvs/remove-watermark
	~/.venvs/remove-watermark/bin/pip install --no-cache-dir -r requirements.txt
	~/.venvs/remove-watermark/bin/pip install torch
	@echo ""
	@echo "✅ Ready. Put your video in input/"

check:
	$(CMD) "input/$(VIDEO)" --check $(EXTRA)

test:
	$(CMD) "input/$(VIDEO)" --seconds 5 $(EXTRA)

video:
	$(CMD) "input/$(VIDEO)" $(EXTRA)
