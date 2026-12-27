# make restart   stop the app if it runs, start it in the background, wait until it answers
# make race      build the timed test (Rust, http://localhost:8766/race); make race-check compares it with the Python
# make hands     build the drawn hands next to the sticky board (Rust); then reload the page
# make watch     what "whole Mac" mode is doing, as it happens
# make mac       build the helper that types into other apps; make mac-check tests it in TextEdit (takes the focus for 20 s)
# make weights  download the trained weights (GitHub release) into live/, never over existing ones; make weights-export packs yours without the recordings
# make train     train the letter net on the phone clips, all on this Mac (race/train/phone.py; ARGS=--exam, --quick)
# make phone     record typing clips from a phone, over ngrok, until ctrl+C
# make stop / make run (in this terminal) / make log / make status
PORT = 8766
LOG = live/app.log
# Only our own app: whatever else might hold the port is left alone
PID = $$(lsof -nP -tiTCP:$(PORT) -sTCP:LISTEN | while read p; do ps -o command= -p $$p | grep -q 'live/app\.py' && echo $$p; done)

.PHONY: weights weights-export watch hands mac mac-check phone train restart stop run log status race race-check

# Homebrew's rustc has no WebAssembly target, the rustup one does
RUST = PATH="$$(dirname "$$(rustup which rustc)"):$$PATH"

race:
	@cd race/web && $(RUST) trunk build --release

WEIGHTS = https://github.com/JacksonFaulkner/couchtype/releases/download/weights-v1/couchtype-weights.tar.gz

weights:
	@if [ -e live/model.pt ]; then echo "live/model.pt is already there: left alone"; else \
	mkdir -p dist && curl -fL --progress-bar -o dist/couchtype-weights.tar.gz "$(WEIGHTS)" && \
	(cd dist && shasum -a 256 -c ../live/weights.sha256) && \
	tar -xzkf dist/couchtype-weights.tar.gz -C live && echo "weights are in live/"; fi

weights-export:
	@uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy python live/export_weights.py

hands:
	@cd race && $(RUST) cargo build -q --release -p race-hands --target wasm32-unknown-unknown

mac:
	@cd race && $(RUST) cargo build -q --release -p couchtype-mac

mac-check: mac
	@cd race && $(RUST) cargo test -q -p couchtype-mac && python3 mac/tests/textedit.py

race-check:
	@cd race && $(RUST) cargo test -q -p race-core && $(RUST) cargo build -q --release -p race-core --example replay
	@uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy python race/check.py race/target/release/examples/replay

restart: stop
	@nohup sh live/run.sh > $(LOG) 2>&1 & \
	n=0; until curl -s -o /dev/null localhost:$(PORT); do \
	  n=$$((n+1)); if [ $$n -gt 300 ]; then echo "did not start:"; tail -20 $(LOG); exit 1; fi; sleep 0.2; done; \
	echo "up: http://localhost:$(PORT)  (reload the page)"

stop:
	@p="$(PID)"; if [ -n "$$p" ]; then kill $$p; \
	  n=0; while kill -0 $$p 2>/dev/null; do n=$$((n+1)); [ $$n -eq 50 ] && kill -9 $$p; sleep 0.1; done; echo stopped; fi

run: stop
	@sh live/run.sh

watch:
	@tail -F live/desk.log

log:
	@tail -f $(LOG)

status:
	@p="$(PID)"; if [ -n "$$p" ]; then echo "running, pid $$p"; else echo "not running"; fi

phone:
	@python3 phone/record.py > /dev/null & a=$$!; ngrok http 127.0.0.1:8771 --log=stdout > /dev/null & b=$$!; trap "kill $$a $$b" INT TERM EXIT; sleep 4; \
	echo "open on the phone: $$(curl -s localhost:4040/api/tunnels | grep -o 'https://[^"]*' | head -1)/#$$(cat data_phone/key.txt)"; wait

train:
	@uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy --with opencv-python-headless --with onnxruntime --with onnx \
	  --with onnxconverter-common --with mediapipe==0.10.21 python race/train/phone.py $(ARGS)
