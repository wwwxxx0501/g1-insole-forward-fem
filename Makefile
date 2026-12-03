# Run from the checkout root with the project's Python environment activated.
PYTHON ?= python
VARIANT ?= 5-615
B_DIR := deploy/mujoco_insole/path_b_gpu
ASSETS ?= $(B_DIR)/assets

.PHONY: help build-plugin build-b assets check-b
help:
	@echo "build-plugin  Build the original three-path MuJoCo plugin"
	@echo "build-b       Build a coupled FEM configuration (VARIANT=5-615 by default)"
	@echo "assets        Fetch and verify the pinned G1 model and walking policy"
	@echo "check-b       Run a 21-step bilateral landing and both numerical checks"
build-plugin:
	"$(PYTHON)" deploy/mujoco_insole/build.py
build-b:
	"$(PYTHON)" "$(B_DIR)/tools/build.py" "$(VARIANT)"
assets:
	"$(PYTHON)" "$(B_DIR)/tools/fetch_assets.py" --assets "$(ASSETS)"
check-b:
	@set -eu; \
	mkdir -p runs; \
	folder=$$(mktemp -d "runs/landing-$(VARIANT)-XXXXXX"); \
	echo "Run directory: $$folder/result"; \
	"$(PYTHON)" "$(B_DIR)/tools/run.py" "$(VARIANT)" --assets "$(ASSETS)" --steps 21 --out "$$folder/result"; \
	"$(PYTHON)" "$(B_DIR)/tools/check.py" "$$folder/result"; \
	"$(PYTHON)" "$(B_DIR)/tools/check_hall.py" "$$folder/result"
