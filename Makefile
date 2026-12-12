# ------------------------------------------------------------------
# Build CUDA-capability specific images, set up the host, smoke-test.
# Host paths come from .env (see .env.example); all have defaults.
# ------------------------------------------------------------------
IMG_NAME ?= comfy-skcfi
SMS       = sm80 sm86 sm89 sm90 sm120
LANE     ?= 0

.PHONY: help
help:
	@echo "Image:"
	@echo "  smXX       build $(IMG_NAME):smXX for one compute capability ($(SMS))"
	@echo "  all        build every image"
	@echo "  clean      remove the images this Makefile builds"
	@echo "  bump-dry   show which pinned custom nodes have moved upstream"
	@echo "  bump       bump every pinned node in snapshot.json to upstream HEAD"
	@echo "Host:"
	@echo "  dirs       create the bind-mounted host directories (before the first 'up')"
	@echo "  models     download model weights (scripts/fetch_models.sh; ARGS='--dry-run')"
	@echo "  up / down  docker compose up -d / down"
	@echo "Workflows (LANE=0|1, default 0):"
	@echo "  assets     download the third-party workflow inputs (also done on demand)"
	@echo "  validate   build every smoke workflow and check it against the live server"
	@echo "             (missing models / nodes), without running anything"
	@echo "  smoke      run every smoke workflow once (ARGS='--regen' to regenerate assets)"

# ------------------------------------------------------------------ image
.PHONY: all $(SMS)
all: $(SMS)

# sm86 -> 8.6, sm120 -> 12.0
$(SMS):
	@CC=$$(echo $@ | sed -E 's/^sm([0-9]+)([0-9])$$/\1.\2/') && \
	echo "==> Building $(IMG_NAME):$@ (CC=$${CC})" && \
	docker build --no-cache --build-arg COMPUTE_CAPABILITY=$${CC} -t $(IMG_NAME):$@ .

.PHONY: clean
clean:
	@for sm in $(SMS); do echo "    $(IMG_NAME):$$sm"; docker rmi $(IMG_NAME):$$sm 2>/dev/null || true; done

.PHONY: bump bump-dry
bump:
	@python3 scripts/bump_snapshot.py --snapshot snapshot.json
	@git diff --stat snapshot.json || true
	@echo "If the diff looks good, commit snapshot.json and rebuild."

bump-dry:
	@python3 scripts/bump_snapshot.py --dry-run --snapshot snapshot.json

# ------------------------------------------------------------------ host
.PHONY: dirs models up down
dirs:
	@scripts/setup_dirs.sh

models:
	@scripts/fetch_models.sh $(ARGS)

up: dirs
	docker compose up -d

down:
	docker compose down

# ------------------------------------------------------------------ workflows
.PHONY: assets validate smoke
assets:
	@python3 workflows/lib/fetch_assets.py

validate:
	@LANE=$(LANE) python3 workflows/smoke.py --validate $(ARGS)

smoke:
	@LANE=$(LANE) python3 workflows/smoke.py $(ARGS)
