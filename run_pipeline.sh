#!/usr/bin/env bash
# SO-101 pick-and-place with imitation learning (ACT) - full pipeline
#
#   expert -> record -> check -> train -> eval -> robust
#   (slide 5)  (slide 5)         (slide 6)  (slides 7-10)  (slide 11)
#
# Usage:   ./run_pipeline.sh <stage> [stage ...]
# Stages:  env      check the setup and the camera render
#          expert   run the scripted expert (the teacher)
#          record   record expert demos into a LeRobot dataset
#          check    inspect the recorded dataset
#          train    train the ACT model
#          eval     test the trained model on random object positions
#          robust   image tests: brightness, noise, 5 px shift
#          all      env, expert, record, check, train, eval
#
# Settings are environment variables. Examples:
#   DEMOS=50  DATASET=so101_pickplace_50  ./run_pipeline.sh record
#   DATASET=so101_pickplace_50 MODEL=act_run1 STEPS=200 ./run_pipeline.sh train
#   MODEL=act_run1 TRIALS=20 SEED=4000 ./run_pipeline.sh eval
#   MODE=shapes DEMOS=600 DATASET=so101_mixed_600 ./run_pipeline.sh record
#   DRY_RUN=1 ./run_pipeline.sh all        (prints the commands, runs nothing)

set -euo pipefail

# ---------- settings ----------
REPO="${REPO:-$HOME/projects/so101-pick-place-sim/SO101}"  # scripts + scene files
DATA_DIR="$HOME/projects/digital_twin/datasets"            # fixed inside the scripts
MODEL_DIR="$HOME/projects/digital_twin/models"             # fixed inside the scripts

MODE="${MODE:-cube}"                  # cube = one object, shapes = 4 shapes, one model
DATASET="${DATASET:-so101_pickplace_50}"
MODEL="${MODEL:-act_run1}"
DEMOS="${DEMOS:-50}"                  # slide 5: 50, 150 or 600
RAND="${RAND:--}"                     # object start range in metres (0.02 = +-2 cm)
[ "$RAND" = "-" ] && RAND=0.02
DEMO_SEED="${DEMO_SEED:-123}"         # recording seed
TRIALS="${TRIALS:-20}"                # slide 13: 20 trials per test
SEED="${SEED:-4000}"                  # test seed (must not be 123 or 0)

STEPS="${STEPS:-80000}"               # slide 6
BATCH="${BATCH:-8}"
LR="${LR:-1e-5}"
CHUNK="${CHUNK:-100}"                 # slide 7: 1, 10 or 100
WORKERS="${NUM_WORKERS:-2}"           # low on purpose, for an 8 GB PC
DEVICE="${DEVICE:-auto}"              # auto = cuda if available, else cpu

export MUJOCO_GL="${MUJOCO_GL:-egl}"  # if rendering fails: MUJOCO_GL=osmesa
SHAPES="cube sphere cylinder block"
[ "$MODE" = "shapes" ] && export MIXED=1   # makes expert.py load scene_shapes.xml

# ---------- helpers ----------
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
say() { printf '\n=== %s ===\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

preflight() {
  [ -d "$REPO" ] || die "Repo folder not found: $REPO (clone so101-pick-place-sim first)"
  [ -f "$REPO/scene_pickplace.xml" ] || die "scene_pickplace.xml missing in $REPO"
  [ -n "${DRY_RUN:-}" ] && return 0
  [ "${CONDA_DEFAULT_ENV:-}" = "lerobot" ] || die "Run: conda activate lerobot"
  mkdir -p "$DATA_DIR" "$MODEL_DIR"
}

# ---------- stages ----------
stage_env() {
  say "Check setup"
  cd "$REPO"
  run python - <<'PY'
import mujoco, torch, lerobot
m = mujoco.MjModel.from_xml_path("scene_pickplace.xml")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 240, 320)
r.update_scene(d, camera="top")
print("scene ok | bodies:", m.nbody, "| camera image:", r.render().shape)
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
PY
}

stage_expert() {   # slide 5: the scripted expert must succeed before we record
  say "Scripted expert ($TRIALS trials, +-$(python3 -c "print(float('$RAND')*100)") cm)"
  cd "$REPO"
  if [ "$MODE" = "shapes" ]; then
    for s in $SHAPES; do
      echo "--- $s"; run env SHAPE="$s" RAND="$RAND" python expert_closing.py "$TRIALS" "$SEED"
    done
  else
    run env RAND="$RAND" python expert_closing.py "$TRIALS" "$SEED"
  fi
}

stage_record() {   # slide 5: image + joint positions + actions at 25 fps
  say "Record $DEMOS demos -> $DATA_DIR/$DATASET"
  [ -z "${DRY_RUN:-}" ] && [ -e "$DATA_DIR/$DATASET" ] && die "Dataset exists: choose another DATASET name"
  cd "$REPO"
  local script=record_demos.py; [ "$MODE" = "shapes" ] && script=record_mixed.py
  run env RAND="$RAND" DEMO_SEED="$DEMO_SEED" python "$script" "$DEMOS" "$DATASET"
}

stage_check() {
  say "Inspect dataset $DATASET"
  mkdir -p "$HOME/projects/digital_twin/checks"; cd "$HOME/projects/digital_twin/checks"
  run python "$REPO/check_dataset.py" "$DATASET"      # saves 3 check_frame_*.png here
}

stage_train() {    # slide 6: ACT, chunk 100, 80,000 steps, batch 8, lr 1e-5
  say "Train ACT: $DATASET -> $MODEL ($STEPS steps)"
  local dev="$DEVICE"
  if [ "$dev" = "auto" ]; then
    if [ -n "${DRY_RUN:-}" ]; then dev=cuda
    else dev=$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"); fi
  fi
  if [ "$dev" = "cpu" ] && [ "$STEPS" -gt 2000 ] && [ -z "${ALLOW_CPU_LONG:-}" ]; then
    die "No GPU found. $STEPS steps on CPU takes days. Train on Colab (T4) instead, or test with STEPS=200. To force: ALLOW_CPU_LONG=1"
  fi
  [ -z "${DRY_RUN:-}" ] && [ -e "$MODEL_DIR/$MODEL" ] && die "Model folder exists: choose another MODEL name"
  run lerobot-train \
    --dataset.repo_id="local/$DATASET" \
    --dataset.root="$DATA_DIR/$DATASET" \
    --policy.type=act \
    --policy.device="$dev" \
    --policy.push_to_hub=false \
    --policy.chunk_size="$CHUNK" \
    --policy.n_action_steps="$CHUNK" \
    --policy.optimizer_lr="$LR" \
    --batch_size="$BATCH" \
    --steps="$STEPS" \
    --num_workers="$WORKERS" \
    --job_name="$MODEL" \
    --output_dir="$MODEL_DIR/$MODEL"
  # eval_policy.py looks for models/<name>/pretrained_model
  run ln -s checkpoints/last/pretrained_model "$MODEL_DIR/$MODEL/pretrained_model"
}

eval_once() {      # args: label, then extra env settings
  local label="$1"; shift
  echo "--- $label"
  run env RAND="$RAND" "$@" python eval_policy.py "$MODEL" "$TRIALS" "$SEED"
}

stage_eval() {     # slides 7-10: new random positions, success = in box, low, 1 s
  say "Evaluate $MODEL ($TRIALS trials, seed $SEED, +-$(python3 -c "print(float('$RAND')*100)") cm)"
  [ -z "${DRY_RUN:-}" ] && [ ! -d "$MODEL_DIR/$MODEL/pretrained_model" ] && die "No model at $MODEL_DIR/$MODEL/pretrained_model"
  cd "$REPO"
  if [ "$MODE" = "shapes" ]; then
    for s in $SHAPES; do eval_once "$s" SHAPE="$s"; done
  else
    eval_once "cube"
  fi
}

stage_robust() {   # slide 11: brightness, noise, shifted image
  say "Robustness tests on $MODEL"
  cd "$REPO"
  for mod in none bright:0.7 bright:1.3 noise:0.03 shift:5; do
    if [ "$mod" = "none" ]; then eval_once "normal"; else eval_once "$mod" IMGMOD="$mod"; fi
  done
}

# ---------- main ----------
[ $# -ge 1 ] || { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
preflight
for st in "$@"; do
  case "$st" in
    env|expert|record|check|train|eval|robust) "stage_$st" ;;
    all) stage_env; stage_expert; stage_record; stage_check; stage_train; stage_eval ;;
    *) die "Unknown stage: $st" ;;
  esac
done
say "done"
