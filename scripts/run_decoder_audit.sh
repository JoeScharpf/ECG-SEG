#!/usr/bin/env bash
# Decoder-gain audit: supervised LUDB 1/16 seed-0 diagnostics.
# Variants:
#   noskip       - U-Net upsample schedule without skip features
#   fcn_wide     - deepest-only FCN with head params approx U-Net head
#   deep_fcn     - no-skip U-Net depth at coarse T (~79), single final upsample
#   highres_fcn  - same depth after one upsample to T=625 (no-skip final length)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

GPUS="0"
VARIANT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        --variant)
            VARIANT="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash scripts/run_decoder_audit.sh --variant {noskip|fcn_wide|deep_fcn|highres_fcn} [--gpus 0]"
            echo ""
            echo "Supervised decoder-gain audit on LUDB 1/16 (seed 0)."
            echo "  noskip       - U-Net upsample schedule without skip features"
            echo "  fcn_wide     - deepest-only FCN with head params approx U-Net head"
            echo "  deep_fcn     - DoubleConv depth at T~79, then final upsample"
            echo "  highres_fcn  - one upsample to T=625, then DoubleConv depth"
            echo ""
            echo "See docs/DECODER_GAIN_AUDIT.md"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

if [[ -z "$VARIANT" ]]; then
    echo "Missing --variant {noskip|fcn_wide|deep_fcn|highres_fcn}"
    exit 1
fi

case "$VARIANT" in
    noskip)
        CONFIG_STEM="scratch_unet_noskip"
        ;;
    fcn_wide)
        CONFIG_STEM="scratch_fcn_wide"
        ;;
    deep_fcn)
        CONFIG_STEM="scratch_fcn_deep"
        ;;
    highres_fcn)
        CONFIG_STEM="scratch_fcn_highres_deep"
        ;;
    *)
        echo "Invalid --variant: $VARIANT (expected noskip|fcn_wide|deep_fcn|highres_fcn)"
        exit 1
        ;;
esac

BASE_CONFIG="../configs/base/resnet18/${CONFIG_STEM}.yaml"
BENCH_CONFIG="../configs/bench/ludb/1over16.yaml"
OUTPUT_DIR="$REPO_ROOT/baseline/exps/resnet18/${CONFIG_STEM}"
RUN_DIR="baseline/exps/resnet18/${CONFIG_STEM}/ludb/1over16"
RESULTS_DIR="baseline/results/resnet18_${CONFIG_STEM}_ludb_1over16"

echo "=== Decoder gain audit: ${VARIANT} ==="
echo "Repo root:    $REPO_ROOT"
echo "Config stem:  $CONFIG_STEM"
echo "GPU(s):       $GPUS"
echo "Run dir:      $RUN_DIR/"
echo "Results:      $RESULTS_DIR/"
echo ""

if [[ ! -f "semi-seg-ecg/configs/base/resnet18/${CONFIG_STEM}.yaml" ]]; then
    echo "Missing base config: semi-seg-ecg/configs/base/resnet18/${CONFIG_STEM}.yaml"
    exit 1
fi

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]] || [[ "$CONDA_DEFAULT_ENV" != "semi_seg_ecg" ]]; then
    echo "Warning: conda env 'semi_seg_ecg' is not active."
    echo "Run: conda activate semi_seg_ecg"
fi

mkdir -p "$REPO_ROOT/baseline/exps"
cd semi-seg-ecg

echo "--- Step 1/3: Train ---"
bash scripts/train.sh \
    -f "$BASE_CONFIG" \
    -o "$BENCH_CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --gpus "$GPUS"

echo ""
echo "--- Step 2/3: Test (best MeanIoU checkpoint) ---"
bash scripts/test.sh \
    -f "$BASE_CONFIG" \
    -o "$BENCH_CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --gpu "$GPUS"

cd "$REPO_ROOT"

echo ""
echo "--- Step 3/3: Plot + publish ---"
python baseline/plot_results.py --run-dir "$RUN_DIR" --publish

echo ""
echo "Decoder audit run complete (${VARIANT})."
echo "Full artifacts: $RUN_DIR/"
echo "Summary:        $RESULTS_DIR/"
