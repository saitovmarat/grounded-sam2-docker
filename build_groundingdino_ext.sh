set -e

cd models/grounding_dino

rm -f groundingdino/_C*.so
rm -rf build/

TORCH_CUDA_ARCH_LIST="7.5" python setup.py build_ext --inplace

cd ../..