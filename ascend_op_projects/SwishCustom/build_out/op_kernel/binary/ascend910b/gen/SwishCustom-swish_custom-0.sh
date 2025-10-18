#!/bin/bash
echo "[Ascend910B1] Generating SwishCustom_12efd4507a438c38c68988577ce6e038 ..."
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=1

while true; do
  case "$1" in
    --kernel-src=*)
      export BUILD_KERNEL_SRC=$(echo "$1" | cut -d"=" -f2-)
      shift
      ;;
    -*)
      shift
      ;;
    *)
      break
      ;;
  esac
done
res=$(opc $1 --main_func=swish_custom --input_param=/root/autodl-tmp/MultiKernelBench/ascend_op_projects/SwishCustom/build_out/op_kernel/binary/ascend910b/gen/SwishCustom_12efd4507a438c38c68988577ce6e038_param.json --soc_version=Ascend910B1                 --output=$2 --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic )

echo "${res}"

if ! test -f $2/SwishCustom_12efd4507a438c38c68988577ce6e038.json ; then
  echo "$2/SwishCustom_12efd4507a438c38c68988577ce6e038.json not generated!"
  exit 1
fi

if ! test -f $2/SwishCustom_12efd4507a438c38c68988577ce6e038.o ; then
  echo "$2/SwishCustom_12efd4507a438c38c68988577ce6e038.o not generated!"
  exit 1
fi
echo "[Ascend910B1] Generating SwishCustom_12efd4507a438c38c68988577ce6e038 Done"
