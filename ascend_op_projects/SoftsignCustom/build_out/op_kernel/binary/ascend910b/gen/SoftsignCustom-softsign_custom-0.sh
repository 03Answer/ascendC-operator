#!/bin/bash
echo "[Ascend910B1] Generating SoftsignCustom_81e43de2edfee782fa4e8617686a54db ..."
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
res=$(opc $1 --main_func=softsign_custom --input_param=/root/autodl-tmp/MultiKernelBench/ascend_op_projects/SoftsignCustom/build_out/op_kernel/binary/ascend910b/gen/SoftsignCustom_81e43de2edfee782fa4e8617686a54db_param.json --soc_version=Ascend910B1                 --output=$2 --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic )

echo "${res}"

if ! test -f $2/SoftsignCustom_81e43de2edfee782fa4e8617686a54db.json ; then
  echo "$2/SoftsignCustom_81e43de2edfee782fa4e8617686a54db.json not generated!"
  exit 1
fi

if ! test -f $2/SoftsignCustom_81e43de2edfee782fa4e8617686a54db.o ; then
  echo "$2/SoftsignCustom_81e43de2edfee782fa4e8617686a54db.o not generated!"
  exit 1
fi
echo "[Ascend910B1] Generating SoftsignCustom_81e43de2edfee782fa4e8617686a54db Done"
