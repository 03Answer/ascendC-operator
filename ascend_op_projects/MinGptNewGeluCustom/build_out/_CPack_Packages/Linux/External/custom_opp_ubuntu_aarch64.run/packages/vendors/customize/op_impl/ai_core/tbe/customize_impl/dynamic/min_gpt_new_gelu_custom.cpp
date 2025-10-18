
#include "kernel_operator.h"
#include <cmath>

typedef float DTYPE_X;
typedef float DTYPE_Z;

constexpr int32_t BUFFER_NUM = 2; // tensor num for each queue
 
class KernelGelu {
public:
    __aicore__ inline KernelGelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
        pipe.InitBuffer(tempQueue1, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue2, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue3, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue4, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue5, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue6, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue7, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(tempQueue8, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        
        // x^2
        AscendC::LocalTensor<DTYPE_X> x2 = tempQueue1.AllocTensor<DTYPE_X>();
        AscendC::Mul(x2, xLocal, xLocal, this->tileLength);
        tempQueue1.EnQue(x2);
        
        // x^3
        AscendC::LocalTensor<DTYPE_X> x3 = tempQueue2.AllocTensor<DTYPE_X>();
        AscendC::Mul(x3, tempQueue1.DeQue<DTYPE_X>(), xLocal, this->tileLength);
        tempQueue2.EnQue(x3);
        
        // 0.044715 * x^3
        AscendC::LocalTensor<DTYPE_X> coeff_x3 = tempQueue3.AllocTensor<DTYPE_X>();
        AscendC::Muls(coeff_x3, tempQueue2.DeQue<DTYPE_X>(), 0.044715f, this->tileLength);
        tempQueue3.EnQue(coeff_x3);
        
        // x + 0.044715 * x^3
        AscendC::LocalTensor<DTYPE_X> inner = tempQueue4.AllocTensor<DTYPE_X>();
        AscendC::Add(inner, xLocal, tempQueue3.DeQue<DTYPE_X>(), this->tileLength);
        tempQueue4.EnQue(inner);
        
        // sqrt(2 / pi) * (x + 0.044715 * x^3)
        const float M_PI = 3.141592653589793f;
        float sqrt_2_pi = sqrt(2.0f / M_PI);
        AscendC::LocalTensor<DTYPE_X> scaled_inner = tempQueue5.AllocTensor<DTYPE_X>();
        AscendC::Muls(scaled_inner, tempQueue4.DeQue<DTYPE_X>(), sqrt_2_pi, this->tileLength);
        tempQueue5.EnQue(scaled_inner);
        
        // tanh
        AscendC::LocalTensor<DTYPE_X> tanh_val = tempQueue6.AllocTensor<DTYPE_X>();
        AscendC::Tanh(tanh_val, tempQueue5.DeQue<DTYPE_X>(), this->tileLength);
        tempQueue6.EnQue(tanh_val);
        
        // 1 + tanh
        AscendC::LocalTensor<DTYPE_X> one_plus_tanh = tempQueue7.AllocTensor<DTYPE_X>();
        AscendC::Adds(one_plus_tanh, tempQueue6.DeQue<DTYPE_X>(), 1.0f, this->tileLength);
        tempQueue7.EnQue(one_plus_tanh);
        
        // 0.5 * x
        AscendC::LocalTensor<DTYPE_X> half_x = tempQueue8.AllocTensor<DTYPE_X>();
        AscendC::Muls(half_x, xLocal, 0.5f, this->tileLength);
        tempQueue8.EnQue(half_x);
        
        // 0.5 * x * (1 + tanh)
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        AscendC::Mul(zLocal, tempQueue8.DeQue<DTYPE_X>(), tempQueue7.DeQue<DTYPE_X>(), this->tileLength);
        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        
        inQueueX.FreeTensor(xLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> tempQueue1, tempQueue2, tempQueue3, tempQueue4, tempQueue5, tempQueue6, tempQueue7, tempQueue8;
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void min_gpt_new_gelu_custom(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelGelu op;
    op.Init(x, z, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}
