
#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 1; // tensor num for each queue
 
class KernelSelu {
public:
    __aicore__ inline KernelSelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(DTYPE_Z));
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
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();
        
        const float alpha = 1.673263f;
        const float scale = 1.050701f;
        
        // Compute condition: x >= 0
        AscendC::LocalTensor<uint8_t> cond = AscendC::LocalTensor<uint8_t>(this->tileLength);
        AscendC::Compare<uint8_t>(cond, xLocal, 0.0f, AscendC::CMPMODE::GE, this->tileLength);
        
        // Compute exp(x)
        AscendC::LocalTensor<DTYPE_X> exp_x = AscendC::LocalTensor<DTYPE_X>(this->tileLength);
        AscendC::Exp(exp_x, xLocal, this->tileLength);
        
        // Compute exp_x - 1
        AscendC::LocalTensor<DTYPE_X> exp_x_minus_1 = AscendC::LocalTensor<DTYPE_X>(this->tileLength);
        AscendC::Sub(exp_x_minus_1, exp_x, 1.0f, this->tileLength);
        
        // Compute neg_part = alpha * (exp_x - 1)
        AscendC::LocalTensor<DTYPE_X> neg_part = AscendC::LocalTensor<DTYPE_X>(this->tileLength);
        AscendC::Mul(neg_part, exp_x_minus_1, alpha, this->tileLength);
        
        // Select: if x >= 0, use x, else use neg_part
        AscendC::LocalTensor<DTYPE_X> selected = AscendC::LocalTensor<DTYPE_X>(this->tileLength);
        AscendC::Select<DTYPE_X>(selected, cond, xLocal, neg_part, this->tileLength);
        
        // Multiply by scale
        AscendC::Mul(zLocal, selected, scale, this->tileLength);
        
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
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void selu_custom(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelSelu op;
    op.Init(x, z, tiling_data.totalLength, tiling_data.tileNum);
    op.Process();
}
