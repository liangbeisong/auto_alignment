#include "../firmware/cboard.h"
#include <stdio.h>
int main(void) {
    ArmRequest req={0};
    uint8_t data[FRAME_BYTES];
    float q[ARM_N];
    if(fread(data,1,FRAME_BYTES,stdin)!=FRAME_BYTES || arm_rx(&req,data,0,q)!=ARM_READ) return 1;
    if(fread(data,1,FRAME_BYTES,stdin)!=FRAME_BYTES || arm_rx(&req,data,10,q)!=ARM_TARGET) return 2;
    if(arm_rx(&req,data,11,q)!=0) return 3;
    arm_reply(data,req.seq,q);
    return fwrite(data,1,FRAME_BYTES,stdout)==FRAME_BYTES ? 0 : 4;
}
