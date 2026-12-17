/* UART payload codec for little-endian STM32, IEEE754 binary32. No CAN driver. */
#ifndef PBVS_CBOARD_H
#define PBVS_CBOARD_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef ARM_N
#define ARM_N 6
#endif
#if ARM_N < 6 || ARM_N > 8
#error ARM_N must match arm.json
#endif
#define FRAME_BYTES (8+4*ARM_N)
enum { ARM_READ=1, ARM_FEEDBACK=2, ARM_TARGET=3, ARM_HOLD=4 };
typedef struct { uint16_t seq; uint32_t ms; uint8_t pending; } ArmRequest;
static inline uint16_t arm_crc(const uint8_t *p, unsigned len) {
    uint16_t c=0xffff;
    while (len--) {
        c ^= (uint16_t)*p++ << 8;
        for (int i=0;i<8;i++) c=(uint16_t)((c<<1)^((c&0x8000)?0x1021:0));
    }
    return c;
}
static inline void arm_reply(uint8_t *out, uint16_t seq, const float *measured) {
    out[0]=0xa5; out[1]=0x5a; out[2]=ARM_FEEDBACK; out[3]=ARM_N;
    memcpy(out+4,&seq,2);
    memcpy(out+6,measured,4*ARM_N);
    uint16_t crc=arm_crc(out,FRAME_BYTES-2);
    memcpy(out+FRAME_BYTES-2,&crc,2);
}
/* Call only with one complete frame. Return 0 on fault. Only ARM_TARGET
   authorizes reading goal. Validate against motor limits before applying. */
static inline int arm_rx(ArmRequest *r, const uint8_t *in, uint32_t now,
                         float *goal) {
    uint16_t crc,seq;
    memcpy(&crc,in+FRAME_BYTES-2,2);
    memcpy(&seq,in+4,2);
    uint8_t pending=r->pending;
    r->pending=0;
    if (in[0]!=0xa5 || in[1]!=0x5a || in[3]!=ARM_N ||
        crc!=arm_crc(in,FRAME_BYTES-2)) return 0;
    if (in[2]==ARM_HOLD) return ARM_HOLD;
    if (in[2]==ARM_READ) {
        r->seq=seq; r->ms=now; r->pending=1;
        return ARM_READ;
    }
    if (in[2]!=ARM_TARGET || !pending || seq!=r->seq || now-r->ms>50) return 0;
    memcpy(goal,in+6,4*ARM_N);
    for(int i=0;i<ARM_N;i++) if(!isfinite(goal[i])) return 0;
    return ARM_TARGET;
}
#endif
