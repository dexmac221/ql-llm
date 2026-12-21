/* hello.c - test of the tool chain: m68k gcc -> relocatable binary -> LBYTES/CALL on the QL.
   Prints to a window, times a loop with the 50 Hz counter,
   exercises the 32-bit arithmetic of libmini.S and also writes everything to a file. */
#include "qdos.h"

static const char *const words[] = { "Hello", " from the", " 68008", "\n" };   /* pointers: relocations */

static int16_t vec[256];

static long test(long channel)
{
    long e = 0;
    int i;
    for (i = 0; i < 4; i++) q_print(channel, words[i]);

    /* arithmetic: known values, compared with the PC */
    long a = 123456789L, b = -9876L;
    q_print(channel, "mul ");   q_number(channel, a * b);         /* truncated to 32 bits */
    q_print(channel, " div ");  q_number(channel, a / b);
    q_print(channel, " mod ");  q_number(channel, a % b);
    q_print(channel, " udiv "); q_number(channel, (long)(4000000000UL / 3000000000UL));
    q_print(channel, "\n");

    /* 1000 passes of int16 additions over 256 elements = 256,000 additions */
    for (i = 0; i < 256; i++) vec[i] = (int16_t)(i * 37 - 4000);
    uint32_t t0 = tic;
    int16_t s = 0;
    int k;
    for (k = 0; k < 1000; k++)
        for (i = 0; i < 256; i++) s += vec[i];
    uint32_t t1 = tic;
    q_print(channel, "sum ");     q_number(channel, s);
    q_print(channel, " in ");     q_number(channel, (long)(t1 - t0));
    q_print(channel, " frames\n");
    return e;
}

int main(void)
{
    long con, fil, e;
    e = q_open("con_448x120a32x16", QOPEN_OLD, &con);
    if (e) return (int)e;
    tic_start();
    test(con);
    if (q_open("win1_hello_txt", QOPEN_OVERWRITE, &fil) == 0) {
        test(fil);
        q_close(fil);
    }
    tic_stop();
    return 0;
}
