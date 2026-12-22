/* qdos.c - QDOS calls through traps, no C library. */
#include "qdos.h"

uint16_t q_strlen(const char *s)
{
    uint16_t n = 0;
    while (s[n]) n++;
    return n;
}

static long trap2_name(long op, const char *name, long mode, long *channel)
{
    static char qn[66] __attribute__((aligned(2)));   /* QDOS string: length word + characters */
    uint16_t n = q_strlen(name), i;
    if (n > 64) n = 64;
    *(uint16_t *)qn = n;
    for (i = 0; i < n; i++) qn[2 + i] = name[i];

    register long d0 __asm__("d0") = op;
    register long d1 __asm__("d1") = -1;         /* this job */
    register long d3 __asm__("d3") = mode;
    register void *a0 __asm__("a0") = qn;
    __asm__ volatile ("trap #2"
                      : "+d"(d0), "+d"(d1), "+d"(d3), "+a"(a0)
                      :
                      : "d2", "a1", "a2", "a3", "memory", "cc");
    if (channel) *channel = (long)a0;
    return d0;
}

long q_open(const char *name, long mode, long *channel) { return trap2_name(1, name, mode, channel); }  /* IO.OPEN */
long q_delete(const char *name) { return trap2_name(4, name, 0, 0); }                                  /* IO.DELET */

long q_close(long channel)
{
    register long d0 __asm__("d0") = 2;          /* IO.CLOSE */
    register long a0 __asm__("a0") = channel;
    __asm__ volatile ("trap #2"
                      : "+d"(d0), "+a"(a0)
                      :
                      : "d1", "d2", "d3", "a1", "a2", "a3", "memory", "cc");
    return d0;
}

static long trap3_string(long op, long channel, const char *buf, long n, long *done)
{
    register long d0 __asm__("d0") = op;
    register long d1 __asm__("d1") = 0;
    register long d2 __asm__("d2") = n;
    register long d3 __asm__("d3") = -1;         /* infinite timeout */
    register long a0 __asm__("a0") = channel;
    register const char *a1 __asm__("a1") = buf;
    __asm__ volatile ("trap #3"
                      : "+d"(d0), "+d"(d1), "+d"(d2), "+d"(d3), "+a"(a0), "+a"(a1)
                      :
                      : "a2", "a3", "memory", "cc");
    if (done) *done = d1;
    return d0;
}

static long trap3_d1(long op, long channel, long v)
{
    register long d0 __asm__("d0") = op;
    register long d1 __asm__("d1") = v;
    register long d3 __asm__("d3") = -1;
    register long a0 __asm__("a0") = channel;
    __asm__ volatile ("trap #3"
                      : "+d"(d0), "+d"(d1), "+d"(d3), "+a"(a0)
                      :
                      : "d2", "a1", "a2", "a3", "memory", "cc");
    return d0;
}

long q_clear(long channel) { return trap3_d1(0x20, channel, 0); }      /* SD.CLEAR */
long q_paper(long channel, long c) { trap3_d1(0x28, channel, c); return trap3_d1(0x27, channel, c); } /* SD.SETST, SD.SETPA */
long q_ink(long channel, long c) { return trap3_d1(0x29, channel, c); }   /* SD.SETIN */

long q_write(long channel, const char *buf, uint16_t n)
{
    return trap3_string(7, channel, buf, n, 0);          /* IO.SSTRG */
}

long q_read(long channel, char *buf, uint16_t n, uint16_t *got)
{
    long f = 0, e = trap3_string(3, channel, buf, n, &f); /* IO.FSTRG */
    if (got) *got = (uint16_t)f;
    return e;
}

long q_load(long channel, void *dest, long n)
{
    return trap3_string(0x48, channel, dest, n, 0);       /* FS.LOAD */
}

uint32_t q_clock(void)
{
    register long d0 __asm__("d0") = 0x13;       /* MT.RCLCK */
    register long d1 __asm__("d1");
    __asm__ volatile ("trap #1"
                      : "+d"(d0), "=d"(d1)
                      :
                      : "d2", "d3", "a0", "a1", "a2", "a3", "memory", "cc");
    return (uint32_t)d1;
}

/* ---- 50 Hz counter ------------------------------------------------------ */
volatile uint32_t tic;
static uint32_t poll_link[2];            /* link + address of the routine */
extern void tic_routine(void);
__asm__(".text\n"
        "tic_routine:\n"
        "    addq.l  #1,tic\n"                   /* absolute address, relocated at startup */
        "    rts\n");

static void trap1_a0(long op, void *a)
{
    register long d0 __asm__("d0") = op;
    register void *a0 __asm__("a0") = a;
    __asm__ volatile ("trap #1"
                      : "+d"(d0), "+a"(a0)
                      :
                      : "d1", "d2", "d3", "a1", "a2", "a3", "memory", "cc");
}

void tic_start(void)
{
    tic = 0;
    poll_link[0] = 0;
    poll_link[1] = (uint32_t)tic_routine;
    trap1_a0(0x1C, poll_link);           /* MT.LPOLL */
}

void tic_stop(void)
{
    trap1_a0(0x1D, poll_link);           /* MT.RPOLL */
}

/* ---- interrupts and clock ----------------------------------------------- */
/* The 50 Hz interrupt of QDOS (keyboard, polled tasks, scheduler) takes ~13% of the CPU. TRAP #0 enters
   supervisor mode; writing SR goes back to user mode with the new mask. While masked, tic stands still. */
__asm__(".text\n"
        "        .globl  int_off, int_on\n"
        "int_off: trap   #0\n"
        "        move.w  #0x0700,%sr\n"
        "        rts\n"
        "int_on: trap    #0\n"
        "        move.w  #0,%sr\n"
        "        rts\n");

uint32_t rtc(void)                       /* seconds counter of the ZX8302: it runs with interrupts masked too */
{
    volatile uint32_t *const p = (volatile uint32_t *)0x18000UL;
    uint32_t a = *p, b;
    while ((b = *p) != a) a = b;         /* 4 byte reads: the counter may change in between */
    return a;
}

/* ---- text --------------------------------------------------------------- */
void q_print(long channel, const char *s)
{
    q_write(channel, s, q_strlen(s));
}

void q_number(long channel, long v)
{
    char b[12];
    int i = 11;
    unsigned long u = v < 0 ? -(unsigned long)v : (unsigned long)v;
    b[i] = 0;
    do { b[--i] = (char)('0' + u % 10); u /= 10; } while (u);
    if (v < 0) b[--i] = '-';
    q_print(channel, b + i);
}
