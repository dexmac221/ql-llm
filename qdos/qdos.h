/* qdos.h - the minimum of QDOS we need: channels, strings, clock, 50 Hz counter.
   Traps and registers from the QL Technical Guide; to be rechecked on the real QL (ROM JS/MG/Minerva). */
#ifndef QDOS_H
#define QDOS_H

#include <stdint.h>

#define QERR_NC  (-1L)   /* not complete */
#define QERR_NF  (-7L)   /* not found */

/* open modes for IO.OPEN (d3) */
#define QOPEN_OLD        0
#define QOPEN_SHARED     1
#define QOPEN_NEW        2
#define QOPEN_OVERWRITE  3

long q_open(const char *name, long mode, long *channel);   /* C name, converted to a QDOS string */
long q_close(long channel);
long q_delete(const char *name);                          /* IO.DELET */
long q_write(long channel, const char *buf, uint16_t n);  /* IO.SSTRG, infinite timeout */
long q_read(long channel, char *buf, uint16_t n, uint16_t *got); /* IO.FSTRG */
long q_load(long channel, void *dest, long n);            /* FS.LOAD: the whole file in one go */
uint32_t q_clock(void);                                   /* MT.RCLCK, seconds */
long q_clear(long channel);                               /* SD.CLEAR */
long q_paper(long channel, long colour);                  /* SD.SETPA + SD.SETST */
long q_ink(long channel, long colour);                    /* SD.SETIN */

/* frame counter: a routine in the polled task list (50 Hz PAL) */
void tic_start(void);
void tic_stop(void);
extern volatile uint32_t tic;

/* 50 Hz interrupt on/off, and a clock that does not need it */
void int_off(void);
void int_on(void);
uint32_t rtc(void);

/* startup (crt0.S) */
extern uint32_t program_base;     /* load address (the one from RESPR) */
extern long param_d1;             /* CALL a,k -> k */
extern const uint8_t typed[];     /* length word + text, written by the boot file */

/* text */
void q_print(long channel, const char *s);
void q_number(long channel, long v);           /* signed decimal */
uint16_t q_strlen(const char *s);

#endif
