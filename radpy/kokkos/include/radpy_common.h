#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize Kokkos on one CUDA device.  Returns 0 on success.  The calls
   make the execution space instances of other devices from the streams that
   they receive. */
int radpy_init(int device_id);
void radpy_finalize(void);
/* The message of the last error on the calling thread. */
const char *radpy_last_error(void);
/* 1 when the library uses 64-bit floats for the work type of the transport
   kernel (the RADPY_IMC_WF64 build option), and 0 for 32-bit floats. */
int radpy_work_float_is_f64(void);

#ifdef __cplusplus
}
#endif
