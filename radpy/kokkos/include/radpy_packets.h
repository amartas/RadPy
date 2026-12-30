#pragma once
#include <stdint.h>

/* The structures and the codes that the packet kernels share. */

#ifdef __cplusplus
extern "C" {
#endif

/* One row for each packet. */
typedef struct {
    double  *X;             /* (N, 3) position in the lab frame */
    double  *D;             /* (N, 3) unit direction in the lab frame */
    float   *nu;            /* (N,) frequency in the lab frame */
    double  *E;             /* (N,) energy in the lab frame */
    int32_t *idx;           /* (N,) cell.  It is -1 after a border absorbed the packet, and -2
                               after the escape */
    float   *tau_remaining; /* (N,) optical depth to the next interaction */
    float   *t_remaining;   /* (N,) time that remains in the step */
    float   *t_escape;      /* (N,) observer time of the escape, NaN before the escape */
    int8_t  *gamma;         /* (N,) 1 for a gamma-ray packet */
    int32_t *resonance_line; /* (N,) line of the resonance that the packet crossed last, or
                                that emitted the packet.  -1 for none.  NULL for packets
                                without this field (a kernel without line resonances) */
    int8_t  *diffusion_pending; /* (N,) 1 for a packet that entered a region of the mesh
                                   that a different method moves, and that waits for the
                                   operator of that region.  NULL for packets without this
                                   field */
} TransportPackets;

/* Work memory of the compaction, which the caller supplies. */
typedef struct {
    int64_t *new_position; /* (capacity) */
    int8_t  *is_live;      /* (capacity) */
    void    *field_copy;   /* (capacity * 24 bytes) */
    int64_t capacity;
} TransportScratch;

/* Conditions of a border face. */
enum {
    TRANSPORT_BORDER_OPEN = 0,    /* the packet escapes */
    TRANSPORT_BORDER_ABSORB = 1,  /* the border removes the packet */
    TRANSPORT_BORDER_REFLECT = 2, /* the border mirrors the direction */
    TRANSPORT_BORDER_NONE = 3     /* the face is not a border of the mesh.  A point or an
                                     axis: the packet continues.  An azimuth face: the
                                     azimuth cells are a full circle, and the last azimuth
                                     cell is the neighbor of the first */
};

/* Largest number of faces that can be a border of the mesh.  The face numbers of the
   spherical meshes are:
   - 0: inner sphere
   - 1: outer sphere
   - 2: cone at the smaller polar angle
   - 3: cone at the larger polar angle
   - 4: half-plane at the smaller azimuth
   - 5: half-plane at the larger azimuth
   The border faces of a Voronoi mesh are the walls of its box:
   - 0 and 1: walls at the smaller and the larger x
   - 2 and 3: walls at the smaller and the larger y
   - 4 and 5: walls at the smaller and the larger z */
#define TRANSPORT_N_FACES 6

#ifdef __cplusplus
}
#endif
