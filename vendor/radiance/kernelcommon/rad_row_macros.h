/* rad_row_macros.h -- shared host row-table and constraint macro DSL for libr4d, libhalo, libr3d,
 * and libgeneric. Pure host C++ (zero GPU device code).
 */
#ifndef RAD_ROW_MACROS_H
#define RAD_ROW_MACROS_H

#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ROW(a)   (a), NELEM(a)
#define NOTUNE   nullptr, 0, nullptr

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* Required by every kernel that touches a peer's memory: the collectives write the other ranks'
 * scratch and flags directly. The engine measures this at launch (rad_types.h, device.p2p). */
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)

#define ROW_DEV(name, op, fam, comp, shp, dt, prio, cons, ...)                                     \
    { (name), (op), (fam), (comp), (shp), (dt), RAD_DOMAIN_DEVICE, (prio), ROW(cons), __VA_ARGS__ }
#define ROW_DEV_NOTUNE(name, op, fam, comp, shp, dt, prio, cons, ...)                              \
    ROW_DEV(name, op, fam, comp, shp, dt, prio, cons, NOTUNE, nullptr, nullptr, __VA_ARGS__)

#endif  /* RAD_ROW_MACROS_H */
