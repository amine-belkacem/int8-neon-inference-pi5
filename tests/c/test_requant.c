/* Same hand-worked cases as tests/python/test_quant.py, on the C side. */

#include "tq/requant.h"
#include "tq_check.h"

#define M_HALF 1073741824 /* 0.5  = 2^30 / 2^31 */
#define M_075 1610612736  /* 0.75 * 2^31 */

int main(void)
{
    /* floor(v / 2^s) for negatives, the part C leaves implementation-defined:
     * -1/2 = -0.5 -> -1 ; -2/2 = -1 ; -3/2 = -1.5 -> -2 ; -5/4 = -1.25 -> -2 */
    TQ_CHECK_EQ_INT("floor_shift(-1,1)", tq_floor_shift(-1, 1), -1);
    TQ_CHECK_EQ_INT("floor_shift(-2,1)", tq_floor_shift(-2, 1), -1);
    TQ_CHECK_EQ_INT("floor_shift(-3,1)", tq_floor_shift(-3, 1), -2);
    TQ_CHECK_EQ_INT("floor_shift(-5,2)", tq_floor_shift(-5, 2), -2);
    TQ_CHECK_EQ_INT("floor_shift(5,2)", tq_floor_shift(5, 2), 1);

    /* M = 0.5 (m0 = 2^30, shift 31): 3 * 0.5 = 1.5 -> 2 ; -3 * 0.5 = -1.5 -> -1 (ties up) */
    TQ_CHECK_EQ_INT("rq(3, 0.5)", tq_requant(3, M_HALF, 31), 2);
    TQ_CHECK_EQ_INT("rq(-3, 0.5)", tq_requant(-3, M_HALF, 31), -1);
    /* M = 0.25 (m0 = 2^30, shift 32): 5 * 0.25 = 1.25 -> 1 ; -5 * 0.25 = -1.25 -> -1 */
    TQ_CHECK_EQ_INT("rq(5, 0.25)", tq_requant(5, M_HALF, 32), 1);
    TQ_CHECK_EQ_INT("rq(-5, 0.25)", tq_requant(-5, M_HALF, 32), -1);
    /* M = 0.75: 100 * 0.75 = 75 exactly */
    TQ_CHECK_EQ_INT("rq(100, 0.75)", tq_requant(100, M_075, 31), 75);
    /* Largest |x| allowed: (2^31 - 1) * 0.5 = 1073741823.5 -> 1073741824, no overflow in int64 */
    TQ_CHECK_EQ_INT("rq(INT32_MAX, 0.5)", tq_requant(INT32_MAX, M_HALF, 31), 1073741824);
    TQ_CHECK_EQ_INT("rq(INT32_MIN, 0.5)", tq_requant(INT32_MIN, M_HALF, 31), -1073741824);

    TQ_CHECK_EQ_INT("sat8(-500)", tq_sat8(-500), -128);
    TQ_CHECK_EQ_INT("sat8(128)", tq_sat8(128), 127);
    TQ_CHECK_EQ_INT("sat8(-128)", tq_sat8(-128), -128);
    TQ_CHECK_EQ_INT("sat8(5)", tq_sat8(5), 5);

    return tq_check_report("test_requant");
}
