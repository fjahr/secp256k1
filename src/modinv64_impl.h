/***********************************************************************
 * Copyright (c) 2020 Peter Dettman                                    *
 * Distributed under the MIT software license, see the accompanying    *
 * file COPYING or https://www.opensource.org/licenses/mit-license.php.*
 **********************************************************************/

#ifndef SECP256K1_MODINV64_IMPL_H
#define SECP256K1_MODINV64_IMPL_H

#include "int128.h"
#include "modinv64.h"

/* This file implements modular inversion and the Jacobi symbol.
 *
 * The variable-time functions are based on the paper "Fast constant-time gcd computation and
 * modular inversion" by Daniel J. Bernstein and Bo-Yin Yang. For an explanation of the algorithm,
 * see doc/safegcd_implementation.md. This file contains an implementation for N=62, using 62-bit
 * signed limbs represented as int64_t.
 *
 * The constant-time modular inverse is based on the paper "Optimized Binary GCD for Modular
 * Inversion" by Thomas Pornin. For an explanation of the algorithm, see
 * doc/bingcd_implementation.md.
 */

/* Data type for transition matrices (see section 3 of explanation).
 *
 * t = [ u  v ]
 *     [ q  r ]
 */
typedef struct {
    int64_t u, v, q, r;
} secp256k1_modinv64_trans2x2;

#ifdef VERIFY
/* Helper function to compute the absolute value of an int64_t.
 * (we don't use abs/labs/llabs as it depends on the int sizes). */
static int64_t secp256k1_modinv64_abs(int64_t v) {
    VERIFY_CHECK(v > INT64_MIN);
    if (v < 0) return -v;
    return v;
}

static const secp256k1_modinv64_signed62 SECP256K1_SIGNED62_ONE = {{1}};

/* Compute a*factor and put it in r. All but the top limb in r will be in range [0,2^62). */
static void secp256k1_modinv64_mul_62(secp256k1_modinv64_signed62 *r, const secp256k1_modinv64_signed62 *a, int alen, int64_t factor) {
    const uint64_t M62 = UINT64_MAX >> 2;
    secp256k1_int128 c, d;
    int i;
    secp256k1_i128_from_i64(&c, 0);
    for (i = 0; i < 4; ++i) {
        if (i < alen) secp256k1_i128_accum_mul(&c, a->v[i], factor);
        r->v[i] = secp256k1_i128_to_u64(&c) & M62; secp256k1_i128_rshift(&c, 62);
    }
    if (4 < alen) secp256k1_i128_accum_mul(&c, a->v[4], factor);
    secp256k1_i128_from_i64(&d, secp256k1_i128_to_i64(&c));
    VERIFY_CHECK(secp256k1_i128_eq_var(&c, &d));
    r->v[4] = secp256k1_i128_to_i64(&c);
}

/* Return -1 for a<b*factor, 0 for a==b*factor, 1 for a>b*factor. A has alen limbs; b has 5. */
static int secp256k1_modinv64_mul_cmp_62(const secp256k1_modinv64_signed62 *a, int alen, const secp256k1_modinv64_signed62 *b, int64_t factor) {
    int i;
    secp256k1_modinv64_signed62 am, bm;
    secp256k1_modinv64_mul_62(&am, a, alen, 1); /* Normalize all but the top limb of a. */
    secp256k1_modinv64_mul_62(&bm, b, 5, factor);
    for (i = 0; i < 4; ++i) {
        /* Verify that all but the top limb of a and b are normalized. */
        VERIFY_CHECK(am.v[i] >> 62 == 0);
        VERIFY_CHECK(bm.v[i] >> 62 == 0);
    }
    for (i = 4; i >= 0; --i) {
        if (am.v[i] < bm.v[i]) return -1;
        if (am.v[i] > bm.v[i]) return 1;
    }
    return 0;
}

/* Check if the determinant of t is equal to 1 << n. If abs, check if |det t| == 1 << n. */
static int secp256k1_modinv64_det_check_pow2(const secp256k1_modinv64_trans2x2 *t, unsigned int n, int abs) {
    secp256k1_int128 a;
    secp256k1_i128_det(&a, t->u, t->v, t->q, t->r);
    if (secp256k1_i128_check_pow2(&a, n, 1)) return 1;
    if (abs && secp256k1_i128_check_pow2(&a, n, -1)) return 1;
    return 0;
}
#endif

/* Take as input a signed62 number in range (-2*modulus,modulus), and add a multiple of the modulus
 * to it to bring it to range [0,modulus). If sign < 0, the input will also be negated in the
 * process. The input must have limbs in range (-2^62,2^62). The output will have limbs in range
 * [0,2^62). */
static void secp256k1_modinv64_normalize_62(secp256k1_modinv64_signed62 *r, int64_t sign, const secp256k1_modinv64_modinfo *modinfo) {
    const int64_t M62 = (int64_t)(UINT64_MAX >> 2);
    int64_t r0 = r->v[0], r1 = r->v[1], r2 = r->v[2], r3 = r->v[3], r4 = r->v[4];
    int64_t cond_negate;
    volatile int64_t vcond_add, vcond_negate;

#ifdef VERIFY
    /* Verify that all limbs are in range (-2^62,2^62). */
    int i;
    for (i = 0; i < 5; ++i) {
        VERIFY_CHECK(r->v[i] >= -M62);
        VERIFY_CHECK(r->v[i] <= M62);
    }
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(r, 5, &modinfo->modulus, -2) > 0); /* r > -2*modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(r, 5, &modinfo->modulus, 1) < 0); /* r < modulus */
#endif

    /* In a first step, add the modulus if the input is negative, and then negate if requested.
     * This brings r from range (-2*modulus,modulus) to range (-modulus,modulus). As all input
     * limbs are in range (-2^62,2^62), this cannot overflow an int64_t. Note that the right
     * shifts below are signed sign-extending shifts (see assumptions.h for tests that that is
     * indeed the behavior of the right shift operator). */
    vcond_add = r4 >> 63;
    r0 += modinfo->modulus.v[0] & vcond_add;
    r1 += modinfo->modulus.v[1] & vcond_add;
    r2 += modinfo->modulus.v[2] & vcond_add;
    r3 += modinfo->modulus.v[3] & vcond_add;
    r4 += modinfo->modulus.v[4] & vcond_add;
    vcond_negate = sign >> 63;
    /* Unsequenced reads to volatile variables are UB, so copy to a non-volatile variable first.*/
    cond_negate = vcond_negate;
    r0 = (r0 ^ cond_negate) - cond_negate;
    r1 = (r1 ^ cond_negate) - cond_negate;
    r2 = (r2 ^ cond_negate) - cond_negate;
    r3 = (r3 ^ cond_negate) - cond_negate;
    r4 = (r4 ^ cond_negate) - cond_negate;
    /* Propagate the top bits, to bring limbs back to range (-2^62,2^62). */
    r1 += r0 >> 62; r0 &= M62;
    r2 += r1 >> 62; r1 &= M62;
    r3 += r2 >> 62; r2 &= M62;
    r4 += r3 >> 62; r3 &= M62;

    /* In a second step add the modulus again if the result is still negative, bringing
     * r to range [0,modulus). */
    vcond_add = r4 >> 63;
    r0 += modinfo->modulus.v[0] & vcond_add;
    r1 += modinfo->modulus.v[1] & vcond_add;
    r2 += modinfo->modulus.v[2] & vcond_add;
    r3 += modinfo->modulus.v[3] & vcond_add;
    r4 += modinfo->modulus.v[4] & vcond_add;
    /* And propagate again. */
    r1 += r0 >> 62; r0 &= M62;
    r2 += r1 >> 62; r1 &= M62;
    r3 += r2 >> 62; r2 &= M62;
    r4 += r3 >> 62; r3 &= M62;

    r->v[0] = r0;
    r->v[1] = r1;
    r->v[2] = r2;
    r->v[3] = r3;
    r->v[4] = r4;

    VERIFY_CHECK(r0 >> 62 == 0);
    VERIFY_CHECK(r1 >> 62 == 0);
    VERIFY_CHECK(r2 >> 62 == 0);
    VERIFY_CHECK(r3 >> 62 == 0);
    VERIFY_CHECK(r4 >> 62 == 0);
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(r, 5, &modinfo->modulus, 0) >= 0); /* r >= 0 */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(r, 5, &modinfo->modulus, 1) < 0); /* r < modulus */
}

/* Compute the transition matrix and eta for 62 divsteps (variable time, eta=-delta).
 *
 * Input:  eta: initial eta
 *         f0:  bottom limb of initial f
 *         g0:  bottom limb of initial g
 * Output: t: transition matrix
 * Return: final eta
 *
 * Implements the divsteps_n_matrix_var function from the explanation.
 */
static int64_t secp256k1_modinv64_divsteps_62_var(int64_t eta, uint64_t f0, uint64_t g0, secp256k1_modinv64_trans2x2 *t) {
    /* u,v,q,r are the elements of the transformation matrix being built up,
     * starting with the identity matrix. Semantically they are signed integers
     * in range [-2^62,2^62], but here represented as unsigned mod 2^64. This
     * permits left shifting (which is UB for negative numbers). The range
     * being inside [-2^63,2^63) means that casting to signed works correctly.
     */
    uint64_t u = 1, v = 0, q = 0, r = 1;
    uint64_t f = f0, g = g0, m;
    uint32_t w;
    int i = 62, limit, zeros;

    for (;;) {
        /* Use a sentinel bit to count zeros only up to i. */
        zeros = secp256k1_ctz64_var(g | (UINT64_MAX << i));
        /* Perform zeros divsteps at once; they all just divide g by two. */
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros;
        i -= zeros;
        /* We're done once we've done 62 divsteps. */
        if (i == 0) break;
        VERIFY_CHECK((f & 1) == 1);
        VERIFY_CHECK((g & 1) == 1);
        VERIFY_CHECK((u * f0 + v * g0) == f << (62 - i));
        VERIFY_CHECK((q * f0 + r * g0) == g << (62 - i));
        /* Bounds on eta that follow from the bounds on iteration count (max 12*62 divsteps). */
        VERIFY_CHECK(eta >= -745 && eta <= 745);
        /* If eta is negative, negate it and replace f,g with g,-f. */
        if (eta < 0) {
            uint64_t tmp;
            eta = -eta;
            tmp = f; f = g; g = -tmp;
            tmp = u; u = q; q = -tmp;
            tmp = v; v = r; r = -tmp;
            /* Use a formula to cancel out up to 6 bits of g. Also, no more than i can be cancelled
             * out (as we'd be done before that point), and no more than eta+1 can be done as its
             * sign will flip again once that happens. */
            limit = ((int)eta + 1) > i ? i : ((int)eta + 1);
            VERIFY_CHECK(limit > 0 && limit <= 62);
            /* m is a mask for the bottom min(limit, 6) bits. */
            m = (UINT64_MAX >> (64 - limit)) & 63U;
            /* Find what multiple of f must be added to g to cancel its bottom min(limit, 6)
             * bits. */
            w = (f * g * (f * f - 2)) & m;
        } else {
            /* In this branch, use a simpler formula that only lets us cancel up to 4 bits of g, as
             * eta tends to be smaller here. */
            limit = ((int)eta + 1) > i ? i : ((int)eta + 1);
            VERIFY_CHECK(limit > 0 && limit <= 62);
            /* m is a mask for the bottom min(limit, 4) bits. */
            m = (UINT64_MAX >> (64 - limit)) & 15U;
            /* Find what multiple of f must be added to g to cancel its bottom min(limit, 4)
             * bits. */
            w = f + (((f + 1) & 4) << 1);
            w = (-w * g) & m;
        }
        g += f * w;
        q += u * w;
        r += v * w;
        VERIFY_CHECK((g & m) == 0);
    }
    /* Return data in t and return value. */
    t->u = (int64_t)u;
    t->v = (int64_t)v;
    t->q = (int64_t)q;
    t->r = (int64_t)r;

    /* The determinant of t must be a power of two. This guarantees that multiplication with t
     * does not change the gcd of f and g, apart from adding a power-of-2 factor to it (which
     * will be divided out again). As each divstep's individual matrix has determinant 2, the
     * aggregate of 62 of them will have determinant 2^62. */
    VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(t, 62, 0));

    return eta;
}

/* Compute the transition matrix and eta for 62 posdivsteps (variable time, eta=-delta), and keeps track
 * of the Jacobi symbol along the way. f0 and g0 must be f and g mod 2^64 rather than 2^62, because
 * Jacobi tracking requires knowing (f mod 8) rather than just (f mod 2).
 *
 * Input:        eta: initial eta
 *               f0:  bottom limb of initial f
 *               g0:  bottom limb of initial g
 * Output:       t: transition matrix
 * Input/Output: (*jacp & 1) is bitflipped if and only if the Jacobi symbol of (f | g) changes sign
 *               by applying the returned transformation matrix to it. The other bits of *jacp may
 *               change, but are meaningless.
 * Return:       final eta
 */
static int64_t secp256k1_modinv64_posdivsteps_62_var(int64_t eta, uint64_t f0, uint64_t g0, secp256k1_modinv64_trans2x2 *t, int *jacp) {
    /* Transformation matrix; see comments in secp256k1_modinv64_divsteps_62_var. */
    uint64_t u = 1, v = 0, q = 0, r = 1;
    uint64_t f = f0, g = g0, m;
    uint32_t w;
    int i = 62, limit, zeros;
    int jac = *jacp;

    for (;;) {
        /* Use a sentinel bit to count zeros only up to i. */
        zeros = secp256k1_ctz64_var(g | (UINT64_MAX << i));
        /* Perform zeros divsteps at once; they all just divide g by two. */
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros;
        i -= zeros;
        /* Update the bottom bit of jac: when dividing g by an odd power of 2,
         * if (f mod 8) is 3 or 5, the Jacobi symbol changes sign. */
        jac ^= (zeros & ((f >> 1) ^ (f >> 2)));
        /* We're done once we've done 62 posdivsteps. */
        if (i == 0) break;
        VERIFY_CHECK((f & 1) == 1);
        VERIFY_CHECK((g & 1) == 1);
        VERIFY_CHECK((u * f0 + v * g0) == f << (62 - i));
        VERIFY_CHECK((q * f0 + r * g0) == g << (62 - i));
        /* If eta is negative, negate it and replace f,g with g,f. */
        if (eta < 0) {
            uint64_t tmp;
            eta = -eta;
            tmp = f; f = g; g = tmp;
            tmp = u; u = q; q = tmp;
            tmp = v; v = r; r = tmp;
            /* Update bottom bit of jac: when swapping f and g, the Jacobi symbol changes sign
             * if both f and g are 3 mod 4. */
            jac ^= ((f & g) >> 1);
            /* Use a formula to cancel out up to 6 bits of g. Also, no more than i can be cancelled
             * out (as we'd be done before that point), and no more than eta+1 can be done as its
             * sign will flip again once that happens. */
            limit = ((int)eta + 1) > i ? i : ((int)eta + 1);
            VERIFY_CHECK(limit > 0 && limit <= 62);
            /* m is a mask for the bottom min(limit, 6) bits. */
            m = (UINT64_MAX >> (64 - limit)) & 63U;
            /* Find what multiple of f must be added to g to cancel its bottom min(limit, 6)
             * bits. */
            w = (f * g * (f * f - 2)) & m;
        } else {
            /* In this branch, use a simpler formula that only lets us cancel up to 4 bits of g, as
             * eta tends to be smaller here. */
            limit = ((int)eta + 1) > i ? i : ((int)eta + 1);
            VERIFY_CHECK(limit > 0 && limit <= 62);
            /* m is a mask for the bottom min(limit, 4) bits. */
            m = (UINT64_MAX >> (64 - limit)) & 15U;
            /* Find what multiple of f must be added to g to cancel its bottom min(limit, 4)
             * bits. */
            w = f + (((f + 1) & 4) << 1);
            w = (-w * g) & m;
        }
        g += f * w;
        q += u * w;
        r += v * w;
        VERIFY_CHECK((g & m) == 0);
    }
    /* Return data in t and return value. */
    t->u = (int64_t)u;
    t->v = (int64_t)v;
    t->q = (int64_t)q;
    t->r = (int64_t)r;

    /* The determinant of t must be a power of two. This guarantees that multiplication with t
     * does not change the gcd of f and g, apart from adding a power-of-2 factor to it (which
     * will be divided out again). As each divstep's individual matrix has determinant 2 or -2,
     * the aggregate of 62 of them will have determinant 2^62 or -2^62. */
    VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(t, 62, 1));

    *jacp = jac;
    return eta;
}

/* Compute (t/2^62) * [d, e] mod modulus, where t is a transition matrix scaled by 2^62.
 *
 * On input and output, d and e are in range (-2*modulus,modulus). All output limbs will be in range
 * (-2^62,2^62).
 *
 * This implements the update_de function from the explanation.
 */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64_update_de_62(secp256k1_modinv64_signed62 *d, secp256k1_modinv64_signed62 *e, const secp256k1_modinv64_trans2x2 *t, const secp256k1_modinv64_modinfo* modinfo) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const int64_t d0 = d->v[0], d1 = d->v[1], d2 = d->v[2], d3 = d->v[3], d4 = d->v[4];
    const int64_t e0 = e->v[0], e1 = e->v[1], e2 = e->v[2], e3 = e->v[3], e4 = e->v[4];
    const int64_t u = t->u, v = t->v, q = t->q, r = t->r;
    int64_t md, me, sd, se;
    secp256k1_int128 cd, ce;
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(d, 5, &modinfo->modulus, -2) > 0); /* d > -2*modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(d, 5, &modinfo->modulus, 1) < 0);  /* d <    modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(e, 5, &modinfo->modulus, -2) > 0); /* e > -2*modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(e, 5, &modinfo->modulus, 1) < 0);  /* e <    modulus */
    VERIFY_CHECK(secp256k1_modinv64_abs(u) <= (((int64_t)1 << 62) - secp256k1_modinv64_abs(v))); /* |u|+|v| <= 2^62 */
    VERIFY_CHECK(secp256k1_modinv64_abs(q) <= (((int64_t)1 << 62) - secp256k1_modinv64_abs(r))); /* |q|+|r| <= 2^62 */

    /* [md,me] start as zero; plus [u,q] if d is negative; plus [v,r] if e is negative. */
    sd = d4 >> 63;
    se = e4 >> 63;
    md = (u & sd) + (v & se);
    me = (q & sd) + (r & se);
    /* Begin computing t*[d,e]. */
    secp256k1_i128_mul(&cd, u, d0);
    secp256k1_i128_accum_mul(&cd, v, e0);
    secp256k1_i128_mul(&ce, q, d0);
    secp256k1_i128_accum_mul(&ce, r, e0);
    /* Correct md,me so that t*[d,e]+modulus*[md,me] has 62 zero bottom bits. */
    md -= (modinfo->modulus_inv62 * secp256k1_i128_to_u64(&cd) + md) & M62;
    me -= (modinfo->modulus_inv62 * secp256k1_i128_to_u64(&ce) + me) & M62;
    /* Update the beginning of computation for t*[d,e]+modulus*[md,me] now md,me are known. */
    secp256k1_i128_accum_mul(&cd, modinfo->modulus.v[0], md);
    secp256k1_i128_accum_mul(&ce, modinfo->modulus.v[0], me);
    /* Verify that the low 62 bits of the computation are indeed zero, and then throw them away. */
    VERIFY_CHECK((secp256k1_i128_to_u64(&cd) & M62) == 0); secp256k1_i128_rshift(&cd, 62);
    VERIFY_CHECK((secp256k1_i128_to_u64(&ce) & M62) == 0); secp256k1_i128_rshift(&ce, 62);
    /* Compute limb 1 of t*[d,e]+modulus*[md,me], and store it as output limb 0 (= down shift). */
    secp256k1_i128_accum_mul(&cd, u, d1);
    secp256k1_i128_accum_mul(&cd, v, e1);
    secp256k1_i128_accum_mul(&ce, q, d1);
    secp256k1_i128_accum_mul(&ce, r, e1);
    if (modinfo->modulus.v[1]) { /* Optimize for the case where limb of modulus is zero. */
        secp256k1_i128_accum_mul(&cd, modinfo->modulus.v[1], md);
        secp256k1_i128_accum_mul(&ce, modinfo->modulus.v[1], me);
    }
    d->v[0] = secp256k1_i128_to_u64(&cd) & M62; secp256k1_i128_rshift(&cd, 62);
    e->v[0] = secp256k1_i128_to_u64(&ce) & M62; secp256k1_i128_rshift(&ce, 62);
    /* Compute limb 2 of t*[d,e]+modulus*[md,me], and store it as output limb 1. */
    secp256k1_i128_accum_mul(&cd, u, d2);
    secp256k1_i128_accum_mul(&cd, v, e2);
    secp256k1_i128_accum_mul(&ce, q, d2);
    secp256k1_i128_accum_mul(&ce, r, e2);
    if (modinfo->modulus.v[2]) { /* Optimize for the case where limb of modulus is zero. */
        secp256k1_i128_accum_mul(&cd, modinfo->modulus.v[2], md);
        secp256k1_i128_accum_mul(&ce, modinfo->modulus.v[2], me);
    }
    d->v[1] = secp256k1_i128_to_u64(&cd) & M62; secp256k1_i128_rshift(&cd, 62);
    e->v[1] = secp256k1_i128_to_u64(&ce) & M62; secp256k1_i128_rshift(&ce, 62);
    /* Compute limb 3 of t*[d,e]+modulus*[md,me], and store it as output limb 2. */
    secp256k1_i128_accum_mul(&cd, u, d3);
    secp256k1_i128_accum_mul(&cd, v, e3);
    secp256k1_i128_accum_mul(&ce, q, d3);
    secp256k1_i128_accum_mul(&ce, r, e3);
    if (modinfo->modulus.v[3]) { /* Optimize for the case where limb of modulus is zero. */
        secp256k1_i128_accum_mul(&cd, modinfo->modulus.v[3], md);
        secp256k1_i128_accum_mul(&ce, modinfo->modulus.v[3], me);
    }
    d->v[2] = secp256k1_i128_to_u64(&cd) & M62; secp256k1_i128_rshift(&cd, 62);
    e->v[2] = secp256k1_i128_to_u64(&ce) & M62; secp256k1_i128_rshift(&ce, 62);
    /* Compute limb 4 of t*[d,e]+modulus*[md,me], and store it as output limb 3. */
    secp256k1_i128_accum_mul(&cd, u, d4);
    secp256k1_i128_accum_mul(&cd, v, e4);
    secp256k1_i128_accum_mul(&ce, q, d4);
    secp256k1_i128_accum_mul(&ce, r, e4);
    secp256k1_i128_accum_mul(&cd, modinfo->modulus.v[4], md);
    secp256k1_i128_accum_mul(&ce, modinfo->modulus.v[4], me);
    d->v[3] = secp256k1_i128_to_u64(&cd) & M62; secp256k1_i128_rshift(&cd, 62);
    e->v[3] = secp256k1_i128_to_u64(&ce) & M62; secp256k1_i128_rshift(&ce, 62);
    /* What remains is limb 5 of t*[d,e]+modulus*[md,me]; store it as output limb 4. */
    d->v[4] = secp256k1_i128_to_i64(&cd);
    e->v[4] = secp256k1_i128_to_i64(&ce);

    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(d, 5, &modinfo->modulus, -2) > 0); /* d > -2*modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(d, 5, &modinfo->modulus, 1) < 0);  /* d <    modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(e, 5, &modinfo->modulus, -2) > 0); /* e > -2*modulus */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(e, 5, &modinfo->modulus, 1) < 0);  /* e <    modulus */
}

/* Compute (t/2^62) * [f, g], where t is a transition matrix for 62 divsteps.
 *
 * Version that operates on a variable number of limbs in f and g.
 *
 * This implements the update_fg function from the explanation.
 */
static void secp256k1_modinv64_update_fg_62_var(int len, secp256k1_modinv64_signed62 *f, secp256k1_modinv64_signed62 *g, const secp256k1_modinv64_trans2x2 *t) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const int64_t u = t->u, v = t->v, q = t->q, r = t->r;
    int64_t fi, gi;
    secp256k1_int128 cf, cg;
    int i;
    VERIFY_CHECK(len > 0);
    /* Start computing t*[f,g]. */
    fi = f->v[0];
    gi = g->v[0];
    secp256k1_i128_mul(&cf, u, fi);
    secp256k1_i128_accum_mul(&cf, v, gi);
    secp256k1_i128_mul(&cg, q, fi);
    secp256k1_i128_accum_mul(&cg, r, gi);
    /* Verify that the bottom 62 bits of the result are zero, and then throw them away. */
    VERIFY_CHECK((secp256k1_i128_to_u64(&cf) & M62) == 0); secp256k1_i128_rshift(&cf, 62);
    VERIFY_CHECK((secp256k1_i128_to_u64(&cg) & M62) == 0); secp256k1_i128_rshift(&cg, 62);
    /* Now iteratively compute limb i=1..len of t*[f,g], and store them in output limb i-1 (shifting
     * down by 62 bits). */
    for (i = 1; i < len; ++i) {
        fi = f->v[i];
        gi = g->v[i];
        secp256k1_i128_accum_mul(&cf, u, fi);
        secp256k1_i128_accum_mul(&cf, v, gi);
        secp256k1_i128_accum_mul(&cg, q, fi);
        secp256k1_i128_accum_mul(&cg, r, gi);
        f->v[i - 1] = secp256k1_i128_to_u64(&cf) & M62; secp256k1_i128_rshift(&cf, 62);
        g->v[i - 1] = secp256k1_i128_to_u64(&cg) & M62; secp256k1_i128_rshift(&cg, 62);
    }
    /* What remains is limb (len) of t*[f,g]; store it as output limb (len-1). */
    f->v[len - 1] = secp256k1_i128_to_i64(&cf);
    g->v[len - 1] = secp256k1_i128_to_i64(&cg);
}

/* The functions below implement the constant-time modular inverse. They operate on f and g in
 * a representation of 4 unsigned 64-bit limbs, where f is always odd and both are non-negative.
 * See doc/bingcd_implementation.md for an explanation. */

#ifdef VERIFY
/* Return the number of bits needed to represent the 4-limb number a (variable time). */
static int secp256k1_modinv64_bingcd_bitlen_var(const uint64_t *a) {
    int i;
    for (i = 255; i >= 0; --i) {
        if ((a[i >> 6] >> (i & 63)) & 1) return i + 1;
    }
    return 0;
}

/* Return -1 for a<b, 0 for a==b, 1 for a>b, where a and b have 4 limbs (variable time). */
static int secp256k1_modinv64_bingcd_cmp_var(const uint64_t *a, const uint64_t *b) {
    int i;
    for (i = 3; i >= 0; --i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}
#endif

/* Convert a signed62 number in range [0,2^256) with limbs in range (-2^62,2^62) to 4 unsigned
 * 64-bit limbs. */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64_bingcd_from_signed62(uint64_t *r, const secp256k1_modinv64_signed62 *a) {
    const int64_t M62 = (int64_t)(UINT64_MAX >> 2);
    int64_t a0 = a->v[0], a1 = a->v[1], a2 = a->v[2], a3 = a->v[3], a4 = a->v[4];

    /* Propagate the top bits, to bring the limbs to range [0,2^62). */
    a1 += a0 >> 62; a0 &= M62;
    a2 += a1 >> 62; a1 &= M62;
    a3 += a2 >> 62; a2 &= M62;
    a4 += a3 >> 62; a3 &= M62;
    VERIFY_CHECK(a4 >> 8 == 0);

    r[0] = (uint64_t)a0      | (uint64_t)a1 << 62;
    r[1] = (uint64_t)a1 >> 2 | (uint64_t)a2 << 60;
    r[2] = (uint64_t)a2 >> 4 | (uint64_t)a3 << 58;
    r[3] = (uint64_t)a3 >> 6 | (uint64_t)a4 << 56;
}

/* Return 2^z, where z is the number of leading zero bits of x. x must be nonzero. */
static SECP256K1_INLINE uint64_t secp256k1_modinv64_pow2_clz(uint64_t x) {
    VERIFY_CHECK(x != 0);
    /* Reverse the order of the bits of x. Compilers recognize this as a bit reversal and use a
     * dedicated instruction for (part of) it where one exists. */
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    x = ((x >> 8) & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
    x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
    x = (x >> 32) | (x << 32);
    /* The leading zeros have become trailing zeros. Isolate the lowest set bit. */
    return x & (0 - x);
}

/* Compute the 64-bit approximations fa and ga of f and g.
 *
 * Let n = max(bitlength(f), bitlength(g), 64). The approximation of f consists of the top 33
 * bits of f when seen as an n-bit number, followed by the bottom 31 bits of f. That is,
 * fa = ((f >> (n-33)) << 31) + (f mod 2^31), and likewise for ga. If f and g are both below 2^64,
 * the approximations are exact.
 *
 * This implements the approx function from the explanation.
 */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64_bingcd_approx(uint64_t *fa, uint64_t *ga, const uint64_t *f, const uint64_t *g) {
    const uint64_t M31 = UINT64_MAX >> 33;
    const uint64_t m1 = f[1] | g[1], m2 = f[2] | g[2], m3 = f[3] | g[3];
    volatile uint64_t vz;
    uint64_t z3, z2, z1, fh, fl, gh, gl, mh, q;
    secp256k1_uint128 p;

    /* Compute condition masks for f and g being zero in limb 3, in limbs 3 and 2, and in limbs
     * 3, 2 and 1. */
    mh = m3;
    vz = ((mh | (0 - mh)) >> 63) ^ 1;
    z3 = 0 - vz;
    mh |= m2;
    vz = ((mh | (0 - mh)) >> 63) ^ 1;
    z2 = 0 - vz;
    mh |= m1;
    vz = ((mh | (0 - mh)) >> 63) ^ 1;
    z1 = 0 - vz;
    /* Select the top limb in which f or g is nonzero into fh,gh, or limb 0 if there is none
     * above it. All limbs above the selected one are zero, so they can be included without
     * masking. Select the limb below it into fl,gl. */
    fh = f[3] | (f[2] & z3) | (f[1] & z2) | (f[0] & z1);
    fl = (f[2] & ~z3) | (f[1] & (z3 ^ z2)) | (f[0] & (z2 ^ z1));
    gh = g[3] | (g[2] & z3) | (g[1] & z2) | (g[0] & z1);
    gl = (g[2] & ~z3) | (g[1] & (z3 ^ z2)) | (g[0] & (z2 ^ z1));
    /* Select the same limb of (f | g) into mh. If that is limb 0, use 2^63 instead, as no
     * shifting is needed in that case (n=64). */
    mh = m3 | (m2 & z3) | (m1 & z2) | (((uint64_t)1 << 63) & z1);
    /* Let s be the number of leading zero bits of mh. Compute q = 2^s. */
    q = secp256k1_modinv64_pow2_clz(mh);
    /* Shift the double limbs (fh,fl) and (gh,gl) left by s bits, by multiplying them with q, and
     * keep the top limb of the results. This is the top 64 bits of f and g, seen as n-bit
     * numbers. */
    secp256k1_u128_mul(&p, fl, q);
    VERIFY_CHECK((fh * q) / q == fh);
    fh = fh * q + secp256k1_u128_hi_u64(&p);
    secp256k1_u128_mul(&p, gl, q);
    VERIFY_CHECK((gh * q) / q == gh);
    gh = gh * q + secp256k1_u128_hi_u64(&p);
    VERIFY_CHECK(z1 != 0 || ((fh | gh) >> 63) == 1);
    /* Combine the top 33 bits with the bottom 31 bits. */
    *fa = (fh & ~M31) | (f[0] & M31);
    *ga = (gh & ~M31) | (g[0] & M31);
}

/* Perform n iterations of the binary GCD algorithm on the approximations f and g (with f odd),
 * and compute the corresponding transition matrix. n must be in range [0,31].
 *
 * In every iteration:
 * - if g is even:           g becomes g/2
 * - if g is odd and g >= f: g becomes (g-f)/2
 * - if g is odd and g < f:  (f,g) becomes (g,(f-g)/2)
 *
 * On output, t holds non-negative numbers u,v,q,r with u+v <= 2^31 and q+r <= 2^31 for which
 * |u*f - v*g| = 2^31 * (final f) and |q*f - r*g| = 2^31 * (final g), for the input values of f
 * and g. If n is less than 31, the outputs are thus scaled by an additional factor 2^(31-n).
 *
 * This implements the bingcd_steps function from the explanation.
 */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64_bingcd_steps(secp256k1_modinv64_trans2x2 *t, uint64_t f, uint64_t g, int n) {
    /* uv holds u in its bottom 32 bits and v in its top 32 bits, and likewise qr holds q and r.
     * As none of them ever exceeds 2^31, additions do not carry from one into the other. */
    uint64_t uv = (uint64_t)1 << (31 - n), qr = uv << 32;
    volatile uint64_t vmask;
    uint64_t mask1, mask2, hg, d1, d2;
    int i;
#ifdef VERIFY
    const uint64_t f0 = f, g0 = g;
#endif

    VERIFY_CHECK(n >= 0 && n <= 31);
    for (i = 0; i < n; ++i) {
#ifdef VERIFY
        {
            const uint64_t u = uv & 0xFFFFFFFFULL, v = uv >> 32, q = qr & 0xFFFFFFFFULL, r = qr >> 32;
            const uint64_t sf = f << (31 - n + i), sg = g << (31 - n + i);
            VERIFY_CHECK((f & 1) == 1); /* f must always be odd */
            VERIFY_CHECK(u + v <= ((uint64_t)1 << (31 - n + i)));
            VERIFY_CHECK(q + r <= ((uint64_t)1 << (31 - n + i)));
            VERIFY_CHECK(u * f0 - v * g0 == sf || v * g0 - u * f0 == sf);
            VERIFY_CHECK(q * f0 - r * g0 == sg || r * g0 - q * f0 == sg);
        }
#endif
        /* Compute conditional masks for (g & 1) and for ((g & 1) && g < f). The volatile
         * variable is read back right after each write. Some CPUs forward a store to a load
         * several cycles faster when the load directly follows the store. */
        vmask = 0 - (g & 1);
        mask1 = vmask;
        vmask = 0 - (uint64_t)(g < f);
        mask2 = vmask;
        mask2 &= mask1;
        /* Compute the three values g can become: g/2, (g-f)/2 and (f-g)/2. The latter two are
         * only meaningful if g is odd. */
        hg = g >> 1;
        d1 = (g - f) >> 1;
        d2 = (f - g) >> 1;
        /* Conditionally set f to g. */
        f ^= (f ^ g) & mask2;
        /* Select the new g. */
        g = hg ^ ((hg ^ d1) & mask1) ^ ((d1 ^ d2) & mask2);
        /* Conditionally add u,v to q,r, and then conditionally set u,v to the old q,r. The
         * signed transition matrix always has the rows s*[u,-v] and -s*[q,-r] for a sign s.
         * Subtracting its first row from its second one thus adds up the absolute values, and
         * that holds with and without swapping the rows first. */
        hg = qr;
        qr += uv & mask1;
        uv ^= (uv ^ hg) & mask2;
        /* Double u,v. */
        uv <<= 1;
    }
    /* Return data in t. */
    t->u = (int64_t)(uv & 0xFFFFFFFFULL);
    t->v = (int64_t)(uv >> 32);
    t->q = (int64_t)(qr & 0xFFFFFFFFULL);
    t->r = (int64_t)(qr >> 32);
    VERIFY_CHECK(t->u + t->v <= ((int64_t)1 << 31));
    VERIFY_CHECK(t->q + t->r <= ((int64_t)1 << 31));
}

/* Compute r = |a*f - b*g| / 2^31, for f and g with 4 limbs each and a,b in range [0,2^31]. The
 * division must be exact, and its result must be below 2^256.
 *
 * Returns a mask of all ones if a*f < b*g, and 0 otherwise.
 */
SECP256K1_FORCE_INLINE static uint64_t secp256k1_modinv64_bingcd_absdiff_31(uint64_t *r, const uint64_t *f, const uint64_t *g, uint64_t a, uint64_t b) {
    secp256k1_uint128 c;
    uint64_t l0, l1, l2, l3, h0, h1, h2, h3, t0, t1, t2, t3, t4, n0, n1, n2, n3, neg;
    volatile uint64_t vneg;

    VERIFY_CHECK(a <= ((uint64_t)1 << 31) && b <= ((uint64_t)1 << 31));
    /* Compute t = a*f - b*g in 5 limbs, in two's complement. If ~g denotes the number obtained
     * by complementing all 256 bits of g, then -g = ~g + 1 - 2^256. Hence
     * t = a*f + b*(~g) + b - b*2^256, which needs unsigned multiplications only.
     *
     * First compute a*f[i] + b*(~g[i]) for every limb. These are below 2^96 and do not depend
     * on each other. */
    secp256k1_u128_mul(&c, a, f[0]);
    secp256k1_u128_accum_mul(&c, b, ~g[0]);
    l0 = secp256k1_u128_to_u64(&c); h0 = secp256k1_u128_hi_u64(&c);
    secp256k1_u128_mul(&c, a, f[1]);
    secp256k1_u128_accum_mul(&c, b, ~g[1]);
    l1 = secp256k1_u128_to_u64(&c); h1 = secp256k1_u128_hi_u64(&c);
    secp256k1_u128_mul(&c, a, f[2]);
    secp256k1_u128_accum_mul(&c, b, ~g[2]);
    l2 = secp256k1_u128_to_u64(&c); h2 = secp256k1_u128_hi_u64(&c);
    secp256k1_u128_mul(&c, a, f[3]);
    secp256k1_u128_accum_mul(&c, b, ~g[3]);
    l3 = secp256k1_u128_to_u64(&c); h3 = secp256k1_u128_hi_u64(&c);
    /* Then add them up, together with b. Only a single carry bit passes from limb to limb. */
    secp256k1_u128_from_u64(&c, l0);
    secp256k1_u128_accum_u64(&c, b);
    t0 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, l1);
    secp256k1_u128_accum_u64(&c, h0);
    t1 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, l2);
    secp256k1_u128_accum_u64(&c, h1);
    t2 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, l3);
    secp256k1_u128_accum_u64(&c, h2);
    t3 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    t4 = secp256k1_u128_to_u64(&c) + h3 - b;
    /* The bottom 31 bits of the result must be zero. */
    VERIFY_CHECK((t0 & (UINT64_MAX >> 33)) == 0);
    /* The result must be in range (-2^287,2^287). */
    VERIFY_CHECK((int64_t)t4 >> 31 == 0 || (int64_t)t4 >> 31 == -1);
    /* Shift t down by 31 bits. */
    t0 = (t0 >> 31) | (t1 << 33);
    t1 = (t1 >> 31) | (t2 << 33);
    t2 = (t2 >> 31) | (t3 << 33);
    t3 = (t3 >> 31) | (t4 << 33);
    /* Compute its negation n = ~t + 1. This does not depend on the sign of t, which is only
     * known once its top limb is. The carry into a limb only depends on the limbs below it. */
    secp256k1_u128_from_u64(&c, ~t0);
    secp256k1_u128_accum_u64(&c, 1);
    n0 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, ~t1);
    n1 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, ~t2);
    n2 = secp256k1_u128_to_u64(&c); secp256k1_u128_rshift(&c, 64);
    secp256k1_u128_accum_u64(&c, ~t3);
    n3 = secp256k1_u128_to_u64(&c);
    /* Compute a conditional mask for (t < 0), and select n if it is set. */
    vneg = t4 >> 63;
    neg = 0 - vneg;
    r[0] = t0 ^ ((t0 ^ n0) & neg);
    r[1] = t1 ^ ((t1 ^ n1) & neg);
    r[2] = t2 ^ ((t2 ^ n2) & neg);
    r[3] = t3 ^ ((t3 ^ n3) & neg);
    return neg;
}

/* Replace f with |u*f - v*g| / 2^31 and g with |q*f - r*g| / 2^31, where u,v,q,r are the
 * outputs of secp256k1_modinv64_bingcd_steps in t.
 *
 * On output, t holds the signed u,v,q,r for which the new f and g equal (u*f + v*g) / 2^31 and
 * (q*f + r*g) / 2^31, in terms of the old f and g. They satisfy |u|+|v| <= 2^31 and
 * |q|+|r| <= 2^31.
 *
 * This implements the update_fg function from the explanation.
 */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64_bingcd_update_fg(uint64_t *f, uint64_t *g, secp256k1_modinv64_trans2x2 *t) {
    uint64_t nf[4], ng[4];
    /* The masks are 0 or -1 when interpreted as int64_t. */
    const int64_t sf = (int64_t)secp256k1_modinv64_bingcd_absdiff_31(nf, f, g, (uint64_t)t->u, (uint64_t)t->v);
    const int64_t sg = (int64_t)secp256k1_modinv64_bingcd_absdiff_31(ng, f, g, (uint64_t)t->q, (uint64_t)t->r);

    f[0] = nf[0]; f[1] = nf[1]; f[2] = nf[2]; f[3] = nf[3];
    g[0] = ng[0]; g[1] = ng[1]; g[2] = ng[2]; g[3] = ng[3];
    /* Turn [u v] into [u -v] if u*f >= v*g, and into [-u v] otherwise. Same for [q r]. */
    t->u = (t->u ^ sf) - sf;
    t->v = (t->v ^ ~sf) - ~sf;
    t->q = (t->q ^ sg) - sg;
    t->r = (t->r ^ ~sg) - ~sg;
    VERIFY_CHECK(secp256k1_modinv64_abs(t->u) + secp256k1_modinv64_abs(t->v) <= ((int64_t)1 << 31));
    VERIFY_CHECK(secp256k1_modinv64_abs(t->q) + secp256k1_modinv64_abs(t->r) <= ((int64_t)1 << 31));
}

/* Compute the inverse of x modulo modinfo->modulus, and replace x with it (constant time in x).
 *
 * This function is inlined into its callers, which pass a constant modinfo. That lets the
 * compiler resolve the branches on the modulus in secp256k1_modinv64_update_de_62. */
SECP256K1_FORCE_INLINE static void secp256k1_modinv64(secp256k1_modinv64_signed62 *x, const secp256k1_modinv64_modinfo *modinfo) {
    /* Start with d=0, e=1, f=modulus, g=x. */
    secp256k1_modinv64_signed62 d = {{0, 0, 0, 0, 0}};
    secp256k1_modinv64_signed62 e = {{1, 0, 0, 0, 0}};
    secp256k1_modinv64_trans2x2 t, t1, t2;
    uint64_t f[4], g[4], fa, ga;
    int i;
#ifdef VERIFY
    uint64_t m[4];
    int len, zero_in;
#endif

    secp256k1_modinv64_bingcd_from_signed62(f, &modinfo->modulus);
    secp256k1_modinv64_bingcd_from_signed62(g, x);
#ifdef VERIFY
    m[0] = f[0]; m[1] = f[1]; m[2] = f[2]; m[3] = f[3];
    VERIFY_CHECK((f[0] & 1) == 1); /* the modulus must be odd */
    VERIFY_CHECK(secp256k1_modinv64_bingcd_cmp_var(g, f) < 0); /* x < modulus */
    len = secp256k1_modinv64_bingcd_bitlen_var(f) + secp256k1_modinv64_bingcd_bitlen_var(g);
    zero_in = (g[0] | g[1] | g[2] | g[3]) == 0;
#endif

    /* Do 8 times 2 rounds of 31 iterations each = 496 iterations. Every round reduces the sum
     * of the bit lengths of f and g by at least 31 (unless g is 0). As that sum is at most 512
     * initially, f and g both fit in 16 bits afterwards, unless x was 0. */
    for (i = 0; i < 8; ++i) {
        /* Compute the transition matrix for 31 iterations from approximations of f and g. */
        secp256k1_modinv64_bingcd_approx(&fa, &ga, f, g);
        secp256k1_modinv64_bingcd_steps(&t1, fa, ga, 31);
        /* Update f,g using that transition matrix. */
        secp256k1_modinv64_bingcd_update_fg(f, g, &t1);
        /* Every iteration multiplies the determinant of the transition matrix by 2 or -2. */
        VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(&t1, 31, 1));
#ifdef VERIFY
        len -= 31;
        VERIFY_CHECK((f[0] & 1) == 1);
        VERIFY_CHECK(secp256k1_modinv64_bingcd_cmp_var(f, m) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_bingcd_cmp_var(g, m) < 0);  /* g <  modulus */
        VERIFY_CHECK((g[0] | g[1] | g[2] | g[3]) == 0 ||
                     secp256k1_modinv64_bingcd_bitlen_var(f) + secp256k1_modinv64_bingcd_bitlen_var(g) <= len);
#endif
        /* And the same for a second round. */
        secp256k1_modinv64_bingcd_approx(&fa, &ga, f, g);
        secp256k1_modinv64_bingcd_steps(&t2, fa, ga, 31);
        secp256k1_modinv64_bingcd_update_fg(f, g, &t2);
        VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(&t2, 31, 1));
#ifdef VERIFY
        len -= 31;
        VERIFY_CHECK((f[0] & 1) == 1);
        VERIFY_CHECK(secp256k1_modinv64_bingcd_cmp_var(f, m) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_bingcd_cmp_var(g, m) < 0);  /* g <  modulus */
        VERIFY_CHECK((g[0] | g[1] | g[2] | g[3]) == 0 ||
                     secp256k1_modinv64_bingcd_bitlen_var(f) + secp256k1_modinv64_bingcd_bitlen_var(g) <= len);
#endif
        /* Multiply the two transition matrices into one for 62 iterations, scaled by 2^62. */
        t.u = t2.u * t1.u + t2.v * t1.q;
        t.v = t2.u * t1.v + t2.v * t1.r;
        t.q = t2.q * t1.u + t2.r * t1.q;
        t.r = t2.q * t1.v + t2.r * t1.r;
        VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(&t, 62, 1));
        /* Update d,e using that transition matrix. */
        secp256k1_modinv64_update_de_62(&d, &e, &t, modinfo);
    }

    /* f and g now fit in a single limb, unless x was 0 (and then g is 0 and f does not matter).
     * Do 15 more iterations on their exact values, for a total of 511 = 2*256-1 iterations. This
     * suffices for 256-bit inputs. */
    VERIFY_CHECK(zero_in || ((f[0] >> 16) | f[1] | f[2] | f[3] | (g[0] >> 16) | g[1] | g[2] | g[3]) == 0);
    secp256k1_modinv64_bingcd_steps(&t1, f[0], g[0], 15);
    secp256k1_modinv64_bingcd_update_fg(f, g, &t1);
    /* The 15 iterations give a determinant of 2^15 or -2^15, and the scaling of the matrix by
     * 2^16 multiplies that by 2^32. */
    VERIFY_CHECK(secp256k1_modinv64_det_check_pow2(&t1, 47, 1));
    /* Scale the transition matrix from 2^31 to 2^62. */
    t.u = t1.u * ((int64_t)1 << 31);
    t.v = t1.v * ((int64_t)1 << 31);
    t.q = t1.q * ((int64_t)1 << 31);
    t.r = t1.r * ((int64_t)1 << 31);
    secp256k1_modinv64_update_de_62(&d, &e, &t, modinfo);

    /* At this point sufficient iterations have been performed that g must have reached 0
     * and (if g was not originally 0) f must now equal the GCD of the initial f, g
     * values i.e. 1, and d now contains the modular inverse. */

    /* g == 0 */
    VERIFY_CHECK((g[0] | g[1] | g[2] | g[3]) == 0);
    /* f == 1, or (x == 0 and d == 0 and f == modulus) */
    VERIFY_CHECK((f[0] == 1 && (f[1] | f[2] | f[3]) == 0) ||
                 (zero_in &&
                  secp256k1_modinv64_mul_cmp_62(&d, 5, &SECP256K1_SIGNED62_ONE, 0) == 0 &&
                  secp256k1_modinv64_bingcd_cmp_var(f, m) == 0));

    /* Normalize d to [0,modulus), and return it. */
    secp256k1_modinv64_normalize_62(&d, 0, modinfo);
    *x = d;
}

/* Compute the inverse of x modulo modinfo->modulus, and replace x with it (variable time). */
static void secp256k1_modinv64_var(secp256k1_modinv64_signed62 *x, const secp256k1_modinv64_modinfo *modinfo) {
    /* Start with d=0, e=1, f=modulus, g=x, eta=-1. */
    secp256k1_modinv64_signed62 d = {{0, 0, 0, 0, 0}};
    secp256k1_modinv64_signed62 e = {{1, 0, 0, 0, 0}};
    secp256k1_modinv64_signed62 f = modinfo->modulus;
    secp256k1_modinv64_signed62 g = *x;
#ifdef VERIFY
    int i = 0;
#endif
    int j, len = 5;
    int64_t eta = -1; /* eta = -delta; delta is initially 1 */
    int64_t cond, fn, gn;

    /* Do iterations of 62 divsteps each until g=0. */
    while (1) {
        /* Compute transition matrix and new eta after 62 divsteps. */
        secp256k1_modinv64_trans2x2 t;
        eta = secp256k1_modinv64_divsteps_62_var(eta, f.v[0], g.v[0], &t);
        /* Update d,e using that transition matrix. */
        secp256k1_modinv64_update_de_62(&d, &e, &t, modinfo);
        /* Update f,g using that transition matrix. */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, -1) > 0); /* f > -modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 1) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, -1) > 0); /* g > -modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 1) < 0);  /* g <  modulus */

        secp256k1_modinv64_update_fg_62_var(len, &f, &g, &t);
        /* If the bottom limb of g is zero, there is a chance that g=0. */
        if (g.v[0] == 0) {
            cond = 0;
            /* Check if the other limbs are also 0. */
            for (j = 1; j < len; ++j) {
                cond |= g.v[j];
            }
            /* If so, we're done. */
            if (cond == 0) break;
        }

        /* Determine if len>1 and limb (len-1) of both f and g is 0 or -1. */
        fn = f.v[len - 1];
        gn = g.v[len - 1];
        cond = ((int64_t)len - 2) >> 63;
        cond |= fn ^ (fn >> 63);
        cond |= gn ^ (gn >> 63);
        /* If so, reduce length, propagating the sign of f and g's top limb into the one below. */
        if (cond == 0) {
            f.v[len - 2] |= (uint64_t)fn << 62;
            g.v[len - 2] |= (uint64_t)gn << 62;
            --len;
        }

        VERIFY_CHECK(++i < 12); /* We should never need more than 12*62 = 744 divsteps */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, -1) > 0); /* f > -modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 1) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, -1) > 0); /* g > -modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 1) < 0);  /* g <  modulus */
    }

    /* At this point g is 0 and (if g was not originally 0) f must now equal +/- GCD of
     * the initial f, g values i.e. +/- 1, and d now contains +/- the modular inverse. */

    /* g == 0 */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &SECP256K1_SIGNED62_ONE, 0) == 0);
    /* |f| == 1, or (x == 0 and d == 0 and f == modulus) */
    VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &SECP256K1_SIGNED62_ONE, -1) == 0 ||
                 secp256k1_modinv64_mul_cmp_62(&f, len, &SECP256K1_SIGNED62_ONE, 1) == 0 ||
                 (secp256k1_modinv64_mul_cmp_62(x, 5, &SECP256K1_SIGNED62_ONE, 0) == 0 &&
                  secp256k1_modinv64_mul_cmp_62(&d, 5, &SECP256K1_SIGNED62_ONE, 0) == 0 &&
                  secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 1) == 0));

    /* Optionally negate d, normalize to [0,modulus), and return it. */
    secp256k1_modinv64_normalize_62(&d, f.v[len - 1], modinfo);
    *x = d;
}

/* Do up to 25 iterations of 62 posdivsteps (up to 1550 steps; more is extremely rare) each until f=1.
 * In VERIFY mode use a lower number of iterations (744, close to the median 756), so failure actually occurs. */
#ifdef VERIFY
#define JACOBI64_ITERATIONS 12
#else
#define JACOBI64_ITERATIONS 25
#endif

/* Compute the Jacobi symbol of x modulo modinfo->modulus (variable time). gcd(x,modulus) must be 1. */
static int secp256k1_jacobi64_maybe_var(const secp256k1_modinv64_signed62 *x, const secp256k1_modinv64_modinfo *modinfo) {
    /* Start with f=modulus, g=x, eta=-1. */
    secp256k1_modinv64_signed62 f = modinfo->modulus;
    secp256k1_modinv64_signed62 g = *x;
    int j, len = 5;
    int64_t eta = -1; /* eta = -delta; delta is initially 1 */
    int64_t cond, fn, gn;
    int jac = 0;
    int count;

    /* The input limbs must all be non-negative. */
    VERIFY_CHECK(g.v[0] >= 0 && g.v[1] >= 0 && g.v[2] >= 0 && g.v[3] >= 0 && g.v[4] >= 0);

    /* If x > 0, then if the loop below converges, it converges to f=g=gcd(x,modulus). Since we
     * require that gcd(x,modulus)=1 and modulus>=3, x cannot be 0. Thus, we must reach f=1 (or
     * time out). */
    VERIFY_CHECK((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0);

    for (count = 0; count < JACOBI64_ITERATIONS; ++count) {
        /* Compute transition matrix and new eta after 62 posdivsteps. */
        secp256k1_modinv64_trans2x2 t;
        eta = secp256k1_modinv64_posdivsteps_62_var(eta, f.v[0] | ((uint64_t)f.v[1] << 62), g.v[0] | ((uint64_t)g.v[1] << 62), &t, &jac);
        /* Update f,g using that transition matrix. */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 0) > 0); /* f > 0 */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 1) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 0) > 0); /* g > 0 */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 1) < 0);  /* g < modulus */

        secp256k1_modinv64_update_fg_62_var(len, &f, &g, &t);
        /* If the bottom limb of f is 1, there is a chance that f=1. */
        if (f.v[0] == 1) {
            cond = 0;
            /* Check if the other limbs are also 0. */
            for (j = 1; j < len; ++j) {
                cond |= f.v[j];
            }
            /* If so, we're done. When f=1, the Jacobi symbol (g | f)=1. */
            if (cond == 0) return 1 - 2*(jac & 1);
        }

        /* Determine if len>1 and limb (len-1) of both f and g is 0. */
        fn = f.v[len - 1];
        gn = g.v[len - 1];
        cond = ((int64_t)len - 2) >> 63;
        cond |= fn;
        cond |= gn;
        /* If so, reduce length. */
        if (cond == 0) --len;

        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 0) > 0); /* f > 0 */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&f, len, &modinfo->modulus, 1) <= 0); /* f <= modulus */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 0) > 0); /* g > 0 */
        VERIFY_CHECK(secp256k1_modinv64_mul_cmp_62(&g, len, &modinfo->modulus, 1) < 0);  /* g < modulus */
    }

    /* The loop failed to converge to f=g after 1550 iterations. Return 0, indicating unknown result. */
    return 0;
}

#endif /* SECP256K1_MODINV64_IMPL_H */
