# The constant-time modular inverse in libsecp256k1 explained

This document explains the constant-time modular inverse in `src/modinv64_impl.h`.
It is based on the paper
["Optimized Binary GCD for Modular Inversion"](https://eprint.iacr.org/2020/972)
by Thomas Pornin. A machine-checked proof of the algorithm is described in
["Functional Correctness of an Optimized Modular Inversion Algorithm"](https://doi.org/10.4230/LIPIcs.ITP.2026.9)
by Assia Mahboubi, Guillaume Melquiond, Pierre-Yves Strub and Tomás Vallejos Parada.

The variable-time modular inverse, the Jacobi symbol, and the constant-time modular inverse in
`src/modinv32_impl.h` use a different algorithm, which is explained in
[safegcd_implementation.md](safegcd_implementation.md).

The actual implementation is in C of course, but for demonstration purposes Python3 is used here.

## 1. Computing the modular inverse using the binary GCD

The binary GCD algorithm computes the greatest common divisor of an odd integer *f* and an integer
*g* using only subtractions and divisions by two:

```python
def gcd(f, g):
    """Compute the GCD of an odd integer f>0 and an integer g>=0."""
    assert f & 1  # require f to be odd
    while g != 0:
        if g & 1:
            if g < f:
                f, g = g, f
            g -= f
        g >>= 1
    return f
```

It works because none of its steps changes the GCD of *f* and *g*:
- Subtracting *f* from *g* does not change it.
- Swapping *f* and *g* does not change it.
- Dividing an even *g* by two does not change it, as *f* is odd.

It also keeps *f* odd and both numbers non-negative. The two are only swapped when *g* is odd, and
*g* is only reduced by a number that is not larger.

To compute the inverse of *x* modulo an odd *M* we start with *f=M* and *g=x*, and keep track of
two more numbers *d* and *e* for which *f = d x mod M* and *g = e x mod M* hold. Every step that is
applied to *f* and *g* is applied to *d* and *e* as well, but modulo *M*. If *x* and *M* are
coprime, the loop ends with *f=1*, and thus *1 = d x mod M*. That makes *d* the inverse.

```python
def div2(M, x):
    """Helper routine to compute x/2 mod M (where M is odd)."""
    assert M & 1
    if x & 1:
        x += M
    return x >> 1

def modinv(M, x):
    """Compute the inverse of x mod M (given that it exists, and M is odd)."""
    f, g, d, e = M, x, 0, 1
    while g != 0:
        if g & 1:
            if g < f:
                f, g, d, e = g, f, e, d
            g, e = g - f, e - d
        g, e = g >> 1, div2(M, e)
    assert f == 1
    return d % M
```

## 2. Doing a fixed number of iterations

The number of iterations of the loop above depends on the input. To run in constant time, we
need a number of iterations that suffices for every input, and we need extra iterations to be
harmless.

The latter is the case. Once *g* is 0, an iteration only divides *g* and *e* by two, which changes
neither *f* nor *d*.

For the former, look at the sum of the bit lengths of *f* and *g*. As long as *g* is not 0, every
iteration reduces that sum by at least one:
- If *g* is even, its bit length decreases by one.
- If *g* is odd, it is replaced by half the difference of two odd numbers, the larger of which is
  dropped. That difference is even and not larger than the larger one, so its half is at least
  one bit shorter.

*f* is odd, so its bit length is at least 1. Once the sum is 1, *g* must be 0. For *M* below
*2<sup>256</sup>* and *x* below *M* the sum starts out as at most 512, which means that
*2\*256 - 1 = 511* iterations always suffice.

```python
def modinv(M, x):
    """Compute the inverse of x mod M (given that it exists, M is odd, and 0 <= x < M < 2**256)."""
    f, g, d, e = M, x, 0, 1
    for _ in range(511):
        if g & 1:
            if g < f:
                f, g, d, e = g, f, e, d
            g, e = g - f, e - d
        g, e = g >> 1, div2(M, e)
    assert g == 0 and (f == 1 or x == 0)
    return d % M
```

If *x* is 0, nothing ever happens to *f* and *d*, and the result is 0.

## 3. Transition matrices

Every iteration applies a linear transformation to the vector *[f, g]*, and the same one to
*[d, e]*. The combined effect of *n* iterations is therefore a multiplication with a 2x2 matrix,
divided by *2<sup>n</sup>*. We call it the transition matrix *t*:

```
  [ new f ]              [ u  v ]   [ f ]
  [ new g ]  =  1/2^n  * [ q  r ] * [ g ]
```

This matrix has a useful structure. It starts as the identity matrix, and its rows are affected
in three ways:
- When *f* and *g* are swapped, the rows are swapped.
- When *f* is subtracted from *g*, the top row is subtracted from the bottom row.
- Every iteration doubles the top row. Together with the division by *2<sup>n</sup>* this
  amounts to halving the bottom row, which is what happens to *g*.

It follows by induction that the rows always have the form *s\*[u, -v]* and *-s\*[q, -r]* for
non-negative *u, v, q, r* and a sign *s*. Subtracting the top row from the bottom one thus adds up
the absolute values, and swapping the rows only flips *s*. So it suffices to keep track of the
absolute values, for which a swap followed by a subtraction looks the same as a subtraction
followed by replacing the top row with the old bottom row:

```python
def bingcd_steps(f, g, n):
    """Perform n iterations on f (odd) and g. Return the absolute values of the transition matrix."""
    u, v, q, r = 1, 0, 0, 1
    for _ in range(n):
        if g & 1:
            if g < f:
                f, g, u, v, q, r = g, f, q, r, u, v
            g, q, r = g - f, q + u, r + v
        g, u, v = g >> 1, u << 1, v << 1
    return u, v, q, r
```

The outputs satisfy *u+v &le; 2<sup>n</sup>* and *q+r &le; 2<sup>n</sup>*, and the new values are
*|u f - v g| / 2<sup>n</sup>* and *|q f - r g| / 2<sup>n</sup>*. As these are non-negative, the
signs of the rows can be recovered afterwards from the signs of *u f - v g* and *q f - r g*.

## 4. Deciding on approximations

The loop in `bingcd_steps` works on numbers of 256 bits, which is expensive. Its decisions only
need little information though:
- Whether *g* is odd depends on the bottom bit of *g*. Over *n* iterations, the bottom *n* bits of
  *f* and *g* determine all of these.
- Whether *g < f* depends mostly on their top bits.

The idea of the algorithm is to run the iterations on 64-bit approximations of *f* and *g* that
consist of their top 33 bits and their bottom 31 bits, and to apply the resulting transition
matrix to the full numbers afterwards. Both numbers are cut off at the same position, namely the
one of the top bit of the longer of the two:

```python
def approx(f, g):
    """Compute the 64-bit approximations of f and g."""
    n = max(f.bit_length(), g.bit_length(), 64)
    low = 2**31 - 1
    return ((f >> (n - 33)) << 31) | (f & low), ((g >> (n - 33)) << 31) | (g & low)
```

If *f* and *g* are both below *2<sup>64</sup>*, the approximations are exact.

With the bottom 31 bits being exact, 31 iterations on the approximations make the same parity
decisions as 31 iterations on the full numbers would. This guarantees that *u f - v g* and
*q f - r g* are multiples of *2<sup>31</sup>*. The comparisons may come out differently, because the
middle bits are missing. Then the algorithm subtracts the larger number from the smaller one, and
one of the results is negative. We fix that by negating it, which is why absolute values appear
above:

```python
def update_fg(f, g, t):
    """Apply the output of 31 iterations to f and g. Return the new f and g and the signed matrix."""
    u, v, q, r = t
    cf, cg = u*f - v*g, q*f - r*g
    # The bottom 31 bits of both are zero.
    assert cf % 2**31 == 0 and cg % 2**31 == 0
    cf, cg = cf >> 31, cg >> 31
    # Make both non-negative, and give the rows of the matrix the corresponding signs.
    if cf < 0:
        cf, u = -cf, -u
    else:
        v = -v
    if cg < 0:
        cg, q = -cg, -q
    else:
        r = -r
    return cf, cg, (u, v, q, r)
```

A wrong comparison does not break the invariants of section 1, but it could cost progress. The
central result of the paper is that it does not cost too much: a round of 31 iterations on the
approximations, followed by `update_fg`, still reduces the sum of the bit lengths of *f* and *g*
by at least 31, unless *g* becomes 0. The proof is intricate. The first version of the paper used
32 iterations with the top 32 and bottom 32 bits and was wrong. The version with 31 iterations is
the one that has been proven with a proof assistant.

The C code checks this bound after every round in `VERIFY` builds.

## 5. Updating d and e

*d* and *e* need the same transformation, modulo *M*. Rather than halving them in every iteration,
we multiply them with the signed transition matrix of a whole round and then divide by
*2<sup>31</sup>* modulo *M* in one go. This is the `update_de` function from section 4 of the
[safegcd explanation](safegcd_implementation.md), with *N=31*:

```python
def div2n(M, Mi, x, N):
    """Compute x/2**N mod M, given Mi = 1/M mod 2**N."""
    assert (M * Mi) % 2**N == 1
    # Find a multiple of M to subtract from x such that the bottom N bits become zero.
    m = (Mi * x) % 2**N
    x -= m * M
    assert x % 2**N == 0
    return (x >> N) % M

def update_de(d, e, t, M, Mi, N):
    """Multiply the vector [d, e] by the matrix t/2**N (mod M)."""
    u, v, q, r = t
    cd, ce = u*d + v*e, q*d + r*e
    return div2n(M, Mi, cd, N), div2n(M, Mi, ce, N)
```

As *d* and *e* play no role in the decisions, their update can be postponed. The C code multiplies
the matrices of two consecutive rounds into one with entries of at most 62 bits, and applies that
one. This halves the number of updates, and makes it possible to use the existing
`secp256k1_modinv64_update_de_62` function, which works with *N=62*.

## 6. The full algorithm

We need 511 iterations in total. 16 rounds of 31 iterations account for 496 of them. After those,
either *g* is 0 or the sum of the bit lengths is at most 16. In the first case the remaining
iterations change nothing. In the second case *f* and *g* fit in a single limb and their
approximations are exact. The last 15 iterations therefore do not need a full round. To let all
rounds produce matrices with the same scale, `bingcd_steps` gets an extra factor
*2<sup>31-n</sup>* in its starting matrix:

```python
def bingcd_steps(f, g, n):
    """Perform n iterations on f (odd) and g. Return the absolute values of the transition matrix,
    scaled such that it corresponds to 31 iterations."""
    u, v, q, r = 1 << (31 - n), 0, 0, 1 << (31 - n)
    for _ in range(n):
        if g & 1:
            if g < f:
                f, g, u, v, q, r = g, f, q, r, u, v
            g, q, r = g - f, q + u, r + v
        g, u, v = g >> 1, u << 1, v << 1
    return u, v, q, r

def modinv(M, Mi, x):
    """Compute the inverse of x mod M, given that it exists or x is 0, and given Mi = 1/M mod 2**31
    (0 <= x < M < 2**256, M odd)."""
    f, g, d, e = M, x, 0, 1
    for i in range(17):
        fa, ga = approx(f, g)
        t = bingcd_steps(fa, ga, 31 if i < 16 else 15)
        f, g, t = update_fg(f, g, t)
        d, e = update_de(d, e, t, M, Mi, 31)
    assert g == 0 and (f == 1 or x == 0)
    return d
```

## 7. Constant-time operation

The C code has to do all of the above without branches or memory accesses that depend on *x*.

**The loop.** `secp256k1_modinv64_bingcd_steps` computes a mask for "*g* is odd" and a mask for
"*g* is odd and *g < f*", and uses them to select the new *g* among its three possible values
*g/2*, *(g-f)/2* and *(f-g)/2*. Both masks pass through a volatile variable, like all condition
masks in the library, to keep compilers from turning the selections back into branches. Each mask
is read back immediately after it is written, because some CPUs forward a store to a load much
faster when the load directly follows the store.

**The matrix.** As *u+v* and *q+r* never exceed *2<sup>31</sup>* and all four are non-negative, the
loop keeps *u* and *v* in the two halves of one 64-bit variable, and *q* and *r* in those of
another. Additions cannot carry from one half into the other.

**The approximations.** `secp256k1_modinv64_bingcd_approx` uses masks to select the top limb in
which *f* or *g* is nonzero, together with the limb below it. These two limbs of each number then
have to be shifted left by the number of leading zero bits *s* of that top limb of *f | g*. Rather
than shifting by a secret amount, the code computes *2<sup>s</sup>* by reversing the bits and
isolating the lowest one that is set, and multiplies with it.

**The update of f and g.** `secp256k1_modinv64_bingcd_absdiff_31` computes *a f - b g* with
unsigned multiplications only, by replacing *-g* with its two's complement. It computes the
negation of the result alongside the result itself, so that the final selection between the two
only has to wait for the sign.

**Inlining.** All of these functions are inlined into `secp256k1_modinv64`, and that function into
its callers. *f* and *g* are on the critical path between two consecutive loops, and a function
call there would force them through the stack. Inlining into the callers also lets the compiler
resolve the branches on the modulus in `secp256k1_modinv64_update_de_62`.

The representation differs from the one of the variable-time code. *f* and *g* are kept in 4
unsigned limbs of 64 bits, which suits the unsigned arithmetic above and makes their top bits easy
to get at. *d* and *e* stay in the signed 62-bit limbs that `secp256k1_modinv64_update_de_62`
expects.
